"""Local 127.0.0.1 HTTP + SSE test bench server for SO-101 MuJoCo orchestrator."""
from __future__ import annotations

import argparse
import errno
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
import uuid

from orchestrator.contracts import PINNED_ORACLE_BACKEND_SHA, RunLimits
from plugins.aruco_tools import ARUCO_TOOLS_SHA
from orchestrator.goal_resolver import resolve_goal_from_observation
from orchestrator.loop import run as run_orchestrator_loop
from orchestrator.open_tool_loop import OpenToolLimits, OpenToolVLMClient, run_open_tool_loop
from orchestrator.planners.deterministic import DeterministicPlanner
from orchestrator.planners.vlm import (
    DEFAULT_ROUTERAI_MODEL,
    DEFAULT_ROUTERAI_URL,
    VLMConfig,
    VLMPlanner,
    encode_rgb8_base64_to_png_bytes,
)
from orchestrator.roles import (
    ALL_ROLES,
    RoleRoute,
    RoleRoutingConfig,
    VLMRoleClient,
    WorkflowLimits,
)
from orchestrator.workflow import run_workflow

_INDEX_HTML_PATH = Path(__file__).with_name("index.html")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_VALID_CAMERAS = ("front", "wrist")
_VALID_PLANNER_MODES = ("vlm_open_tools", "vlm_roles", "vlm", "deterministic")
_VALID_FAULT_MODES = ("none", "grasp_failed", "object_lost")
_VALID_FRAME_MODES = ("none", "front", "wrist")
_VALID_BACKENDS = ("aruco", "oracle", "mock")
_MAX_BODY_BYTES = 64 * 1024
_MAX_KEPT_RUNS = 4
_MAX_FRAMES_PER_RUN = 500
_MUJOCO_CONTROL_HZ = 30.0
_LOCAL_ENV_ALIASES = {
    f"{prefix}_{suffix}": (f"{other}_{suffix}",)
    for prefix, other in (("MTR", "ROUTERAI"), ("ROUTERAI", "MTR"))
    for suffix in ("BASE_URL", "API_KEY", "MODEL")
}
_LOCAL_ENV_NAMES = _LOCAL_ENV_ALIASES.keys() | {
    "LOCAL_VLM_BASE_URL", "LOCAL_VLM_API_KEY", "LOCAL_VLM_MODEL",
}


def load_local_env(path: Path) -> None:
    """Load supported model settings without replacing the process environment."""
    if not path.is_file():
        return
    inherited = set(os.environ)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.partition("=")
        name = name.strip()
        if not sep or name not in _LOCAL_ENV_NAMES:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if value and not any(alias in inherited for alias in _LOCAL_ENV_ALIASES.get(name, ())):
            os.environ.setdefault(name, value)


def _summarize_vlm_calls(entries: list[dict[str, Any]]) -> dict[str, Any]:
    http_requests = len(entries)
    format_repairs = sum(
        1
        for item in entries
        if bool(item.get("is_repair"))
        or int(item.get("attempt", 1)) > 1
        or int(item.get("format_repairs", 0)) > 0
    )
    total_tokens = 0
    partial_cost = 0.0
    known_cost_calls = 0
    for item in entries:
        u = item.get("usage") if isinstance(item, dict) else None
        if isinstance(u, dict):
            if isinstance(u.get("total_tokens"), int):
                total_tokens += int(u["total_tokens"])
            raw_cost = u.get("cost")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
                partial_cost += float(raw_cost)
                known_cost_calls += 1
    cost_known = http_requests > 0 and known_cost_calls == http_requests
    reported = round(partial_cost, 6)
    return {
        "http_requests": http_requests,
        "format_repairs": format_repairs,
        "total_tokens": total_tokens,
        "cost_rub": reported if cost_known else None,
        "reported_cost_rub": reported,
        "cost_known": cost_known,
    }


def _vlm_key_configured() -> bool:
    return bool(os.getenv("MTR_API_KEY") or os.getenv("ROUTERAI_API_KEY"))


def _frame_output_to_png(output: Any, *, compress_level: int = 6) -> bytes | None:
    if not isinstance(output, dict):
        return None
    if output.get("encoding") != "rgb8/base64":
        return None
    data_b64 = output.get("data_base64")
    width = output.get("width")
    height = output.get("height")
    if not isinstance(data_b64, str) or not isinstance(width, int) or not isinstance(height, int):
        return None
    if width <= 0 or height <= 0:
        return None
    return encode_rgb8_base64_to_png_bytes(
        data_b64,
        width,
        height,
        compress_level=compress_level,
    )


def _capture_cameras(plugin: Any, *, compress_level: int = 6) -> dict[str, bytes]:
    frames: dict[str, bytes] = {}
    for cam in _VALID_CAMERAS:
        try:
            res = plugin.invoke_tool("get_frame", {"camera": cam})
        except Exception:  # noqa: BLE001
            continue
        if res.success:
            png = _frame_output_to_png(res.output, compress_level=compress_level)
            if png is not None:
                frames[cam] = png
    return frames


def _build_plugin(backend: str, fault_mode: str, seed: int, scenario: str = "tabletop") -> tuple[Any, str, str | None]:
    if backend == "aruco":
        from plugins.aruco_tools import ArucoToolsPluginAdapter

        plugin = ArucoToolsPluginAdapter(seed=seed)
        return plugin, plugin.backend_sha, None

    if backend == "mock":
        from plugins.mock import MockOraclePlugin

        fail_picks = {1} if fault_mode == "grasp_failed" else None
        fail_places = {1} if fault_mode == "object_lost" else None
        plugin = MockOraclePlugin(
            seed=seed,
            fail_pick_attempts=fail_picks,
            fail_place_object_lost_attempts=fail_places,
            enable_release=True,
        )
        fault_source = "injected_adapter_fault" if fault_mode != "none" else None
        return plugin, "mock", fault_source

    from plugins.oracle import (
        OraclePluginAdapter,
        SyntheticFirstGraspFaultPlugin,
        SyntheticFirstPlaceObjectLostPlugin,
    )

    base_plugin = OraclePluginAdapter(seed=seed, scenario=scenario)
    if fault_mode == "grasp_failed":
        return SyntheticFirstGraspFaultPlugin(base_plugin), PINNED_ORACLE_BACKEND_SHA, "injected_adapter_fault"
    if fault_mode == "object_lost":
        return SyntheticFirstPlaceObjectLostPlugin(base_plugin), PINNED_ORACLE_BACKEND_SHA, "injected_adapter_fault"
    return base_plugin, PINNED_ORACLE_BACKEND_SHA, None


def _compact_scene_state(obs: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(obs, dict):
        return None
    objects = []
    for obj in obs.get("objects", ()):
        if isinstance(obj, dict):
            objects.append(
                {
                    "id": obj.get("id"),
                    "color": obj.get("color"),
                    "kind": obj.get("kind"),
                    "region": obj.get("region"),
                    "held": bool(obj.get("held", False)),
                    "stable": obj.get("stable"),
                }
            )
    return {
        "sim_time_s": obs.get("sim_time_s"),
        "gripper": obs.get("gripper"),
        "held_object_id": obs.get("held_object_id"),
        "objects": objects,
    }


@dataclass
class DemoRunState:
    run_id: str
    params: dict[str, Any]
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[dict[str, Any]] = field(default_factory=list)
    frames: dict[int, dict[str, bytes]] = field(default_factory=dict)
    latest_frames: dict[str, bytes] = field(default_factory=dict)
    frame_seq: int = -1
    done: bool = False

    def record_frames(self, captured: dict[str, bytes]) -> int | None:
        if not captured:
            return None
        with self.cond:
            self.frame_seq += 1
            seq = self.frame_seq
            self.latest_frames.update(captured)
            if seq < _MAX_FRAMES_PER_RUN:
                self.frames[seq] = dict(captured)
            return seq

    def append_event(self, event: dict[str, Any]) -> None:
        with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    def mark_done(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()


class _RealtimeClockHelper:
    """Thread-local pacing & live-frame tap for interactive OracleBackend visualization."""

    def __init__(self, plugin: Any, state: DemoRunState, playback_speed: float) -> None:
        self.state = state
        self.speed = playback_speed
        self.step_num = 0
        self.tool_name: str | None = None
        self._tick_count = 0
        self._wall_anchor: float | None = None

        inner = getattr(plugin, "_inner", plugin)
        backend_obj = getattr(inner, "_backend", None)
        controller = getattr(backend_obj, "_controller", None)
        aruco_plugin = getattr(inner, "_plugin", None)
        aruco_sim = getattr(aruco_plugin, "sim", None)
        self._inner = inner
        self._backend_obj = backend_obj
        self._controller = controller
        self._orig_step = getattr(controller, "step_joint_target", None) if controller is not None else None
        self._aruco_sim = aruco_sim
        self._orig_aruco_step = getattr(aruco_sim, "_step", None) if aruco_sim is not None else None
        self._last_render_tick = 0

        if playback_speed > 0 and self._controller is not None and callable(self._orig_step):
            render_every = 3 if playback_speed <= 1.5 else 6  # ~10 FPS real-time video
            dt_wall_per_tick = (1.0 / _MUJOCO_CONTROL_HZ) / playback_speed

            def _paced_step(target_deg: Any) -> None:
                if self._wall_anchor is None:
                    self._wall_anchor = time.perf_counter()
                self._orig_step(target_deg)
                self._tick_count += 1

                if self._tick_count % render_every == 0:
                    world = self._backend_obj._env._ensure_world()
                    sim_t = round(float(world.data.time), 2)
                    captured = _capture_cameras(self._inner, compress_level=1)
                    fseq = self.state.record_frames(captured)
                    if fseq is not None:
                        self.state.append_event(
                            {
                                "run_id": self.state.run_id,
                                "event_type": "live_frame",
                                "frame_seq": fseq,
                                "sim_time_s": sim_t,
                                "step": self.step_num,
                                "tool": self.tool_name,
                                "cameras": sorted(captured.keys()),
                            }
                        )

                target_wall = self._wall_anchor + self._tick_count * dt_wall_per_tick
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)
                elif now - target_wall > 0.3:
                    self._wall_anchor = now - self._tick_count * dt_wall_per_tick

            self._controller.step_joint_target = _paced_step
        elif playback_speed > 0 and self._aruco_sim is not None and callable(self._orig_aruco_step):
            render_every = 8 if playback_speed <= 1.5 else 14
            sim_fps = float(getattr(self._aruco_sim, "fps", _MUJOCO_CONTROL_HZ) or _MUJOCO_CONTROL_HZ)
            dt_wall_per_tick = (1.0 / sim_fps) / playback_speed

            def _paced_aruco_step(ctrl: Any, n: int = 1) -> None:
                if self._wall_anchor is None:
                    self._wall_anchor = time.perf_counter()
                self._orig_aruco_step(ctrl, n=n)
                self._tick_count += max(1, int(n))

                if self._tick_count - self._last_render_tick >= render_every:
                    self._last_render_tick = self._tick_count
                    sim_data = getattr(self._aruco_sim, "data", None)
                    sim_t = round(float(sim_data.time), 2) if sim_data is not None and hasattr(sim_data, "time") else 0.0
                    captured = _capture_cameras(self._inner, compress_level=1)
                    fseq = self.state.record_frames(captured)
                    if fseq is not None:
                        self.state.append_event(
                            {
                                "run_id": self.state.run_id,
                                "event_type": "live_frame",
                                "frame_seq": fseq,
                                "sim_time_s": sim_t,
                                "step": self.step_num,
                                "tool": self.tool_name,
                                "cameras": sorted(captured.keys()),
                            }
                        )

                target_wall = self._wall_anchor + self._tick_count * dt_wall_per_tick
                now = time.perf_counter()
                if target_wall > now:
                    time.sleep(target_wall - now)
                elif now - target_wall > 0.4:
                    self._wall_anchor = now - self._tick_count * dt_wall_per_tick

            self._aruco_sim._step = _paced_aruco_step

    def reset_segment(self, step_num: int, tool_name: str | None) -> None:
        self.step_num = step_num
        self.tool_name = tool_name
        self._tick_count = 0
        self._last_render_tick = 0
        self._wall_anchor = None

    def restore(self) -> None:
        if self._controller is not None and callable(self._orig_step):
            self._controller.step_joint_target = self._orig_step
        if self._aruco_sim is not None and callable(self._orig_aruco_step):
            self._aruco_sim._step = self._orig_aruco_step


class DemoSessionManager:
    """Single-worker owner for MuJoCo/mock episodes, live SSE events, and PNG frames."""

    def __init__(
        self,
        *,
        default_backend: str = "oracle",
        plugin_factory: Callable[[str, str, int, str], tuple[Any, str, str | None]] | None = None,
        planner_factory: Callable[[str, str, Any], Any] | None = None,
    ) -> None:
        self._default_backend = default_backend
        self._plugin_factory = plugin_factory or _build_plugin
        self._planner_factory = planner_factory
        self._state_lock = threading.Lock()
        self._sim_lock = threading.Lock()
        self._busy_run_id: str | None = None
        self._runs: dict[str, DemoRunState] = {}
        self._preview_cache: dict[tuple[str, int], tuple[dict[str, bytes], dict[str, Any] | None]] = {}

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "ok": True,
                "busy": self._busy_run_id is not None,
                "active_run_id": self._busy_run_id,
                "default_backend": self._default_backend,
                "available_backends": ["aruco", "oracle"],
                "backend_sha": ARUCO_TOOLS_SHA if self._default_backend == "aruco" else PINNED_ORACLE_BACKEND_SHA,
                "backend_shas": {"aruco": ARUCO_TOOLS_SHA, "oracle": PINNED_ORACLE_BACKEND_SHA},
                "vlm_model": os.getenv("ROUTERAI_MODEL") or os.getenv("MTR_MODEL") or DEFAULT_ROUTERAI_MODEL,
                "vlm_base_url": os.getenv("ROUTERAI_BASE_URL") or os.getenv("MTR_BASE_URL") or DEFAULT_ROUTERAI_URL,
                "vlm_key_configured": _vlm_key_configured(),
            }

    def get_run(self, run_id: str) -> DemoRunState | None:
        with self._state_lock:
            return self._runs.get(run_id)

    def get_preview(self, *, seed: int, backend: str) -> tuple[dict[str, bytes], dict[str, Any] | None]:
        key = (backend, seed)
        with self._state_lock:
            if self._busy_run_id is not None:
                raise RuntimeError("simulator_busy")
            cached = self._preview_cache.get(key)
            if cached is not None:
                return cached

        with self._sim_lock:
            with self._state_lock:
                if self._busy_run_id is not None:
                    raise RuntimeError("simulator_busy")
                cached = self._preview_cache.get(key)
                if cached is not None:
                    return cached

            plugin, _, _ = self._plugin_factory(backend, "none", seed, "tabletop")
            try:
                obs_res = plugin.invoke_tool("observe", {})
                obs_compact = _compact_scene_state(obs_res.output if obs_res.success else None)
                frames = _capture_cameras(plugin, compress_level=1)
            finally:
                try:
                    plugin.close()
                except Exception:  # noqa: BLE001
                    pass

            with self._state_lock:
                if len(self._preview_cache) >= 16:
                    self._preview_cache.clear()
                self._preview_cache[key] = (frames, obs_compact)
            return frames, obs_compact

    def start_run(self, payload: dict[str, Any]) -> DemoRunState:
        instruction = payload.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        instruction = instruction.strip()

        backend = payload.get("backend", self._default_backend)
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}")

        default_planner = "vlm_open_tools" if backend == "aruco" else "vlm_roles"
        planner_mode = payload.get("planner_mode") or default_planner
        if planner_mode not in _VALID_PLANNER_MODES:
            raise ValueError(f"planner_mode must be one of {_VALID_PLANNER_MODES}")
        if backend == "aruco" and planner_mode != "vlm_open_tools":
            raise ValueError("Для симулятора ArUco Tools используйте режим planner_mode='vlm_open_tools'")

        fault_mode = payload.get("fault_mode")
        inject_grasp_failure = bool(payload.get("inject_grasp_failure", False))
        if fault_mode is None:
            fault_mode = "grasp_failed" if inject_grasp_failure else "none"
        if fault_mode not in _VALID_FAULT_MODES:
            raise ValueError(f"fault_mode must be one of {_VALID_FAULT_MODES}")
        if backend == "aruco":
            fault_mode = "none"

        seed = payload.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 9999:
            raise ValueError("seed must be an integer in [0, 9999]")

        frame_mode = payload.get("frame_mode")
        if frame_mode is None:
            frame_mode = "front" if planner_mode in {"vlm", "vlm_roles", "vlm_open_tools"} else "none"
        if frame_mode not in _VALID_FRAME_MODES:
            raise ValueError(f"frame_mode must be one of {_VALID_FRAME_MODES}")

        playback_speed = payload.get("playback_speed", 1.0)
        if (
            not isinstance(playback_speed, (int, float))
            or isinstance(playback_speed, bool)
            or playback_speed < 0.0
            or playback_speed > 10.0
        ):
            raise ValueError("playback_speed must be in [0.0, 10.0] (0=instant, 1.0=real-time)")
        playback_speed = float(playback_speed)

        max_pick_attempts = payload.get("max_pick_attempts", 10)
        if not isinstance(max_pick_attempts, int) or isinstance(max_pick_attempts, bool) or max_pick_attempts < 1 or max_pick_attempts > 10:
            raise ValueError("max_pick_attempts must be an integer in [1, 10]")
        max_actions = payload.get("max_actions", max(14, max_pick_attempts + 4))
        default_timeout = 240.0 if playback_speed > 0 else 120.0
        timeout_s = payload.get("timeout_s", default_timeout)
        if not isinstance(max_actions, int) or isinstance(max_actions, bool) or max_actions < 1 or max_actions > 40:
            raise ValueError("max_actions must be an integer in [1, 40]")
        if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or timeout_s <= 0 or timeout_s > 600:
            raise ValueError("timeout_s must be in (0, 600]")

        raw_api_key = payload.get("api_key")
        if raw_api_key is not None and not isinstance(raw_api_key, str):
            raise ValueError("api_key must be a string")
        runtime_api_key = raw_api_key.strip() if isinstance(raw_api_key, str) and raw_api_key.strip() else None

        raw_base_url = payload.get("vlm_base_url")
        if raw_base_url is not None and not isinstance(raw_base_url, str):
            raise ValueError("vlm_base_url must be a string")
        runtime_base_url = (
            raw_base_url.strip().rstrip("/") if isinstance(raw_base_url, str) and raw_base_url.strip() else None
        )
        if runtime_base_url is not None and not (
            runtime_base_url.startswith("https://") or runtime_base_url.startswith("http://")
        ):
            raise ValueError("vlm_base_url must start with http:// or https://")

        raw_model = payload.get("vlm_model")
        if raw_model is not None and not isinstance(raw_model, str):
            raise ValueError("vlm_model must be a string")
        runtime_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None

        is_vlm_mode = planner_mode in {"vlm", "vlm_roles", "vlm_open_tools"}
        has_any_key = bool(runtime_api_key or _vlm_key_configured())
        if is_vlm_mode and self._planner_factory is None and not has_any_key:
            raise ValueError("Задайте API-ключ VLM в форме стенда (или через ROUTERAI_API_KEY / .env)")

        run_id = uuid.uuid4().hex[:12]
        # Never persist raw API keys inside state.params or SSE/JSONL outputs.
        params = {
            "instruction": instruction,
            "planner_mode": planner_mode,
            "fault_mode": fault_mode,
            "fault_source": "injected_adapter_fault" if fault_mode != "none" else None,
            "synthetic_fault": fault_mode != "none",
            "seed": seed,
            "backend": backend,
            "frame_mode": frame_mode,
            "playback_speed": playback_speed,
            "max_actions": max_actions,
            "max_pick_attempts": max_pick_attempts,
            "timeout_s": float(timeout_s),
            "vlm_model": runtime_model or os.getenv("ROUTERAI_MODEL") or os.getenv("MTR_MODEL") or DEFAULT_ROUTERAI_MODEL,
            "vlm_base_url": runtime_base_url or os.getenv("ROUTERAI_BASE_URL") or os.getenv("MTR_BASE_URL") or DEFAULT_ROUTERAI_URL,
            "key_source": "form" if runtime_api_key else ("env" if _vlm_key_configured() else "factory"),
        }
        state = DemoRunState(run_id=run_id, params=params)

        with self._state_lock:
            if self._busy_run_id is not None:
                raise RuntimeError("simulator_busy")
            self._busy_run_id = run_id
            while len(self._runs) >= _MAX_KEPT_RUNS:
                oldest_id = next(iter(self._runs))
                if oldest_id != self._busy_run_id:
                    self._runs.pop(oldest_id, None)
                else:
                    break
            self._runs[run_id] = state

        worker = threading.Thread(
            target=self._run_episode_worker,
            args=(state, runtime_api_key, runtime_base_url, runtime_model),
            name=f"so101-demo-{run_id}",
            daemon=True,
        )
        worker.start()
        return state

    def _beat(self, speed: float, base_seconds: float) -> None:
        if speed > 0:
            time.sleep(min(0.9, base_seconds / speed))

    def _run_episode_worker(
        self,
        state: DemoRunState,
        runtime_api_key: str | None = None,
        runtime_base_url: str | None = None,
        runtime_model: str | None = None,
    ) -> None:
        params = state.params
        speed = float(params["playback_speed"])
        t0 = time.monotonic()
        with self._sim_lock:
            plugin = None
            clock_helper: _RealtimeClockHelper | None = None
            try:
                plugin, backend_sha, fault_source = self._plugin_factory(
                    params["backend"],
                    params["fault_mode"],
                    params["seed"],
                    "tabletop",
                )
                limits = RunLimits(
                    max_actions=params["max_actions"],
                    max_pick_attempts=params["max_pick_attempts"],
                    timeout_s=params["timeout_s"],
                )

                state.append_event(
                    {
                        "run_id": state.run_id,
                        "event_type": "phase",
                        "phase": "observing",
                        "step": 0,
                        "detail": "Начальное чтение сцены MuJoCo (observe) и привязка цели",
                    }
                )
                obs_res = plugin.invoke_tool("observe", {})
                if not obs_res.success or not isinstance(obs_res.output, dict):
                    state.append_event(
                        {
                            "run_id": state.run_id,
                            "event_type": "final",
                            "success": False,
                            "reason": "backend_unavailable",
                            "steps_executed": 0,
                            "pick_attempts": 0,
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            "final_report": {
                                "status": "failed",
                                "headline": "Симулятор недоступен",
                                "explanation": "Начальное наблюдение (observe) завершилось ошибкой.",
                                "steps_taken": [],
                                "recovery_events": [],
                                "final_reason": "backend_unavailable",
                            },
                        }
                    )
                    return

                initial_frames = _capture_cameras(plugin, compress_level=1)
                seq0 = state.record_frames(initial_frames)

                clock_helper = _RealtimeClockHelper(plugin, state, speed)

                def _fetch_frame(camera: str) -> dict[str, Any] | None:
                    res = plugin.invoke_tool("get_frame", {"camera": camera})
                    return res.output if res.success else None

                def _on_phase(phase_ev: dict[str, Any]) -> None:
                    ev_copy = dict(phase_ev)
                    ev_copy["demo_run_id"] = state.run_id
                    phase_name = ev_copy.get("phase")
                    if phase_name == "executing":
                        tc = ev_copy.get("tool_call") or {}
                        clock_helper.reset_segment(int(ev_copy.get("step", 0)), tc.get("tool"))
                    state.append_event(ev_copy)

                    if speed > 0:
                        if phase_name == "planning" and params["planner_mode"] == "deterministic":
                            self._beat(speed, 0.35)
                        elif phase_name == "validating":
                            self._beat(speed, 0.20)
                        elif phase_name == "analyzing":
                            self._beat(speed, 0.70)
                        elif phase_name in {"post_observe", "post_verify"}:
                            self._beat(speed, 0.25)

                if params["planner_mode"] == "vlm_open_tools":
                    state.append_event(
                        {
                            "run_id": state.run_id,
                            "event_type": "goal_resolved",
                            "step": 0,
                            "instruction": params["instruction"],
                            "planner_mode": params["planner_mode"],
                            "fault_mode": params["fault_mode"],
                            "fault_source": fault_source,
                            "synthetic_fault": params["synthetic_fault"],
                            "seed": params["seed"],
                            "backend": params["backend"],
                            "backend_sha": backend_sha,
                            "playback_speed": speed,
                            "goal": None,
                            "reason": "open_tool_mode",
                            "explanation": "Открытый режим VLM: модель напрямую выбирает инструменты симулятора без ограничения left/center/right.",
                            "candidates": [],
                            "observation": _compact_scene_state(obs_res.output),
                            "frame_seq": seq0,
                            "cameras": sorted(initial_frames.keys()),
                        }
                    )
                    if self._planner_factory is not None:
                        ot_client = self._planner_factory("vlm_open_tools", params["frame_mode"], plugin)
                    else:
                        effective_key = runtime_api_key or os.getenv("ROUTERAI_API_KEY") or os.getenv("MTR_API_KEY")
                        vlm_cfg = VLMConfig(
                            base_url=params["vlm_base_url"].rstrip("/"),
                            model=params["vlm_model"],
                            api_key=effective_key,
                            auth_mode="bearer" if effective_key else "none",
                            frame_mode=params["frame_mode"],
                            timeout_s=min(60.0, params["timeout_s"]),
                        )
                        ot_client = OpenToolVLMClient(vlm_cfg)

                    ot_limits = OpenToolLimits(
                        max_actions=params["max_actions"],
                        max_pick_attempts=params["max_pick_attempts"],
                        timeout_s=params["timeout_s"],
                    )

                    def _on_ot_event(ev: dict[str, Any]) -> None:
                        ev_copy = dict(ev)
                        ev_copy["demo_run_id"] = state.run_id
                        ev_copy["synthetic_fault"] = params["synthetic_fault"]
                        if ev_copy.get("event_type") in {"step", "final"}:
                            captured = _capture_cameras(plugin, compress_level=1)
                            fseq = state.record_frames(captured)
                            if fseq is not None:
                                ev_copy["frame_seq"] = fseq
                                ev_copy["cameras"] = sorted(captured.keys())
                            elif state.frame_seq >= 0:
                                ev_copy["frame_seq"] = state.frame_seq
                        if ev_copy.get("event_type") == "final" and hasattr(ot_client, "call_history"):
                            ev_copy["vlm_stats"] = _summarize_vlm_calls(ot_client.call_history)
                        state.append_event(ev_copy)

                    run_open_tool_loop(
                        instruction=params["instruction"],
                        client=ot_client,
                        plugin=plugin,
                        limits=ot_limits,
                        seed=params["seed"],
                        scenario="tabletop",
                        backend_sha=backend_sha,
                        on_event=_on_ot_event,
                        on_phase=_on_phase,
                    )
                    return

                if params["planner_mode"] == "vlm_roles":
                    state.append_event(
                        {
                            "run_id": state.run_id,
                            "event_type": "goal_resolved",
                            "step": 0,
                            "instruction": params["instruction"],
                            "planner_mode": params["planner_mode"],
                            "fault_mode": params["fault_mode"],
                            "fault_source": fault_source,
                            "synthetic_fault": params["synthetic_fault"],
                            "seed": params["seed"],
                            "backend": params["backend"],
                            "backend_sha": backend_sha,
                            "playback_speed": speed,
                            "goal": None,
                            "reason": "role_decompose_pending",
                            "explanation": "Декомпозиция цели выполняется ролью 1 (decompose).",
                            "candidates": [],
                            "observation": _compact_scene_state(obs_res.output),
                            "frame_seq": seq0,
                            "cameras": sorted(initial_frames.keys()),
                        }
                    )
                    if self._planner_factory is not None:
                        decider = self._planner_factory("vlm_roles", params["frame_mode"], plugin)
                    else:
                        if runtime_api_key or runtime_base_url or runtime_model:
                            effective_key = runtime_api_key or os.getenv("ROUTERAI_API_KEY") or os.getenv("MTR_API_KEY")
                            base_url = params["vlm_base_url"].rstrip("/")
                            model_id = params["vlm_model"]
                            routes = {
                                role: RoleRoute(
                                    role=role,
                                    base_url=base_url,
                                    model=model_id,
                                    api_key=effective_key,
                                    auth_mode="bearer" if effective_key else "none",
                                    frame_mode=params["frame_mode"] if role == "step_verify" else "none",
                                    timeout_s=min(60.0, params["timeout_s"]),
                                )
                                for role in ALL_ROLES
                            }
                            routing = RoleRoutingConfig(routes=routes)
                        else:
                            routing = RoleRoutingConfig.from_env(
                                profile="routerai",
                                timeout_s=min(60.0, params["timeout_s"]),
                            ).with_override("step_verify", frame_mode=params["frame_mode"])
                        decider = VLMRoleClient(routing, frame_provider=_fetch_frame)

                    wf_limits = WorkflowLimits(
                        max_actions=params["max_actions"],
                        max_pick_attempts_per_goal=params["max_pick_attempts"],
                        max_role_calls=max(24, params["max_pick_attempts"] * 4 + 8),
                        max_tool_replans_per_subtask=max(2, params["max_pick_attempts"]),
                        timeout_s=params["timeout_s"],
                    )

                    def _on_wf_event(ev: dict[str, Any]) -> None:
                        ev_copy = dict(ev)
                        ev_copy["demo_run_id"] = state.run_id
                        ev_copy["synthetic_fault"] = params["synthetic_fault"]
                        if ev_copy.get("event_type") in {"initial_check", "step", "final"}:
                            captured = _capture_cameras(plugin, compress_level=1)
                            fseq = state.record_frames(captured)
                            if fseq is not None:
                                ev_copy["frame_seq"] = fseq
                                ev_copy["cameras"] = sorted(captured.keys())
                            elif state.frame_seq >= 0:
                                ev_copy["frame_seq"] = state.frame_seq
                        if ev_copy.get("event_type") == "final" and hasattr(decider, "call_history"):
                            ev_copy["vlm_stats"] = _summarize_vlm_calls(decider.call_history)
                        state.append_event(ev_copy)

                    run_workflow(
                        instruction=params["instruction"],
                        decider=decider,
                        plugin=plugin,
                        limits=wf_limits,
                        seed=params["seed"],
                        scenario="tabletop",
                        backend_sha=backend_sha,
                        fault_source=fault_source,
                        on_event=_on_wf_event,
                        on_phase=_on_phase,
                    )
                    return

                resolution = resolve_goal_from_observation(
                    params["instruction"],
                    obs_res.output,
                    scenario="tabletop",
                )
                state.append_event(
                    {
                        "run_id": state.run_id,
                        "event_type": "goal_resolved",
                        "step": 0,
                        "instruction": params["instruction"],
                        "planner_mode": params["planner_mode"],
                        "fault_mode": params["fault_mode"],
                        "fault_source": fault_source,
                        "synthetic_fault": params["synthetic_fault"],
                        "seed": params["seed"],
                        "backend": params["backend"],
                        "backend_sha": backend_sha,
                        "playback_speed": speed,
                        "goal": resolution.goal.to_dict() if resolution.goal else None,
                        "reason": resolution.reason,
                        "explanation": resolution.explanation,
                        "candidates": list(resolution.candidates),
                        "observation": _compact_scene_state(obs_res.output),
                        "frame_seq": seq0,
                        "cameras": sorted(initial_frames.keys()),
                    }
                )
                self._beat(speed, 0.35)

                if resolution.goal is None:
                    reason = resolution.reason or "ambiguous_goal"
                    state.append_event(
                        {
                            "run_id": state.run_id,
                            "event_type": "final",
                            "step": 0,
                            "seed": params["seed"],
                            "backend_sha": backend_sha,
                            "planner_mode": params["planner_mode"],
                            "fault_source": fault_source,
                            "success": False,
                            "reason": reason,
                            "steps_executed": 0,
                            "pick_attempts": 0,
                            "candidates": list(resolution.candidates),
                            "observation": _compact_scene_state(obs_res.output),
                            "frame_seq": seq0,
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            "final_report": {
                                "status": "stopped",
                                "headline": f"Команда отклонена до запуска ({reason})",
                                "explanation": resolution.explanation,
                                "steps_taken": [],
                                "recovery_events": [],
                                "final_reason": reason,
                            },
                        }
                    )
                    return

                if self._planner_factory is not None:
                    planner = self._planner_factory(params["planner_mode"], params["frame_mode"], plugin)
                elif params["planner_mode"] == "vlm":
                    if runtime_api_key or runtime_base_url or runtime_model:
                        effective_key = runtime_api_key or os.getenv("ROUTERAI_API_KEY") or os.getenv("MTR_API_KEY")
                        vlm_cfg = VLMConfig(
                            base_url=params["vlm_base_url"].rstrip("/"),
                            model=params["vlm_model"],
                            api_key=effective_key,
                            auth_mode="bearer" if effective_key else "none",
                            frame_mode=params["frame_mode"],
                            timeout_s=min(60.0, params["timeout_s"]),
                        )
                    else:
                        vlm_cfg = VLMConfig.from_env(
                            profile="routerai",
                            frame_mode=params["frame_mode"],
                            timeout_s=min(60.0, params["timeout_s"]),
                        )

                    planner = VLMPlanner(
                        vlm_cfg,
                        frame_provider=_fetch_frame if params["frame_mode"] != "none" else None,
                    )
                else:
                    planner = DeterministicPlanner()

                def _on_loop_event(ev: dict[str, Any]) -> None:
                    ev_copy = dict(ev)
                    ev_copy["demo_run_id"] = state.run_id
                    ev_copy["synthetic_fault"] = params["synthetic_fault"]
                    if ev_copy.get("event_type") in {"initial_check", "step", "final"}:
                        captured = _capture_cameras(plugin, compress_level=1)
                        fseq = state.record_frames(captured)
                        if fseq is not None:
                            ev_copy["frame_seq"] = fseq
                            ev_copy["cameras"] = sorted(captured.keys())
                        elif state.frame_seq >= 0:
                            ev_copy["frame_seq"] = state.frame_seq
                    if ev_copy.get("event_type") == "final" and hasattr(planner, "call_history"):
                        ev_copy["vlm_stats"] = _summarize_vlm_calls(planner.call_history)
                    state.append_event(ev_copy)
                    if speed > 0 and ev_copy.get("event_type") in {"plan_created", "plan_updated"}:
                        self._beat(speed, 0.35)

                run_orchestrator_loop(
                    goal=resolution.goal,
                    planner=planner,
                    plugin=plugin,
                    limits=limits,
                    seed=params["seed"],
                    scenario="tabletop",
                    backend_sha=backend_sha,
                    fault_source=fault_source,
                    on_event=_on_loop_event,
                    on_phase=_on_phase,
                )
            except Exception as exc:  # noqa: BLE001
                state.append_event(
                    {
                        "run_id": state.run_id,
                        "event_type": "final",
                        "step": 0,
                        "success": False,
                        "reason": "server_internal_error",
                        "steps_executed": 0,
                        "pick_attempts": 0,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        "final_report": {
                            "status": "failed",
                            "headline": "Внутренняя ошибка тестового стенда",
                            "explanation": f"Исключение типа {type(exc).__name__} при выполнении эпизода.",
                            "steps_taken": [],
                            "recovery_events": [],
                            "final_reason": "server_internal_error",
                        },
                    }
                )
            finally:
                if clock_helper is not None:
                    clock_helper.restore()
                if plugin is not None:
                    try:
                        plugin.close()
                    except Exception:  # noqa: BLE001
                        pass
                state.mark_done()
                with self._state_lock:
                    if self._busy_run_id == state.run_id:
                        self._busy_run_id = None


class _DemoHandler(BaseHTTPRequestHandler):
    server_version = "SO101DemoServer/0.4"

    @property
    def manager(self) -> DemoSessionManager:
        return self.server.manager  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_json(self, status: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length <= 0 or length > _MAX_BODY_BYTES:
            raise ValueError("Request body empty or too large")
        body = self.rfile.read(length)
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            if not _INDEX_HTML_PATH.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index_not_found"})
                return
            html = _INDEX_HTML_PATH.read_bytes()
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, self.manager.status())
            return

        if path == "/api/preview":
            cam = (qs.get("camera") or ["front"])[0]
            if cam not in _VALID_CAMERAS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_camera"})
                return
            seed_str = (qs.get("seed") or ["0"])[0]
            backend = (qs.get("backend") or [self.manager._default_backend])[0]
            if backend not in _VALID_BACKENDS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_backend"})
                return
            try:
                seed = int(seed_str)
                if seed < 0 or seed > 9999:
                    raise ValueError
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_seed"})
                return
            try:
                frames, _ = self.manager.get_preview(seed=seed, backend=backend)
            except RuntimeError:
                self._send_json(HTTPStatus.CONFLICT, {"error": "simulator_busy"})
                return
            png = frames.get(cam)
            if png is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "frame_unavailable"})
                return
            self._send_bytes(HTTPStatus.OK, "image/png", png)
            return

        if path == "/api/preview_state":
            seed_str = (qs.get("seed") or ["0"])[0]
            backend = (qs.get("backend") or [self.manager._default_backend])[0]
            if backend not in _VALID_BACKENDS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_backend"})
                return
            try:
                seed = int(seed_str)
                if seed < 0 or seed > 9999:
                    raise ValueError
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_seed"})
                return
            try:
                frames, obs = self.manager.get_preview(seed=seed, backend=backend)
            except RuntimeError:
                self._send_json(HTTPStatus.CONFLICT, {"error": "simulator_busy"})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "seed": seed,
                    "backend": backend,
                    "cameras": sorted(frames.keys()),
                    "observation": obs,
                },
            )
            return

        m_events = re.fullmatch(r"/api/runs/([A-Za-z0-9_-]+)/events", path)
        if m_events:
            run_id = m_events.group(1)
            if not _RUN_ID_RE.fullmatch(run_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_run_id"})
                return
            state = self.manager.get_run(run_id)
            if state is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"})
                return
            self._stream_sse(state)
            return

        m_frame = re.fullmatch(r"/api/runs/([A-Za-z0-9_-]+)/frame/([a-z]+)", path)
        if m_frame:
            run_id, cam = m_frame.group(1), m_frame.group(2)
            if not _RUN_ID_RE.fullmatch(run_id) or cam not in _VALID_CAMERAS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_frame_request"})
                return
            state = self.manager.get_run(run_id)
            if state is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"})
                return
            seq_param = qs.get("seq")
            with state.cond:
                if seq_param:
                    try:
                        seq = int(seq_param[0])
                    except ValueError:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_seq"})
                        return
                    png = state.frames.get(seq, {}).get(cam)
                else:
                    png = state.latest_frames.get(cam)
            if png is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "frame_not_found"})
                return
            self._send_bytes(HTTPStatus.OK, "image/png", png)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/runs":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            payload = self._read_json_body()
            state = self.manager.start_run(payload)
        except RuntimeError:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "simulator_busy",
                    "message": "Симулятор уже выполняет другой эпизод.",
                },
            )
            return
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "invalid_request",
                    "message": str(exc),
                },
            )
            return

        self._send_json(
            HTTPStatus.ACCEPTED,
            {
                "run_id": state.run_id,
                "events_url": f"/api/runs/{state.run_id}/events",
                "params": state.params,
            },
        )

    def _stream_sse(self, state: DemoRunState) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        idx = 0
        try:
            while True:
                batch: list[dict[str, Any]] = []
                done_now = False
                with state.cond:
                    while idx >= len(state.events) and not state.done:
                        state.cond.wait(timeout=1.0)
                    if idx < len(state.events):
                        batch = state.events[idx:]
                        idx = len(state.events)
                    done_now = state.done and idx >= len(state.events)

                for event_idx_offset, event in enumerate(batch):
                    ev_id = idx - len(batch) + event_idx_offset
                    ev_type = str(event.get("event_type", "message"))
                    payload = json.dumps(event, ensure_ascii=False)
                    chunk = f"id: {ev_id}\nevent: {ev_type}\ndata: {payload}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()

                if not batch and not done_now:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()

                if done_now:
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


class DemoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, server_address: tuple[str, int], manager: DemoSessionManager) -> None:
        self.manager = manager
        super().__init__(server_address, _DemoHandler)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    default_backend: str = "oracle",
    plugin_factory: Callable[[str, str, int, str], tuple[Any, str, str | None]] | None = None,
    planner_factory: Callable[[str, str, Any], Any] | None = None,
) -> DemoHTTPServer:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Demo server must listen strictly on loopback (127.0.0.1)")
    manager = DemoSessionManager(
        default_backend=default_backend,
        plugin_factory=plugin_factory,
        planner_factory=planner_factory,
    )
    return DemoHTTPServer((host, port), manager)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local SO-101 MuJoCo orchestrator test bench.")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765).")
    parser.add_argument(
        "--backend",
        choices=_VALID_BACKENDS,
        default="oracle",
        help="Default execution backend (default: oracle).",
    )
    args = parser.parse_args(argv)
    try:
        load_local_env(_INDEX_HTML_PATH.parent.parent / ".env")
    except (OSError, UnicodeError):
        parser.exit(1, "Не удалось прочитать локальный .env. Проверьте путь, права и кодировку UTF-8.\n")
    try:
        server = create_server(host=args.host, port=args.port, default_backend=args.backend)
    except OSError as exc:
        if exc.errno in {errno.EADDRINUSE, 10048, 10013} or getattr(exc, "winerror", None) in {10048, 10013}:
            parser.exit(1, f"Порт {args.port} уже занят или недоступен. Закройте старое окно demo.server или укажите --port.\n")
        raise
    actual_host, actual_port = server.server_address[:2]
    print(f"SO-101 Test Bench running at http://{actual_host}:{actual_port} (backend={args.backend})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
