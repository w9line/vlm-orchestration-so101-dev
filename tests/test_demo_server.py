"""Unit tests for the local 127.0.0.1 demo HTTP/SSE test bench server."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

from demo import server as demo_server
from demo.server import create_server
from orchestrator.contracts import ToolResult
from plugins.mock import MockOraclePlugin


class _FrameMockPlugin(MockOraclePlugin):
    """MockOraclePlugin with deterministic tiny 4x3 rgb8/base64 front/wrist frames."""

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name == "get_frame":
            cam = arguments.get("camera", "front")
            pixel = b"\xdc\x32\x32" if cam == "front" else b"\x32\x82\xe6"
            raw = pixel * (4 * 3)
            return ToolResult(
                action_id=f"frame-{cam}",
                tool="get_frame",
                success=True,
                status="completed",
                duration_ms=0.2,
                output={
                    "camera": cam,
                    "encoding": "rgb8/base64",
                    "width": 4,
                    "height": 3,
                    "data_base64": base64.b64encode(raw).decode("ascii"),
                },
            )
        return super().invoke_tool(name, arguments)


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _read_sse_events(url: str) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        assert resp.headers.get("Content-Type", "").startswith("text/event-stream")
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_demo_server_rejects_non_loopback_host() -> None:
    with pytest.raises(ValueError):
        create_server(host="0.0.0.0", port=0, default_backend="mock")


def test_demo_server_serves_index_and_hides_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_val = "mtr_super_secret_should_never_leak_9876"
    monkeypatch.setenv("MTR_API_KEY", secret_val)

    srv = create_server(host="127.0.0.1", port=0, default_backend="mock")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "SO-101" in html
            assert secret_val not in html

        code, health = _http_json(f"{base}/api/health")
        assert code == 200
        assert health["ok"] is True
        assert health["busy"] is False
        assert health["vlm_key_configured"] is True
        assert secret_val not in json.dumps(health)
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_server_streams_recovery_events_and_png_frames() -> None:
    def _factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        fail_picks = {1} if fault_mode == "grasp_failed" else None
        plugin = _FrameMockPlugin(seed=seed, fail_pick_attempts=fail_picks, enable_release=True)
        return plugin, "mock-frames", ("injected_adapter_fault" if fault_mode != "none" else None)

    srv = create_server(host="127.0.0.1", port=0, default_backend="mock", plugin_factory=_factory)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        status, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Перенеси красный кубик в левую зону",
                "planner_mode": "deterministic",
                "inject_grasp_failure": True,
                "playback_speed": 0,
                "seed": 0,
            },
        )
        assert status == 202
        run_id = started["run_id"]
        assert started["params"]["fault_mode"] == "grasp_failed"
        assert started["params"]["synthetic_fault"] is True

        events = _read_sse_events(f"{base}/api/runs/{run_id}/events")
        event_types = [e["event_type"] for e in events]
        assert "goal_resolved" in event_types
        assert "plan_created" in event_types
        assert "plan_updated" in event_types
        assert "phase" in event_types
        phases = [e["phase"] for e in events if e["event_type"] == "phase"]
        assert {"observing", "planning", "validating", "executing", "analyzing"}.issubset(set(phases))
        assert event_types[-1] == "final"

        final_ev = events[-1]
        assert final_ev["success"] is True
        assert final_ev["reason"] == "goal_satisfied"
        assert final_ev["steps_executed"] == 3  # failed pick + retry pick + place
        assert final_ev["pick_attempts"] == 2
        assert final_ev["fault_source"] == "injected_adapter_fault"

        # Verify PNG bytes are available both per seq and as latest frame for front & wrist.
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}/frame/front?seq=0", timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            png_front = resp.read()
            assert png_front.startswith(b"\x89PNG\r\n\x1a\n")

        with urllib.request.urlopen(f"{base}/api/runs/{run_id}/frame/wrist", timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            assert resp.read().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_server_returns_409_when_simulator_busy() -> None:
    entered = threading.Event()
    release_run = threading.Event()

    class _SlowPlugin(_FrameMockPlugin):
        def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
            if name == "pick":
                entered.set()
                release_run.wait(timeout=5.0)
            return super().invoke_tool(name, arguments)

    def _factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        return _SlowPlugin(seed=seed, enable_release=True), "mock-slow", None

    srv = create_server(host="127.0.0.1", port=0, default_backend="mock", plugin_factory=_factory)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        code1, res1 = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={"instruction": "Move red cube to left", "planner_mode": "deterministic", "playback_speed": 0},
        )
        assert code1 == 202
        assert entered.wait(timeout=3.0)

        code2, res2 = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={"instruction": "Move red cube to right", "planner_mode": "deterministic"},
        )
        assert code2 == 409
        assert res2["error"] == "simulator_busy"

        release_run.set()
        events = _read_sse_events(f"{base}/api/runs/{res1['run_id']}/events")
        assert events[-1]["event_type"] == "final"
        assert events[-1]["success"] is True

        # Wait briefly for worker finally block to clear busy flag.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, health = _http_json(f"{base}/api/health")
            if not health["busy"]:
                break
            time.sleep(0.05)
        _, health = _http_json(f"{base}/api/health")
        assert health["busy"] is False
    finally:
        release_run.set()
        srv.shutdown()
        srv.server_close()


def test_demo_server_stops_cleanly_on_rejected_goal_without_motion() -> None:
    created_plugins: list[MockOraclePlugin] = []

    def _factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        plugin = _FrameMockPlugin(seed=seed, enable_release=True)
        created_plugins.append(plugin)
        return plugin, "mock-frames", None

    srv = create_server(host="127.0.0.1", port=0, default_backend="mock", plugin_factory=_factory)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={"instruction": "Не трогай красный кубик", "planner_mode": "deterministic", "playback_speed": 0},
        )
        assert code == 202
        events = _read_sse_events(f"{base}/api/runs/{started['run_id']}/events")
        non_phase = [e for e in events if e["event_type"] != "phase"]
        assert [e["event_type"] for e in non_phase] == ["goal_resolved", "final"]
        assert non_phase[0]["goal"] is None
        assert non_phase[0]["reason"] == "unsupported_goal"
        assert non_phase[1]["success"] is False
        assert non_phase[1]["steps_executed"] == 0
        assert created_plugins and created_plugins[0].motion_calls == []
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.mujoco
def test_demo_server_realtime_mujoco_streams_live_frames_and_phases() -> None:
    srv = create_server(host="127.0.0.1", port=0, default_backend="oracle")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Перенеси красный кубик в левую зону",
                "planner_mode": "deterministic",
                "fault_mode": "none",
                "playback_speed": 4.0,
                "seed": 0,
            },
        )
        assert code == 202
        events = _read_sse_events(f"{base}/api/runs/{started['run_id']}/events")
        live_frames = [e for e in events if e["event_type"] == "live_frame"]
        phases = [e["phase"] for e in events if e["event_type"] == "phase"]
        final_ev = events[-1]
        assert final_ev["event_type"] == "final"
        assert final_ev["success"] is True
        assert final_ev["elapsed_ms"] >= 3000.0
        assert len(live_frames) >= 20
        assert {"observing", "planning", "validating", "executing", "post_observe", "post_verify"}.issubset(set(phases))
    finally:
        srv.shutdown()
        srv.server_close()


def test_local_env_loads_model_settings_and_preserves_console_alias(tmp_path, monkeypatch):
    for name in demo_server._LOCAL_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("UNRELATED_TEST_ENV", raising=False)
    monkeypatch.setenv("ROUTERAI_API_KEY", "console-fixture")
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# Local settings\nMTR_API_KEY="file-fixture"\nMTR_MODEL=gemini-fixture\n'
        'UNRELATED_TEST_ENV=ignored\n',
        encoding="utf-8-sig",
    )

    demo_server.load_local_env(env_file)

    assert demo_server.os.environ["ROUTERAI_API_KEY"] == "console-fixture"
    assert "MTR_API_KEY" not in demo_server.os.environ
    assert demo_server.os.environ["MTR_MODEL"] == "gemini-fixture"
    assert "UNRELATED_TEST_ENV" not in demo_server.os.environ


def test_demo_main_reports_occupied_port(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(demo_server, "_INDEX_HTML_PATH", tmp_path / "demo" / "index.html")
    with create_server(port=0, default_backend="mock") as first:
        port = first.server_address[1]
        with pytest.raises(SystemExit) as exc:
            demo_server.main(["--port", str(port), "--backend", "mock"])

    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert str(port) in error
    assert "--port" in error


def test_demo_server_requires_api_key_for_realtime_vlm_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTR_API_KEY", raising=False)
    monkeypatch.delenv("ROUTERAI_API_KEY", raising=False)
    srv = create_server(host="127.0.0.1", port=0, default_backend="oracle")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        for mode in ("vlm_roles", "vlm"):
            code, res = _http_json(
                f"{base}/api/runs",
                method="POST",
                body={"instruction": "Move red_cube_01 to left", "planner_mode": mode, "backend": "mock"},
            )
            assert code == 400
            assert res["error"] == "invalid_request"
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_server_vlm_roles_hides_runtime_api_key_and_streams_role_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.roles import RoleRoutingConfig, VLMRoleClient

    monkeypatch.delenv("MTR_API_KEY", raising=False)
    monkeypatch.delenv("ROUTERAI_API_KEY", raising=False)
    form_secret = "sk-realtime-ui-secret-do-not-leak-9911"

    def _plugin_factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        # Fail first 3 pick attempts to verify default max_pick_attempts=10 and scaled replan budget.
        return _FrameMockPlugin(seed=seed, fail_pick_attempts={1, 2, 3}, enable_release=True), "mock-live-roles", None

    seen_auth_headers: list[str] = []

    def _transport(_url: str, payload: dict[str, Any], headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        seen_auth_headers.append(headers.get("Authorization", ""))
        sys_prompt = payload["messages"][0]["content"]
        if sys_prompt.startswith("Role 1:"):
            out: Any = {
                "status": "ok",
                "task_plan_version": 1,
                "subtasks": [
                    {
                        "subtask_id": "s1",
                        "instruction": "Move red_cube_01 to left",
                        "target_object": "red_cube_01",
                        "destination": {"kind": "region", "region": "left"},
                    }
                ],
                "reason": "single_transfer",
            }
        elif sys_prompt.startswith("Role 2:"):
            u2 = json.loads(payload["messages"][1]["content"])
            out = {
                "status": "ok",
                "subtask_id": "s1",
                "tool_plan_version": int(u2["tool_plan_version"]),
                "base_obs_seq": int(u2["obs_seq"]),
                "steps": [
                    {"tool": "pick", "arguments": {"target": "red_cube_01"}, "expected_postcondition": "holding_target"},
                    {"tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}, "expected_postcondition": "object_in_region_released"},
                ],
                "reason": "pick_and_place",
            }
        elif sys_prompt.startswith("Role 3:"):
            user_txt = payload["messages"][1]["content"][0]["text"]
            u = json.loads(user_txt)
            tool_name = u["executed_call"]["tool"]
            ok_step = bool(u["plugin_result"]["success"])
            out = {
                "status": "passed" if ok_step else "failed",
                "reason_code": f"{tool_name}_{'ok' if ok_step else 'failed'}",
                "evidence": ["frame_and_state_checked"],
                "state_matches_expected": ok_step,
            }
        elif sys_prompt.startswith("Role 4:"):
            out = {"action": "retry_step", "reason_code": "grasp_failed", "suggested_tool_hint": "pick"}
        elif sys_prompt.startswith("Role 5:"):
            out = {"decision": "complete", "reason_code": "all_done", "summary": "red_cube_01 in left"}
        else:
            out = {"decision": "complete", "reason_code": "subtask_done", "unmet_condition": None}
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70, "cost": 0.02},
        }

    def _patched_role_client(routing: RoleRoutingConfig, **kw: Any) -> VLMRoleClient:
        kw["transport"] = _transport
        return VLMRoleClient(routing, **kw)

    monkeypatch.setattr(demo_server, "VLMRoleClient", _patched_role_client)

    srv = create_server(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        plugin_factory=_plugin_factory,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert 'value="vlm_roles"' in html
            assert 'id="apiKeyInput"' in html
            assert 'id="maxPickInput"' in html
            assert "frameScrubber" not in html
            assert "playPauseBtn" not in html
            assert "Mock stub" not in html
            assert 'value="deterministic"' not in html

        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Move red_cube_01 to left",
                "planner_mode": "vlm_roles",
                "fault_mode": "none",
                "playback_speed": 0,
                "frame_mode": "front",
                "api_key": form_secret,
            },
        )
        assert code == 202
        assert started["params"]["max_pick_attempts"] == 10
        assert started["params"]["max_actions"] == 14
        assert form_secret not in json.dumps(started)

        events = _read_sse_events(f"{base}/api/runs/{started['run_id']}/events")
        assert form_secret not in json.dumps(events)
        assert any(h == f"Bearer {form_secret}" for h in seen_auth_headers)
        role_events = [e for e in events if e["event_type"] == "role_decision"]
        assert len(role_events) >= 5
        assert events[-1]["event_type"] == "final"
        assert events[-1]["success"] is True
        assert events[-1]["pick_attempts"] == 4
        assert events[-1]["vlm_stats"]["http_requests"] == len(seen_auth_headers)
        assert events[-1]["vlm_stats"]["cost_known"] is True
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.mujoco
def test_aruco_side_view_cameras_and_fullscreen_ui() -> None:
    """Side view cameras left/right stream in preview/UI without altering CAMERAS or VLM frame_mode."""
    from plugins.aruco_tools import ArucoToolsPluginAdapter, find_aruco_tools_root

    try:
        find_aruco_tools_root()
    except FileNotFoundError:
        pytest.skip("so101_ArUco-tools sibling repo not installed")

    plugin = ArucoToolsPluginAdapter(seed=0)
    import robovlm.sim_so101 as sim_mod

    assert sim_mod.CAMERAS == {"scene": "front", "wrist": "wrist_cam"}
    assert sim_mod.VIEW_CAMERAS == {"left": "side_left", "right": "side_right"}
    try:
        for cam in ("front", "left", "right"):
            res = plugin.invoke_tool("get_frame", {"camera": cam})
            assert res.success is True, f"get_frame({cam}) failed: {res.error}"
            assert res.output["width"] > 0 and res.output["height"] > 0
        # No wrist camera exposed in ArUco live stand
        w_res = plugin.invoke_tool("get_frame", {"camera": "wrist"})
        assert w_res.success is False
        # Marker calibration + observe remain 100% functional from front camera only
        assert plugin.invoke_tool("calibrate", {}).success is True
        obs = plugin.invoke_tool("observe", {})
        assert obs.success is True and len(obs.output["objects"]) >= 4
    finally:
        plugin.close()

    srv = create_server(host="127.0.0.1", port=0, default_backend="aruco")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            for marker in ("frontCamImg", "leftCamImg", "rightCamImg", "camFullscreenOverlay", "btnFullscreenAll"):
                assert marker in html

        for cam in ("front", "left", "right"):
            with urllib.request.urlopen(f"{base}/api/preview?seed=0&backend=aruco&camera={cam}", timeout=10.0) as resp:
                png = resp.read()
                assert resp.status == 200
                assert png.startswith(b"\x89PNG\r\n\x1a\n")

        with urllib.request.urlopen(f"{base}/api/preview_state?seed=0&backend=aruco", timeout=10.0) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["cameras"] == ["front", "left", "right"]

        # View-only side cameras and wrist camera must never be accepted as VLM frame_mode in aruco
        for bad_fm in ("left", "wrist"):
            code, err = _http_json(
                f"{base}/api/runs",
                method="POST",
                body={"instruction": "test", "frame_mode": bad_fm, "api_key": "sk-dummy"},
            )
            assert code == 400
            assert err["error"] == "invalid_request"
            assert "frame_mode" in json.dumps(err)
    finally:
        srv.shutdown()
        srv.server_close()
