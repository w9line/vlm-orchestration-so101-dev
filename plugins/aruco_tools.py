"""Adapter wrapping `w9line/so101_ArUco-tools` (`ArucoManipulationPlugin` + `PluginToolRegistry`) as `RobotPlugin`."""
from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path
from typing import Any

from orchestrator.contracts import ErrorInfo, ToolResult, ToolSpec

ARUCO_TOOLS_SHA = "d905a23"


def get_aruco_tools_sha(aruco_root: str | Path | None = None) -> str:
    """Read the short git HEAD SHA of the local `so101_ArUco-tools` checkout (fallback: ARUCO_TOOLS_SHA)."""
    try:
        root = Path(aruco_root).resolve() if aruco_root else find_aruco_tools_root()
        git_dir = root / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return ARUCO_TOOLS_SHA
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref: "):
            ref_path = git_dir / head_txt[5:].strip()
            if ref_path.is_file():
                commit = ref_path.read_text(encoding="utf-8").strip()
                if len(commit) >= 7:
                    return commit[:7]
            packed = git_dir / "packed-refs"
            if packed.is_file():
                ref_name = head_txt[5:].strip()
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_name and len(parts[0]) >= 7:
                        return parts[0][:7]
        elif len(head_txt) >= 7:
            return head_txt[:7]
    except Exception:  # noqa: BLE001
        pass
    return ARUCO_TOOLS_SHA

_MOTION_TOOL_NAMES = frozenset(
    {
        "calibrate",
        "move_small",
        "move_to",
        "set_gripper",
        "grip",
        "release",
        "home",
        "locate",
        "pick",
        "place",
        "lower",
        "rotate",
        "place_left",
        "place_center",
        "place_right",
        "place_in_sector",
        "place_adjacent_to",
        "stack_cube",
    }
)
_VERIFICATION_TOOL_NAMES = frozenset({"verify_placement", "verify_zone", "verify_stack"})


def find_aruco_tools_root() -> Path:
    """Locate the local `so101_ArUco-tools` checkout without hardcoding machine paths."""
    env_dir = os.getenv("SO101_ARUCO_TOOLS_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            repo_root.parent / "so101_ArUco-tools",
            repo_root / "third_party" / "so101_ArUco-tools",
        ]
    )
    for cand in candidates:
        if (cand / "robovlm" / "aruco_manipulation_plugin.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "so101_ArUco-tools repository not found. Clone w9line/so101_ArUco-tools alongside this repo or set SO101_ARUCO_TOOLS_DIR."
    )


def find_so101_assets_root() -> Path:
    """Locate MuJoCo SO-101 assets (`so101_tabletop.xml` + `robotstudio_so101/so101.xml`)."""
    env_dir = os.getenv("ROBOVLM_SO101_ROOT")
    repo_root = Path(__file__).resolve().parents[1]
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            repo_root / ".venv" / "assets",
            repo_root / "assets",
        ]
    )
    for cand in candidates:
        if (cand / "so101_tabletop.xml").is_file() and (cand / "robotstudio_so101" / "so101.xml").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "SO-101 MuJoCo scene assets not found. Set ROBOVLM_SO101_ROOT to a directory containing so101_tabletop.xml."
    )


def _format_observe_output(obs: Any, *, pad_contact_holding: bool | None = None) -> dict[str, Any]:
    robot_state = dict(obs.robot_state or {})
    scene_frame = obs.frames.get("scene")
    sim_time_s = (
        scene_frame.meta.get("sim_time_s")
        if scene_frame is not None and isinstance(scene_frame.meta, dict)
        else None
    )
    aperture_mm = robot_state.get("gripper_aperture_mm")
    gripper_pct = robot_state.get("gripper_pct")
    if aperture_mm is not None:
        gripper_label = f"{aperture_mm}mm ({gripper_pct}%)"
    elif gripper_pct is not None:
        gripper_label = f"{gripper_pct}%"
    else:
        gripper_label = "unknown"

    compact_objects: list[dict[str, Any]] = []
    for obj in obs.objects or ():
        if not isinstance(obj, dict):
            continue
        xy = obj.get("world_xy_m")
        region_str = (
            f"({float(xy[0]):.3f}, {float(xy[1]):.3f})"
            if isinstance(xy, (list, tuple)) and len(xy) >= 2
            else "unknown"
        )
        compact_objects.append(
            {
                "id": obj.get("id"),
                "color": obj.get("color"),
                "kind": obj.get("kind"),
                "region": region_str,
                "world_xy_m": obj.get("world_xy_m"),
                "confidence": obj.get("confidence"),
                "held": False,
                "stable": None,
            }
        )

    board = robot_state.get("board")
    # Observable release signal from simulated pad contact + gripper encoder (no oracle object ID leak).
    gripper_released: bool | None = (not pad_contact_holding) if pad_contact_holding is not None else None
    held_marker = "held_by_pad_contact" if pad_contact_holding is True else None
    return {
        "observation_id": obs.observation_id,
        "sim_time_s": sim_time_s,
        "gripper": gripper_label,
        "gripper_pct": gripper_pct,
        "gripper_aperture_mm": aperture_mm,
        "gripper_released": gripper_released,
        "gripper_release_signal": "simulated_pad_contact+gripper_encoder" if pad_contact_holding is not None else None,
        "joints_deg": robot_state.get("joints_deg"),
        "tool_point_m": robot_state.get("tool_point_m"),
        "calibrated": bool(robot_state.get("calibrated", False)),
        "held_object_id": held_marker,
        "board": {
            "status": board.get("status") if isinstance(board, dict) else None,
            "reprojection_error_px": board.get("reprojection_error_px") if isinstance(board, dict) else None,
            "visible_marker_count": len(board.get("visible_marker_ids") or ()) if isinstance(board, dict) else 0,
        },
        "objects": compact_objects,
    }


class ArucoToolsPluginAdapter:
    """RobotPlugin adapter over `w9line/so101_ArUco-tools` (`ArucoManipulationPlugin`)."""

    backend_sha: str = ARUCO_TOOLS_SHA
    mode_name: str = "aruco"

    def __init__(
        self,
        *,
        seed: int = 0,
        image_size: tuple[int, int] = (720, 1280),
        aruco_root: str | Path | None = None,
        assets_root: str | Path | None = None,
    ) -> None:
        aruco_dir = Path(aruco_root).resolve() if aruco_root else find_aruco_tools_root()
        asset_dir = Path(assets_root).resolve() if assets_root else find_so101_assets_root()
        self.backend_sha = get_aruco_tools_sha(aruco_dir)

        if str(aruco_dir) not in sys.path:
            sys.path.insert(0, str(aruco_dir))

        from robovlm.aruco_manipulation_plugin import ArucoManipulationPlugin
        from robovlm.tool_registry import PluginToolRegistry

        board_cfg = aruco_dir / "config" / "aruco_board.json"
        self._plugin = ArucoManipulationPlugin(
            root=str(asset_dir),
            seed=seed,
            board_config_path=str(board_cfg),
            image_size=image_size,
            fps=30,
        )
        # Warm up MuJoCo offscreen GL renderer + OpenCV ArUco once so subsequent calibrate/pick calls stay < 1s.
        self._plugin.observe()
        self._registry = PluginToolRegistry(self._plugin)
        self._closed = False

    def list_tools(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for entry in self._registry.list_tools():
            fn = entry["function"]
            name = fn["name"]
            if name in _VERIFICATION_TOOL_NAMES:
                desc = f"[verification] {fn.get('description', '')}".strip()
            else:
                desc = str(fn.get("description") or "")
            schema = dict(fn["parameters"])
            if name == "verify_placement":
                schema = {
                    "type": "object",
                    "properties": {"object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]}},
                    "required": [],
                    "additionalProperties": False,
                }
            specs.append(
                ToolSpec(
                    name=name,
                    description=desc,
                    input_schema=schema,
                    preconditions=(),
                    errors=(),
                )
            )
        if hasattr(self._plugin, "_table_zone") and hasattr(self._plugin, "_verify_table_zone_rgb"):
            specs.append(
                ToolSpec(
                    name="verify_zone",
                    description="[verification] Independently verify a cube is stably resting in a named table zone/sector using two fresh RGB captures.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                            "zone_id": {
                                "type": "string",
                                "enum": [
                                    "left",
                                    "center",
                                    "right",
                                    "left_front",
                                    "center_front",
                                    "right_front",
                                    "left_middle",
                                    "center_middle",
                                    "right_middle",
                                    "left_back",
                                    "center_back",
                                    "right_back",
                                ],
                            },
                        },
                        "required": ["object_id", "zone_id"],
                        "additionalProperties": False,
                    },
                )
            )
        if hasattr(self._plugin, "_place_on_cube"):
            specs.append(
                ToolSpec(
                    name="verify_stack",
                    description="[verification] Independently verify upper cube is stably stacked on support cube using fresh RGB captures.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                            "support_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]},
                        },
                        "required": ["object_id", "support_id"],
                        "additionalProperties": False,
                    },
                )
            )
        specs.append(
            ToolSpec(
                name="get_frame",
                description="Capture raw RGB frame from 'front', 'wrist', 'left', or 'right' MuJoCo camera.",
                input_schema={
                    "type": "object",
                    "properties": {"camera": {"type": "string", "enum": ["front", "wrist", "left", "right"]}},
                    "required": ["camera"],
                    "additionalProperties": False,
                },
            )
        )
        return specs

    def invoke_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        args = {} if arguments is None else dict(arguments)
        t0 = time.monotonic()

        if name == "get_frame":
            cam = args.get("camera")
            role_map = {"front": "scene", "wrist": "wrist", "left": "left", "right": "right"}
            if cam not in role_map:
                return ToolResult(
                    action_id="frame-invalid",
                    tool="get_frame",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    error=ErrorInfo(
                        code="INVALID_ARGUMENT",
                        message="camera must be one of 'front', 'wrist', 'left', 'right'",
                        retryable=False,
                    ),
                )
            role = role_map[cam]
            try:
                rgb = self._plugin.sim.render(role)
                h, w = int(rgb.shape[0]), int(rgb.shape[1])
                b64 = base64.b64encode(rgb.tobytes()).decode("ascii")
                return ToolResult(
                    action_id=f"frame-{cam}",
                    tool="get_frame",
                    success=True,
                    status="completed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    output={
                        "camera": cam,
                        "encoding": "rgb8/base64",
                        "width": w,
                        "height": h,
                        "data_base64": b64,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    action_id=f"frame-{cam}-err",
                    tool="get_frame",
                    success=False,
                    status="failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=ErrorInfo(code="FRAME_UNAVAILABLE", message=str(exc), retryable=True),
                )

        if name == "verify_placement":
            obj_id = args.get("object_id")
            if obj_id is not None and obj_id not in {"red", "green", "blue", "yellow"}:
                return ToolResult(
                    action_id="verify-placement-invalid",
                    tool="verify_placement",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    error=ErrorInfo(code="INVALID_ARGUMENT", message="invalid object_id", retryable=False),
                )
            skill_res = self._plugin.execute("verify_placement", {"object_id": obj_id} if obj_id else {})
            ok_vp = skill_res.status == "success"
            out_vp = dict(skill_res.data) if isinstance(skill_res.data, dict) else {}
            err_vp = None
            if not ok_vp:
                err_vp = ErrorInfo(
                    code=str(skill_res.reason or skill_res.status or "PLACEMENT_FAILED"),
                    message=str(out_vp.get("reason") or out_vp.get("failure_reason") or "placement verification failed"),
                    retryable=bool(skill_res.retryable),
                    details=out_vp,
                )
            return ToolResult(
                action_id=f"verify-placement-{obj_id or 'last'}",
                tool="verify_placement",
                success=ok_vp,
                status="completed" if ok_vp else "failed",
                duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                output=out_vp,
                error=err_vp,
            )

        if name == "verify_zone":
            obj_id = args.get("object_id")
            zone_id = args.get("zone_id")
            valid_zones = {
                "left",
                "center",
                "right",
                "left_front",
                "center_front",
                "right_front",
                "left_middle",
                "center_middle",
                "right_middle",
                "left_back",
                "center_back",
                "right_back",
            }
            if obj_id not in {"red", "green", "blue", "yellow"} or zone_id not in valid_zones:
                return ToolResult(
                    action_id="verify-zone-invalid",
                    tool="verify_zone",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    error=ErrorInfo(code="INVALID_ARGUMENT", message="object_id and zone_id required", retryable=False),
                )
            if not (hasattr(self._plugin, "_table_zone") and hasattr(self._plugin, "_verify_table_zone_rgb")):
                return ToolResult(
                    action_id="verify-zone-unsupported",
                    tool="verify_zone",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    error=ErrorInfo(code="UNSUPPORTED", message="zone verification unavailable", retryable=False),
                )
            try:
                zone = self._plugin._table_zone(zone_id)
                verified, report = self._plugin._verify_table_zone_rgb(zone, obj_id)
                out = {"placement_verified": verified, "object_id": obj_id, "zone_id": zone_id, **dict(report)}
                ok_z = verified is True
                return ToolResult(
                    action_id=f"verify-zone-{obj_id}-{zone_id}",
                    tool="verify_zone",
                    success=ok_z,
                    status="completed" if ok_z else "failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    output=out,
                    error=None if ok_z else ErrorInfo(
                        code="PLACEMENT_FAILED" if verified is False else "VERIFICATION_UNAVAILABLE",
                        message=str(report.get("reason") or "zone verification failed"),
                        retryable=False,
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    action_id="verify-zone-err",
                    tool="verify_zone",
                    success=False,
                    status="failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=ErrorInfo(code="VERIFICATION_ERROR", message=str(exc), retryable=False),
                )

        if name == "verify_stack":
            obj_id = args.get("object_id")
            support_id = args.get("support_id")
            if (
                obj_id not in {"red", "green", "blue", "yellow"}
                or support_id not in {"red", "green", "blue", "yellow"}
                or obj_id == support_id
            ):
                return ToolResult(
                    action_id="verify-stack-invalid",
                    tool="verify_stack",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    error=ErrorInfo(code="INVALID_ARGUMENT", message="distinct cube object_id and support_id required", retryable=False),
                )
            try:
                from robovlm.aruco_stack import StackGeometryError, support_top_center, verify_stack_rgb

                frames = []
                for idx in range(2):
                    frames.append(self._plugin.observe())
                    if idx == 0:
                        self._plugin.sim._step(self._plugin.sim._to_ctrl(self._plugin.sim._from_ctrl()), 8)
                try:
                    placement = support_top_center(frames[0], support_id, upper_id=obj_id)
                except StackGeometryError as exc:
                    return ToolResult(
                        action_id=f"verify-stack-{obj_id}-{support_id}",
                        tool="verify_stack",
                        success=False,
                        status="failed",
                        duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                        output={"placement_verified": False, "object_id": obj_id, "support_id": support_id, "reason": exc.reason, **dict(exc.detail)},
                        error=ErrorInfo(code="PLACEMENT_FAILED", message=str(exc.reason), retryable=False),
                    )
                verified, report = verify_stack_rgb(
                    frames,
                    upper_id=obj_id,
                    support_id=support_id,
                    placement=placement,
                    project_upper_xy=getattr(self._plugin, "_project_upper_cube_xy", None),
                )
                out = {"placement_verified": verified, "object_id": obj_id, "support_id": support_id, **dict(report)}
                ok_s = verified is True
                return ToolResult(
                    action_id=f"verify-stack-{obj_id}-{support_id}",
                    tool="verify_stack",
                    success=ok_s,
                    status="completed" if ok_s else "failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    output=out,
                    error=None if ok_s else ErrorInfo(
                        code="PLACEMENT_FAILED" if verified is False else "VERIFICATION_UNAVAILABLE",
                        message=str(report.get("reason") or "stack verification failed"),
                        retryable=False,
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    action_id="verify-stack-err",
                    tool="verify_stack",
                    success=False,
                    status="failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=ErrorInfo(code="VERIFICATION_ERROR", message=str(exc), retryable=False),
                )

        if name == "observe" and not args:
            try:
                obs = self._plugin.observe()
                sim = getattr(self._plugin, "sim", None)
                pad_holding: bool | None = None
                if sim is not None:
                    if hasattr(sim, "_refresh_holding"):
                        sim._refresh_holding()
                    if hasattr(sim, "_holding"):
                        pad_holding = sim._holding is not None
                return ToolResult(
                    action_id=obs.observation_id,
                    tool="observe",
                    success=True,
                    status="completed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    output=_format_observe_output(obs, pad_contact_holding=pad_holding),
                )
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    action_id="observe-err",
                    tool="observe",
                    success=False,
                    status="failed",
                    duration_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error=ErrorInfo(code="BACKEND_UNAVAILABLE", message=str(exc), retryable=True),
                )

        raw = self._registry.invoke_tool(name, args)
        ok = bool(raw.get("success", False))
        status_raw = str(raw.get("status", "failed"))
        mapped_status = "completed" if ok else "failed"

        error_obj: ErrorInfo | None = None
        if not ok:
            if isinstance(raw.get("error"), dict):
                err_d = raw["error"]
                error_obj = ErrorInfo(
                    code=str(err_d.get("code") or "PLUGIN_ERROR"),
                    message=str(err_d.get("message") or "tool failed"),
                    retryable=bool(err_d.get("retryable", False)),
                )
            else:
                reason = str(raw.get("reason") or status_raw or "ACTION_FAILED")
                out_data = raw.get("output") if isinstance(raw.get("output"), dict) else {}
                fail_detail = out_data.get("failure_reason") or out_data.get("reason") or reason
                error_obj = ErrorInfo(
                    code=reason,
                    message=str(fail_detail),
                    retryable=bool(raw.get("retryable", False)),
                    details=dict(out_data),
                )

        return ToolResult(
            action_id=str(raw.get("action_id") or name),
            tool=name,
            success=ok,
            status=mapped_status,
            duration_ms=float(raw.get("duration_ms", 0.0)),
            output=raw.get("output") if isinstance(raw.get("output"), dict) else None,
            error=error_obj,
        )

    def admin_reset(self, *, seed: int | None = None) -> None:
        self._plugin.reset(seed)
        self._plugin.observe()

    def close(self) -> None:
        if not self._closed:
            self._plugin.close()
            self._closed = True
