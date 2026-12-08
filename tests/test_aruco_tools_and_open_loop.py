"""Tests for open-tool VLM loop, demo server ArUco mode, and ArucoToolsPluginAdapter."""
from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

import demo.server as demo_server
from demo.server import create_server
from orchestrator.contracts import ErrorInfo, RobotPlugin, ToolResult, ToolSpec
from orchestrator.open_tool_loop import OpenToolLimits, OpenToolVLMClient, run_open_tool_loop
from orchestrator.planners.vlm import VLMConfig


class _FakeArucoPlugin(RobotPlugin):
    """Deterministic in-memory stand-in matching ArucoToolsPluginAdapter tool schemas."""

    def __init__(self, *, fail_picks: set[int] | None = None) -> None:
        self._fail_picks = set(fail_picks or ())
        self._pick_calls = 0
        self.calibrated = False
        self.held: str | None = None
        self.placed_in_box = False
        self._rgb_b64 = base64.b64encode(bytes([120, 40, 40] * 16)).decode("ascii")

    def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="calibrate",
                description="Calibrate ArUco board",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="observe",
                description="Observe scene",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="pick",
                description="Pick cube",
                input_schema={
                    "type": "object",
                    "properties": {"object_id": {"type": "string", "enum": ["red", "green", "blue", "yellow"]}},
                    "required": ["object_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="place",
                description="Place into box",
                input_schema={
                    "type": "object",
                    "properties": {"target_id": {"type": "string", "enum": ["box"]}},
                    "required": ["target_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_frame",
                description="Capture camera RGB",
                input_schema={
                    "type": "object",
                    "properties": {"camera": {"type": "string", "enum": ["front", "wrist"]}},
                    "required": ["camera"],
                    "additionalProperties": False,
                },
            ),
        ]

    def _obs_dict(self) -> dict[str, Any]:
        return {
            "sim_time_s": 1.25,
            "calibrated": self.calibrated,
            "gripper": "holding" if self.held else "open",
            "held_object_id": self.held,
            "objects": [
                {
                    "id": "red",
                    "color": "red",
                    "kind": "cube",
                    "region": "box" if self.placed_in_box else "table",
                    "held": self.held == "red",
                    "stable": True,
                }
            ],
        }

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        def _ok(output: dict[str, Any]) -> ToolResult:
            return ToolResult(action_id=f"fake_{name}", tool=name, status="completed", success=True, output=output, duration_ms=1.0)

        def _err(code: str, msg: str, *, retryable: bool = True) -> ToolResult:
            return ToolResult(
                action_id=f"fake_{name}",
                tool=name,
                status="failed",
                success=False,
                error=ErrorInfo(code=code, message=msg, retryable=retryable),
                duration_ms=1.0,
            )

        if name == "observe":
            return _ok(self._obs_dict())
        if name == "get_frame":
            return _ok(
                {
                    "camera": arguments.get("camera", "front"),
                    "width": 4,
                    "height": 4,
                    "encoding": "rgb8/base64",
                    "data_base64": self._rgb_b64,
                }
            )
        if name == "calibrate":
            self.calibrated = True
            return _ok({"calibrated": True, "reprojection_error_px": 0.65})
        if name == "pick":
            self._pick_calls += 1
            if self._pick_calls in self._fail_picks:
                return _err("GRASP_FAILED", "Cube slipped", retryable=True)
            self.held = str(arguments["object_id"])
            return _ok({"picked": self.held})
        if name == "place":
            if self.held is None:
                return _err("NOT_HOLDING", "Nothing held", retryable=True)
            self.held = None
            self.placed_in_box = True
            return _ok({"placement_verified": True})
        return _err("UNKNOWN_TOOL", name, retryable=False)

    def admin_reset(self, *, seed: int = 0, scenario: str = "tabletop") -> None:
        self.calibrated = False
        self.held = None
        self.placed_in_box = False

    def close(self) -> None:
        return


def _resp(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55, "cost": 0.01},
    }


def test_open_tool_loop_completes_calibrate_pick_place_with_validation_recovery() -> None:
    plugin = _FakeArucoPlugin()
    decisions = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "calibrate board first"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "purple"}, "rationale": "bad enum test"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick red cube"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place in box"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "Red cube placed in box"},
        ]
    )

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        return _resp(next(decisions))

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="front"),
        transport=_transport,
    )
    events: list[dict[str, Any]] = []
    result = run_open_tool_loop(
        instruction="Положи красный кубик в зелёную коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=5, timeout_s=30.0),
        on_event=events.append,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert plugin.calibrated is True
    assert plugin.placed_in_box is True
    step_events = [e for e in events if e.get("event_type") == "step"]
    assert any(e.get("status") == "rejected" for e in step_events)
    assert len(client.call_history) == 5


def test_open_tool_loop_enforces_pick_budget() -> None:
    plugin = _FakeArucoPlugin(fail_picks={1, 2, 3})

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        return _resp({"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "retry"})

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key="sk-test", frame_mode="none"),
        transport=_transport,
    )
    result = run_open_tool_loop(
        instruction="Возьми красный кубик",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=10, max_pick_attempts=2, timeout_s=30.0),
    )

    assert result.success is False
    assert result.reason == "pick_budget_exhausted"
    assert result.pick_attempts == 2


def test_open_tool_loop_reports_redacted_http_401_without_key_leak() -> None:
    plugin = _FakeArucoPlugin()
    secret = "sk-open-tool-super-secret-401"

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(f'{{"error":"invalid key {secret}"}}'.encode("utf-8")),
        )

    client = OpenToolVLMClient(
        VLMConfig(base_url="https://example.test/v1", model="test-vlm", api_key=secret, frame_mode="none"),
        transport=_transport,
    )
    events: list[dict[str, Any]] = []
    result = run_open_tool_loop(
        instruction="Положи красный кубик в коробку",
        client=client,
        plugin=plugin,
        limits=OpenToolLimits(max_actions=5, max_pick_attempts=2, timeout_s=30.0),
        on_event=events.append,
    )

    assert result.success is False
    assert result.reason == "vlm_transport_error"
    assert "HTTP 401" in result.final_report.explanation
    assert secret not in json.dumps(events)
    assert secret not in result.final_report.explanation


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _read_sse(url: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_demo_server_aruco_open_tools_mode_and_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTR_API_KEY", raising=False)
    monkeypatch.delenv("ROUTERAI_API_KEY", raising=False)
    form_secret = "sk-aruco-ui-secret-do-not-leak"

    def _plugin_factory(backend: str, fault_mode: str, seed: int, scenario: str) -> tuple[Any, str, str | None]:
        assert backend == "aruco"
        return _FakeArucoPlugin(), "aruco-test-sha", None

    decisions = iter(
        [
            {"type": "tool_call", "tool": "calibrate", "arguments": {}, "rationale": "cal"},
            {"type": "tool_call", "tool": "pick", "arguments": {"object_id": "red"}, "rationale": "pick"},
            {"type": "tool_call", "tool": "place", "arguments": {"target_id": "box"}, "rationale": "place"},
            {"type": "finish", "success": True, "reason": "goal_satisfied", "summary": "done"},
        ]
    )
    seen_auth: list[str] = []

    def _transport(_url: str, _payload: dict[str, Any], headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        seen_auth.append(headers.get("Authorization", ""))
        return _resp(next(decisions))

    def _patched_client(cfg: VLMConfig, **kw: Any) -> OpenToolVLMClient:
        kw["transport"] = _transport
        return OpenToolVLMClient(cfg, **kw)

    monkeypatch.setattr(demo_server, "OpenToolVLMClient", _patched_client)

    srv = create_server(host="127.0.0.1", port=0, default_backend="aruco", plugin_factory=_plugin_factory)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert 'value="aruco"' in html
            assert 'value="vlm_open_tools"' in html
            assert "Mock stub" not in html
            assert "frameScrubber" not in html

        code_bad, err_bad = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "test",
                "backend": "aruco",
                "planner_mode": "vlm_roles",
                "api_key": form_secret,
            },
        )
        assert code_bad == 400
        assert err_bad["error"] == "invalid_request"

        code, started = _http_json(
            f"{base}/api/runs",
            method="POST",
            body={
                "instruction": "Положи красный кубик в зелёную коробку",
                "backend": "aruco",
                "planner_mode": "vlm_open_tools",
                "playback_speed": 0,
                "frame_mode": "front",
                "api_key": form_secret,
            },
        )
        assert code == 202
        assert form_secret not in json.dumps(started)

        events = _read_sse(f"{base}{started['events_url']}")
        assert form_secret not in json.dumps(events)
        assert seen_auth and all(h == f"Bearer {form_secret}" for h in seen_auth)
        assert any(e.get("event_type") == "tool_catalog" for e in events)
        assert any(e.get("event_type") == "role_decision" and e.get("role") == "open_vlm" for e in events)
        final_ev = [e for e in events if e.get("event_type") == "final"][-1]
        assert final_ev["success"] is True
        assert final_ev["vlm_stats"]["http_requests"] == 4
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.mujoco
def test_aruco_tools_plugin_adapter_real_mujoco_pick_and_place() -> None:
    from plugins.aruco_tools import ArucoToolsPluginAdapter, find_aruco_tools_root

    if find_aruco_tools_root() is None:
        pytest.skip("so101_ArUco-tools sibling repo not installed")

    plugin = ArucoToolsPluginAdapter(seed=0)
    try:
        tools = {t.name for t in plugin.list_tools()}
        assert {"calibrate", "observe", "locate", "pick", "place", "move_to", "move_small", "get_frame"} <= tools
        obs = plugin.invoke_tool("observe", {})
        assert obs.success is True
        cal = plugin.invoke_tool("calibrate", {})
        assert cal.success is True
        pick = plugin.invoke_tool("pick", {"object_id": "red"})
        assert pick.success is True
        place = plugin.invoke_tool("place", {"target_id": "box"})
        assert place.success is True
        frame = plugin.invoke_tool("get_frame", {"camera": "front"})
        assert frame.success is True
        assert frame.output["width"] == 1280
        assert frame.output["height"] == 720
    finally:
        plugin.close()
