"""Offline unit tests for VLMPlanner, PNG frame encoding, format repair, and trace redaction."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from orchestrator.cli import build_transfer_goal
from orchestrator.contracts import RunLimits
from orchestrator.loop import run
from orchestrator.planners.vlm import (
    DEFAULT_LOCAL_QWEN_MODEL,
    DEFAULT_ROUTERAI_MODEL,
    DEFAULT_ROUTERAI_URL,
    VLMConfig,
    VLMPlanner,
    encode_rgb8_base64_to_png_data_url,
)
from plugins.mock import MockOraclePlugin
from plugins.oracle import SyntheticFirstGraspFaultPlugin


def _fake_rgb_frame(width: int = 4, height: int = 3) -> dict[str, Any]:
    raw = bytes([255, 0, 0] * (width * height))
    return {
        "encoding": "rgb8/base64",
        "width": width,
        "height": height,
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


def test_encode_rgb8_base64_produces_valid_png_data_url() -> None:
    frame = _fake_rgb_frame(4, 3)
    data_url = encode_rgb8_base64_to_png_data_url(frame["data_base64"], frame["width"], frame["height"])

    assert data_url.startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(data_url.split(",", 1)[1])
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"IHDR" in png_bytes
    assert b"IDAT" in png_bytes
    assert b"IEND" in png_bytes


def test_vlm_config_from_env_profiles(monkeypatch) -> None:
    monkeypatch.delenv("MTR_BASE_URL", raising=False)
    monkeypatch.delenv("MTR_MODEL", raising=False)
    monkeypatch.setenv("MTR_API_KEY", "test-placeholder-token")

    cfg = VLMConfig.from_env(profile="mtr")
    assert cfg.base_url == DEFAULT_ROUTERAI_URL
    assert cfg.model == DEFAULT_ROUTERAI_MODEL
    assert cfg.api_key == "test-placeholder-token"

    router_cfg = VLMConfig.from_env(profile="routerai")
    assert router_cfg.base_url == "https://routerai.ru/api/v1"
    assert router_cfg.model == "google/gemini-3.1-flash-lite"

    qwen_cfg = VLMConfig.from_env(profile="local_qwen")
    assert qwen_cfg.base_url == "http://127.0.0.1:8080/v1"
    assert qwen_cfg.model == DEFAULT_LOCAL_QWEN_MODEL


def test_vlm_planner_format_repair_and_frame_not_leaked_to_trace(tmp_path: Path) -> None:
    recorded_payloads: list[dict[str, Any]] = []
    recorded_headers: list[dict[str, str]] = []
    responses = iter(
        [
            # First attempt: invalid extra field -> triggers single format repair
            '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01","extra":true}}',
            # Repair attempt: valid fenced JSON pick
            '```json\n{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}\n```',
            # Next step: valid place
            '{"type":"tool_call","tool":"place","arguments":{"destination":{"kind":"region","region":"left"}}}',
        ]
    )

    def _fake_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        assert url == "https://mtr.example/v1/chat/completions"
        recorded_payloads.append(payload)
        recorded_headers.append(headers)
        return {"choices": [{"message": {"content": next(responses)}}]}

    secret_marker = "DO_NOT_LEAK_TO_JSONL_TRACE"
    cfg = VLMConfig(
        base_url="https://mtr.example/v1",
        model="deepseek-v4.1-flash",
        api_key=secret_marker,
        frame_mode="front",
    )
    planner = VLMPlanner(cfg, transport=_fake_transport, frame_provider=lambda cam: _fake_rgb_frame(4, 3))
    plugin = MockOraclePlugin(seed=0)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    trace_file = tmp_path / "vlm_trace.jsonl"

    result = run(
        goal,
        planner,
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2, max_format_repairs=1),
        trace_path=trace_file,
    )

    assert result.success is True
    assert result.reason == "goal_satisfied"
    assert result.steps_executed == 2
    assert len(recorded_payloads) == 3

    # Verify separate goal and scene fields + attached PNG image_url
    first_user_content = recorded_payloads[0]["messages"][1]["content"]
    assert isinstance(first_user_content, list)
    text_json = json.loads(first_user_content[0]["text"])
    assert "goal_instruction" in text_json
    assert "goal_predicate" in text_json
    assert "scene_state" in text_json
    assert first_user_content[1]["type"] == "image_url"
    assert first_user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")

    # Second call must contain format_repair_error
    repair_json = json.loads(recorded_payloads[1]["messages"][1]["content"][0]["text"])
    assert "format_repair_error" in repair_json

    # Trace JSONL must NEVER contain secrets or base64 PNG frames
    trace_text = trace_file.read_text(encoding="utf-8")
    assert secret_marker not in trace_text
    assert "data:image/png;base64," not in trace_text


def test_vlm_planner_recovery_after_injected_grasp_failure() -> None:
    responses = iter(
        [
            '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}',
            '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}',
            '{"type":"tool_call","tool":"place","arguments":{"destination":{"kind":"region","region":"left"}}}',
        ]
    )

    def _fake_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        return {"choices": [{"message": {"content": next(responses)}}]}

    cfg = VLMConfig(base_url="https://mtr.example/v1", model="deepseek-v4.1-flash", frame_mode="none")
    planner = VLMPlanner(cfg, transport=_fake_transport)
    plugin = SyntheticFirstGraspFaultPlugin(MockOraclePlugin(seed=0), fail_pick_call_number=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        planner,
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        fault_source="injected_adapter_fault",
    )

    assert result.success is True
    assert result.steps_executed == 3
    assert result.pick_attempts == 2


def test_vlm_planner_receives_plan_obs_seq_failure_analysis_and_can_release_foreign_object() -> None:
    recorded_user_jsons: list[dict[str, Any]] = []
    responses = iter(
        [
            '{"type":"tool_call","tool":"release","arguments":{}}',
            '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}',
            '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}',
            '{"type":"tool_call","tool":"place","arguments":{"destination":{"kind":"region","region":"left"}}}',
        ]
    )

    def _fake_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        recorded_user_jsons.append(json.loads(payload["messages"][1]["content"]))
        return {"choices": [{"message": {"content": next(responses)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    cfg = VLMConfig(base_url="https://routerai.ru/api/v1", model="google/gemini-3.1-flash-lite", frame_mode="none")
    planner = VLMPlanner(cfg, transport=_fake_transport)
    base = MockOraclePlugin(seed=0, enable_release=True)
    base._held_object_id = "blue_cube_01"
    base._gripper = "holding"
    base._objects["blue_cube_01"]["held"] = True
    plugin = SyntheticFirstGraspFaultPlugin(base, fail_pick_call_number=1)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")

    result = run(
        goal,
        planner,
        plugin,
        limits=RunLimits(max_actions=6, max_pick_attempts=2),
        fault_source="injected_adapter_fault",
    )

    assert result.success is True
    assert [s["obs_seq"] for s in recorded_user_jsons] == [1, 2, 3, 4]
    assert recorded_user_jsons[0]["active_plan"]["steps"][0]["action"] == "release"
    assert recorded_user_jsons[2]["failure_analysis"]["error_code"] == "GRASP_FAILED"
    assert recorded_user_jsons[2]["active_plan"]["status"] == "replanned"
    assert len(planner.usage_history) == 4


def test_vlm_config_blocks_cross_host_key_inheritance_and_hides_api_key_in_repr(monkeypatch) -> None:
    import pytest
    from orchestrator import cli

    router_secret = "mtr_single_secret_98765"
    for var in ("MTR_BASE_URL", "MTR_MODEL", "ROUTERAI_BASE_URL", "ROUTERAI_MODEL", "ROUTERAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MTR_API_KEY", router_secret)

    cfg = VLMConfig.from_env(profile="routerai")
    assert cfg.api_key == router_secret
    assert router_secret not in repr(cfg)
    assert router_secret not in str(cfg)

    # Overriding --vlm-base-url to another host must NOT silently inherit MTR_API_KEY.
    with pytest.raises(ValueError, match="host changed"):
        VLMConfig.from_env(profile="routerai", base_url="http://127.0.0.1:8080/v1")

    with pytest.raises(ValueError, match="host changed"):
        cli.main(
            [
                "--instruction",
                "Move red_cube_01 to left",
                "--backend",
                "mock",
                "--planner",
                "vlm",
                "--vlm-base-url",
                "https://other-host.example/v1",
            ]
        )

    # Explicit no-auth mode clears key cleanly and sends no Authorization header.
    anon = VLMConfig.from_env(profile="routerai", base_url="http://127.0.0.1:8080/v1", auth_mode="none")
    assert anon.api_key is None
    assert anon.auth_mode == "none"
    assert "Authorization" not in VLMPlanner(anon)._headers()

    # Explicit host key binds cleanly without inheriting RouterAI's key.
    other = VLMConfig.from_env(profile="routerai", base_url="https://other-host.example/v1", api_key="other-host-key")
    assert other.api_key == "other-host-key"
    assert "other-host-key" not in repr(other)


def test_vlm_planner_counts_http_attempts_before_transport_even_without_usage_or_on_timeout() -> None:
    import pytest
    from orchestrator.contracts import PlannerTransportError, StepContext

    seq = iter(
        [
            {"choices": [{"message": {"content": '{"type":"tool_call","tool":"pick","arguments":{"target":"red_cube_01"}}'}}]},  # no usage!
            TimeoutError("read timed out"),
        ]
    )

    def _transport(_url: str, _payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        nxt = next(seq)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    cfg = VLMConfig(base_url="https://routerai.ru/api/v1", model="google/gemini-3.1-flash-lite", frame_mode="none")
    planner = VLMPlanner(cfg, transport=_transport)
    goal = build_transfer_goal("Move red_cube_01 to left", "red_cube_01", "left")
    ctx = StepContext(
        instruction=goal.instruction,
        goal=goal,
        allowed_tools=(),
        observation={"sim_time_s": 0.0, "gripper": "open", "held_object_id": None, "objects": []},
        last_step=None,
        step_index=1,
        remaining_actions=6,
        remaining_pick_attempts=2,
    )

    dec = planner.choose(ctx)
    assert dec.tool == "pick"
    assert planner.request_count == 1
    assert len(planner.call_history) == 1
    assert planner.call_history[0]["usage"] is None
    assert planner.call_history[0]["status"] == "ok"

    with pytest.raises(PlannerTransportError):
        planner.choose(ctx)
    assert planner.request_count == 2
    assert len(planner.call_history) == 2
    assert planner.call_history[1]["status"] == "transport_error"



