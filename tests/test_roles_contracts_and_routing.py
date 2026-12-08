"""Offline Stage 1 unit tests for six-role contracts, routing, VLM client, and deterministic decider."""
from __future__ import annotations

import base64
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from orchestrator.contracts import FrameUnavailableError, PlannerTransportError
from orchestrator.planners.vlm import DEFAULT_ROUTERAI_MODEL, DEFAULT_ROUTERAI_URL
from orchestrator.roles import (
    ALL_ROLES,
    DeterministicRoleDecider,
    MissionAssessment,
    RecoveryDecision,
    RoleRequest,
    RoleRoutingConfig,
    RoleValidationError,
    StepAssessment,
    SubtaskAssessment,
    TaskPlan,
    ToolPlan,
    VLMRoleClient,
    WorkflowLimits,
    parse_role_output,
)


def _sample_scene(*, held_object_id: str | None = None, gripper: str = "open") -> dict[str, Any]:
    return {
        "api_version": "1.0",
        "sim_time_s": 1.2,
        "gripper": gripper,
        "held_object_id": held_object_id,
        "objects": [
            {"id": "red_cube_01", "color": "red", "kind": "cube", "region": "right", "held": held_object_id == "red_cube_01", "stable": held_object_id != "red_cube_01"},
            {"id": "blue_cube_01", "color": "blue", "kind": "cube", "region": "center", "held": held_object_id == "blue_cube_01", "stable": held_object_id != "blue_cube_01"},
            {"id": "yellow_cube_01", "color": "yellow", "kind": "cube", "region": "center", "held": held_object_id == "yellow_cube_01", "stable": held_object_id != "yellow_cube_01"},
            {"id": "green_container_01", "color": "green", "kind": "container", "region": "left", "held": False, "stable": False},
        ],
    }


def _tiny_rgb_frame(camera: str = "front") -> dict[str, Any]:
    raw = (b"\xd0\x20\x20" * (4 * 3)) if camera == "front" else (b"\x20\x60\xd0" * (4 * 3))
    return {
        "camera": camera,
        "encoding": "rgb8/base64",
        "width": 4,
        "height": 3,
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


def test_all_six_role_schemas_parse_strictly() -> None:
    tp = parse_role_output(
        "decompose",
        {
            "status": "ok",
            "task_plan_version": 1,
            "subtasks": [
                {
                    "subtask_id": "s1",
                    "instruction": "Move red cube to left",
                    "target_object": "red_cube_01",
                    "destination": {"kind": "region", "region": "left"},
                },
                {
                    "subtask_id": "s2",
                    "instruction": "Move blue cube to right",
                    "target_object": "blue_cube_01",
                    "destination": {"kind": "region", "region": "right"},
                },
            ],
            "reason": "ordered_multi_transfer",
        },
    )
    assert isinstance(tp, TaskPlan)
    assert [s.target_object for s in tp.subtasks] == ["red_cube_01", "blue_cube_01"]

    tool_plan = parse_role_output(
        "tool_plan",
        {
            "status": "ok",
            "subtask_id": "s1",
            "tool_plan_version": 1,
            "base_obs_seq": 1,
            "steps": [
                {"tool": "pick", "arguments": {"target": "red_cube_01"}, "expected_postcondition": "holding_target"},
                {"tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}, "expected_postcondition": "object_in_region_released"},
            ],
            "reason": "nominal_plan",
        },
    )
    assert isinstance(tool_plan, ToolPlan)
    assert len(tool_plan.steps) == 2

    sa = parse_role_output(
        "step_verify",
        {
            "status": "passed",
            "reason_code": "step_confirmed",
            "evidence": ["cube_held_in_wrist", "held_object_id_matches"],
            "state_matches_expected": True,
        },
    )
    assert isinstance(sa, StepAssessment)

    rd = parse_role_output(
        "recovery",
        {
            "action": "replan_subtask",
            "reason_code": "object_lost_replan_pick",
            "suggested_tool_hint": "pick",
        },
    )
    assert isinstance(rd, RecoveryDecision)

    ma = parse_role_output(
        "mission_verify",
        {
            "decision": "complete",
            "reason_code": "mission_verified",
            "summary": "Both cubes verified in target regions.",
        },
    )
    assert isinstance(ma, MissionAssessment)

    sub = parse_role_output(
        "subtask_verify",
        {
            "decision": "complete",
            "reason_code": "subtask_verified",
            "unmet_condition": None,
        },
    )
    assert isinstance(sub, SubtaskAssessment)


@pytest.mark.parametrize(
    ("role", "bad_payload"),
    [
        # Extra key rejected
        (
            "decompose",
            {"status": "rejected", "task_plan_version": 1, "subtasks": [], "reason": "ambiguous_goal", "extra": 1},
        ),
        # Rejected TaskPlan must not contain subtasks
        (
            "decompose",
            {
                "status": "rejected",
                "task_plan_version": 1,
                "subtasks": [
                    {"subtask_id": "s1", "instruction": "a", "target_object": "red_cube_01", "destination": {"kind": "region", "region": "left"}}
                ],
                "reason": "ambiguous_goal",
            },
        ),
        # Duplicate cube in v1.1 TaskPlan rejected
        (
            "decompose",
            {
                "status": "ok",
                "task_plan_version": 1,
                "subtasks": [
                    {"subtask_id": "s1", "instruction": "a", "target_object": "red_cube_01", "destination": {"kind": "region", "region": "left"}},
                    {"subtask_id": "s2", "instruction": "b", "target_object": "red_cube_01", "destination": {"kind": "region", "region": "right"}},
                ],
                "reason": "ordered_multi_transfer",
            },
        ),
        # ToolPlan cannot be empty when status='ok'
        (
            "tool_plan",
            {"status": "ok", "subtask_id": "s1", "tool_plan_version": 1, "base_obs_seq": 1, "steps": [], "reason": "empty"},
        ),
        # Invalid expected_postcondition string
        (
            "tool_plan",
            {
                "status": "ok",
                "subtask_id": "s1",
                "tool_plan_version": 1,
                "base_obs_seq": 1,
                "steps": [{"tool": "pick", "arguments": {"target": "red_cube_01"}, "expected_postcondition": "free_text"}],
                "reason": "bad_post",
            },
        ),
        # StepAssessment requires >= 1 evidence item
        ("step_verify", {"status": "passed", "reason_code": "ok", "evidence": [], "state_matches_expected": True}),
        # RecoveryDecision rejects invalid action
        ("recovery", {"action": "ignore", "reason_code": "bad", "suggested_tool_hint": None}),
        # MissionAssessment rejects non-snake_case reason_code
        ("mission_verify", {"decision": "stop", "reason_code": "Bad Code!", "summary": "stopped"}),
        # SubtaskAssessment rejects unknown decision
        ("subtask_verify", {"decision": "retry", "reason_code": "incomplete", "unmet_condition": "stable"}),
    ],
)
def test_role_parsers_reject_invalid_payloads(role: Any, bad_payload: dict[str, Any]) -> None:
    with pytest.raises(RoleValidationError) as exc_info:
        parse_role_output(role, bad_payload)
    assert exc_info.value.role == role
    assert exc_info.value.code == "INVALID_ROLE_OUTPUT"


def test_role_routing_defaults_and_independent_per_role_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("MTR_BASE_URL", "MTR_MODEL", "ROUTERAI_BASE_URL", "ROUTERAI_MODEL", "ROUTERAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for r in ALL_ROLES:
        for suffix in ("BASE_URL", "MODEL", "API_KEY", "FRAME_MODE", "TIMEOUT_S"):
            monkeypatch.delenv(f"SO101_ROLE_{r.upper()}_{suffix}", raising=False)
    monkeypatch.setenv("MTR_API_KEY", "test-routerai-key")

    default_cfg = RoleRoutingConfig.from_env(profile="routerai")
    for role in ALL_ROLES:
        route = default_cfg.for_role(role)
        assert route.base_url == DEFAULT_ROUTERAI_URL
        assert route.model == DEFAULT_ROUTERAI_MODEL
        assert route.api_key == "test-routerai-key"
        assert route.frame_mode == ("front" if role == "step_verify" else "none")

    cfg_file = tmp_path / "roles.json"
    cfg_file.write_text(
        json.dumps(
            {
                "defaults": {"model": DEFAULT_ROUTERAI_MODEL},
                "roles": {
                    "decompose": {"model": "qwen/qwen-2.5-vl-72b", "frame_mode": "front"},
                    "recovery": {"max_tokens": 512},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SO101_ROLE_RECOVERY_MODEL", "anthropic/claude-haiku-4.5")
    custom_cfg = RoleRoutingConfig.from_env(profile="routerai", config_path=cfg_file)
    assert custom_cfg.for_role("decompose").model == "qwen/qwen-2.5-vl-72b"
    assert custom_cfg.for_role("decompose").frame_mode == "front"
    assert custom_cfg.for_role("recovery").model == "anthropic/claude-haiku-4.5"
    assert custom_cfg.for_role("recovery").max_tokens == 512
    assert custom_cfg.for_role("tool_plan").model == DEFAULT_ROUTERAI_MODEL
    assert custom_cfg.for_role("step_verify").frame_mode == "front"


def test_vlm_role_client_attaches_png_for_step_verify_repairs_json_and_tracks_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "mtr_secret_should_never_leak"
    monkeypatch.setenv("MTR_API_KEY", secret)
    cfg = RoleRoutingConfig.from_env(profile="routerai")

    calls: list[dict[str, Any]] = []
    replies = iter(
        [
            {
                "choices": [{"message": {"content": '{"status":"passed","reason_code":"ok"}'}}],  # missing required keys -> triggers repair
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "cost": 0.01},
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "passed",
                                    "reason_code": "pick_confirmed",
                                    "evidence": ["red_cube_held_in_wrist"],
                                    "state_matches_expected": True,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140, "cost": 0.02},
            },
        ]
    )

    def _fake_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        calls.append({"url": url, "payload": payload, "headers": headers, "timeout_s": timeout_s})
        return next(replies)

    client = VLMRoleClient(
        cfg,
        transport=_fake_post,
        frame_provider=lambda cam: _tiny_rgb_frame(cam),
        max_format_repairs=1,
    )
    res = client.decide(
        "step_verify",
        RoleRequest(
            role="step_verify",
            payload={
                "active_subtask": {"subtask_id": "s1", "target_object": "red_cube_01"},
                "executed_call": {"tool": "pick", "arguments": {"target": "red_cube_01"}},
                "plugin_result": {"success": True, "status": "completed"},
                "state_after": _sample_scene(held_object_id="red_cube_01", gripper="holding"),
            },
            remaining_timeout_s=12.5,
        ),
    )
    assert isinstance(res.parsed, StepAssessment)
    assert res.format_repairs == 1
    assert res.frame_attached is True
    assert res.frame_camera == "front"
    assert res.usage == {"prompt_tokens": 220, "completion_tokens": 30, "total_tokens": 250, "cost": pytest.approx(0.03)}

    # Check stateless single-turn message format and PNG attachment.
    assert len(calls) == 2
    assert calls[0]["timeout_s"] == pytest.approx(12.5)
    user_content = calls[1]["payload"]["messages"][1]["content"]
    assert isinstance(user_content, list)
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "format_repair_error" in json.loads(user_content[0]["text"])
    assert secret not in json.dumps(client.call_history)


def test_vlm_role_client_raises_on_missing_frame_and_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MTR_API_KEY", "test-key")
    cfg = RoleRoutingConfig.from_env(profile="routerai")

    no_frame_client = VLMRoleClient(cfg, frame_provider=lambda _cam: None)
    with pytest.raises(FrameUnavailableError):
        no_frame_client.decide(
            "step_verify",
            RoleRequest(role="step_verify", payload={"obs_seq": 2}),
        )

    def _boom(*_args: Any) -> dict[str, Any]:
        raise urllib.error.URLError("routerai unreachable")

    net_fail_client = VLMRoleClient(cfg, transport=_boom)
    with pytest.raises(PlannerTransportError):
        net_fail_client.decide(
            "decompose",
            RoleRequest(role="decompose", payload={"instruction": "Move red cube to left", "scene_state": _sample_scene()}),
        )


def test_deterministic_role_decider_preserves_order_and_recovery_policies() -> None:
    decider = DeterministicRoleDecider()
    obs = _sample_scene()

    # Ordered 2-cube decomposition preserves exact sequence.
    r1 = decider.decide(
        "decompose",
        RoleRequest(role="decompose", payload={"instruction": "Сначала красный влево, потом синий вправо", "scene_state": obs}),
    )
    assert isinstance(r1.parsed, TaskPlan)
    assert r1.parsed.status == "ok"
    assert [s.target_object for s in r1.parsed.subtasks] == ["red_cube_01", "blue_cube_01"]
    assert [s.destination["region"] for s in r1.parsed.subtasks] == ["left", "right"]

    r1_rev = decider.decide(
        "decompose",
        RoleRequest(role="decompose", payload={"instruction": "Сначала синий вправо, потом красный влево", "scene_state": obs}),
    )
    assert isinstance(r1_rev.parsed, TaskPlan)
    assert [s.target_object for s in r1_rev.parsed.subtasks] == ["blue_cube_01", "red_cube_01"]

    # Same-cube conflicting regions rejected.
    bad_same = decider.decide(
        "decompose",
        RoleRequest(role="decompose", payload={"instruction": "Move red cube to left then red cube to right", "scene_state": obs}),
    )
    assert isinstance(bad_same.parsed, TaskPlan)
    assert bad_same.parsed.status == "rejected"
    assert bad_same.parsed.subtasks == ()

    # OBJECT_LOST with empty gripper (even with retryable=False) never proposes retry_step on place.
    rec = decider.decide(
        "recovery",
        RoleRequest(
            role="recovery",
            payload={
                "error_code": "OBJECT_LOST",
                "retryable": False,
                "failed_call": {"tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}},
                "active_subtask": {"subtask_id": "s1", "instruction": "Move red cube to left", "target_object": "red_cube_01", "destination": {"kind": "region", "region": "left"}},
                "state_after": _sample_scene(held_object_id=None, gripper="open"),
                "remaining_actions": 4,
                "remaining_pick_attempts": 1,
                "has_release": True,
            },
        ),
    )
    assert isinstance(rec.parsed, RecoveryDecision)
    assert rec.parsed.action == "replan_subtask"

    # WorkflowLimits rejects negative or non-finite values.
    with pytest.raises(ValueError):
        WorkflowLimits(timeout_s=float("nan"))


def test_role_route_hides_api_key_and_rejects_cross_host_inheritance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router_secret = "mtr_router_secret_should_stay_bound_to_routerai"
    other_secret = "other_provider_key_999"
    for var in ("MTR_BASE_URL", "MTR_MODEL", "ROUTERAI_BASE_URL", "ROUTERAI_MODEL", "ROUTERAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for r in ALL_ROLES:
        for suffix in ("BASE_URL", "MODEL", "API_KEY", "AUTH_MODE", "FRAME_MODE", "TIMEOUT_S"):
            monkeypatch.delenv(f"SO101_ROLE_{r.upper()}_{suffix}", raising=False)
    monkeypatch.setenv("MTR_API_KEY", router_secret)

    cfg = RoleRoutingConfig.from_env(profile="routerai")
    route_repr = repr(cfg.for_role("decompose"))
    assert router_secret not in route_repr
    assert router_secret not in str(cfg.for_role("decompose"))

    # Changing host without explicit key or auth_mode='none' is rejected.
    with pytest.raises(ValueError, match="host changed"):
        cfg.with_override("decompose", base_url="http://127.0.0.1:8080/v1", model="local-qwen")

    monkeypatch.setenv("SO101_ROLE_DECOMPOSE_BASE_URL", "https://api.other-llm.example/v1")
    with pytest.raises(ValueError, match="host changed"):
        RoleRoutingConfig.from_env(profile="routerai")
    monkeypatch.delenv("SO101_ROLE_DECOMPOSE_BASE_URL")

    # Explicit no-key mode drops RouterAI key cleanly.
    anon_cfg = cfg.with_override(
        "decompose",
        base_url="http://127.0.0.1:8080/v1",
        model="local-qwen",
        auth_mode="none",
    )
    anon_route = anon_cfg.for_role("decompose")
    assert anon_route.api_key is None
    assert anon_route.auth_mode == "none"

    # Explicit provider key via JSON api_key_env binds cleanly without leaking RouterAI key.
    monkeypatch.setenv("CUSTOM_QWEN_KEY", other_secret)
    cfg_file = tmp_path / "cross_host.json"
    cfg_file.write_text(
        json.dumps(
            {
                "roles": {
                    "decompose": {
                        "base_url": "https://api.other-llm.example/v1",
                        "model": "qwen-custom",
                        "api_key_env": "CUSTOM_QWEN_KEY",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    custom = RoleRoutingConfig.from_env(profile="routerai", config_path=cfg_file)
    assert custom.for_role("decompose").api_key == other_secret
    assert custom.for_role("tool_plan").api_key == router_secret


def test_vlm_role_client_debits_budget_before_http_and_handles_malformed_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTR_API_KEY", "test-key")
    cfg = RoleRoutingConfig.from_env(profile="routerai")

    http_calls: list[dict[str, Any]] = []
    debited: list[str] = []

    def _broken_then_ok(_url: str, payload: dict[str, Any], _headers: dict[str, str], _timeout: float) -> dict[str, Any]:
        http_calls.append(payload)
        return {"choices": [None]}  # must NOT raise AttributeError

    client = VLMRoleClient(
        cfg,
        transport=_broken_then_ok,
        max_format_repairs=1,
        before_request=lambda role, _model: debited.append(role),
    )

    # With only 1 request left in episode budget, malformed response stops after 1 HTTP call (no hidden repair request).
    with pytest.raises(RoleValidationError) as exc1:
        client.decide(
            "decompose",
            RoleRequest(
                role="decompose",
                payload={"instruction": "Move red cube to left", "scene_state": _sample_scene()},
                remaining_role_calls=1,
            ),
        )
    assert exc1.value.code == "INVALID_ROLE_OUTPUT"
    assert len(http_calls) == 1
    assert len(debited) == 1
    assert len(client.call_history) == 1
    assert client.call_history[0]["status"] == "invalid_output"

    # Zero remaining role calls refuses BEFORE transport call.
    with pytest.raises(RoleValidationError) as exc0:
        client.decide(
            "decompose",
            RoleRequest(
                role="decompose",
                payload={"instruction": "Move red cube to left", "scene_state": _sample_scene()},
                remaining_role_calls=0,
            ),
        )
    assert exc0.value.code == "ROLE_CALL_BUDGET_EXHAUSTED"
    assert len(http_calls) == 1

    # Also check non-dict message and non-string content cleanly trigger repair rather than AttributeError.
    malformed_seq = iter(
        [
            {"choices": [{"message": None}]},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "ok",
                                    "task_plan_version": 1,
                                    "subtasks": [
                                        {
                                            "subtask_id": "s1",
                                            "instruction": "Move red cube to left",
                                            "target_object": "red_cube_01",
                                            "destination": {"kind": "region", "region": "left"},
                                        }
                                    ],
                                    "reason": "single_transfer",
                                }
                            )
                        }
                    }
                ]
            },
        ]
    )
    repair_client = VLMRoleClient(
        cfg,
        transport=lambda *_a: next(malformed_seq),
        max_format_repairs=1,
        before_request=lambda role, _m: debited.append(role),
    )
    res = repair_client.decide(
        "decompose",
        RoleRequest(
            role="decompose",
            payload={"instruction": "Move red cube to left", "scene_state": _sample_scene()},
            remaining_role_calls=2,
        ),
    )
    assert isinstance(res.parsed, TaskPlan)
    assert res.format_repairs == 1
    assert res.attempts_made == 2
    assert len(repair_client.call_history) == 2
    assert [e["status"] for e in repair_client.call_history] == ["invalid_output", "ok"]


def test_profile_routing_blocks_mixed_mtr_and_routerai_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.planners.vlm import VLMConfig

    for var in (
        "MTR_BASE_URL",
        "MTR_MODEL",
        "MTR_API_KEY",
        "ROUTERAI_BASE_URL",
        "ROUTERAI_MODEL",
        "ROUTERAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    for r in ALL_ROLES:
        for suffix in ("BASE_URL", "MODEL", "API_KEY", "AUTH_MODE", "FRAME_MODE", "TIMEOUT_S"):
            monkeypatch.delenv(f"SO101_ROLE_{r.upper()}_{suffix}", raising=False)

    # Mixed env: MTR_BASE_URL + ROUTERAI_API_KEY without MTR_API_KEY must NOT send RouterAI key to MTR URL!
    monkeypatch.setenv("MTR_BASE_URL", "https://mtr.internal.example/v1")
    monkeypatch.setenv("ROUTERAI_API_KEY", "routerai-only-secret")
    with pytest.raises(ValueError, match="Mixed MTR_BASE_URL and ROUTERAI_API_KEY"):
        RoleRoutingConfig.from_env(profile="routerai")
    with pytest.raises(ValueError, match="Mixed MTR_BASE_URL and ROUTERAI_API_KEY"):
        VLMConfig.from_env(profile="routerai")

    # Reverse mix: ROUTERAI_BASE_URL + MTR_API_KEY without ROUTERAI_API_KEY is also blocked.
    monkeypatch.delenv("MTR_BASE_URL")
    monkeypatch.delenv("ROUTERAI_API_KEY")
    monkeypatch.setenv("ROUTERAI_BASE_URL", "https://routerai-custom.example/v1")
    monkeypatch.setenv("MTR_API_KEY", "mtr-only-secret")
    with pytest.raises(ValueError, match="Mixed ROUTERAI_BASE_URL and MTR_API_KEY"):
        RoleRoutingConfig.from_env(profile="routerai")

    # Isolated dual-provider env: each profile keeps its own URL and key cleanly.
    monkeypatch.setenv("MTR_BASE_URL", "https://mtr.internal.example/v1")
    monkeypatch.setenv("MTR_API_KEY", "mtr-only-secret")
    monkeypatch.setenv("ROUTERAI_BASE_URL", "https://routerai.ru/api/v1")
    monkeypatch.setenv("ROUTERAI_API_KEY", "routerai-only-secret")

    router_cfg = RoleRoutingConfig.from_env(profile="routerai")
    assert router_cfg.for_role("decompose").base_url == "https://routerai.ru/api/v1"
    assert router_cfg.for_role("decompose").api_key == "routerai-only-secret"

    mtr_cfg = RoleRoutingConfig.from_env(profile="mtr")
    assert mtr_cfg.for_role("decompose").base_url == "https://mtr.internal.example/v1"
    assert mtr_cfg.for_role("decompose").api_key == "mtr-only-secret"


def test_role_validation_diagnostics_record_attempt_field_code_and_finish_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROUTERAI_API_KEY", "test-key")
    cfg = RoleRoutingConfig.from_env(profile="routerai").with_override("step_verify", frame_mode="none")
    responses = iter(
        [
            # Attempt 1: schema violation (evidence item exceeds 240 chars) with finish_reason='stop'
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "passed",
                                    "reason_code": "pick_confirmed",
                                    "evidence": ["x" * 250],
                                    "state_matches_expected": True,
                                }
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            # Attempt 2: valid repair with finish_reason='stop'
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "status": "passed",
                                    "reason_code": "pick_confirmed",
                                    "evidence": ["cube_held_in_gripper"],
                                    "state_matches_expected": True,
                                }
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135},
            },
        ]
    )
    client = VLMRoleClient(cfg, transport=lambda *_args: next(responses), max_format_repairs=1)
    res = client.decide(
        "step_verify",
        RoleRequest(
            role="step_verify",
            payload={"state_before": _sample_scene(), "state_after": _sample_scene(held_object_id="red_cube_01", gripper="holding")},
        ),
    )
    assert res.format_repairs == 1
    assert res.attempts_made == 2
    assert len(res.attempt_diagnostics) == 2
    assert res.attempt_diagnostics[0] == {
        "attempt": 1,
        "status": "invalid_output",
        "finish_reason": "stop",
        "error_code": "max_length_exceeded",
        "schema_field": "StepAssessment.evidence[]",
    }
    assert res.attempt_diagnostics[1] == {
        "attempt": 2,
        "status": "ok",
        "finish_reason": "stop",
        "error_code": None,
        "schema_field": None,
    }
    assert client.call_history[0]["error_code"] == "max_length_exceeded"
    assert client.call_history[0]["schema_field"] == "StepAssessment.evidence[]"
    assert client.call_history[0]["finish_reason"] == "stop"

    # Exhausted attempts with truncated response (finish_reason='length'): preserves safe diagnostics & hides raw text.
    raw_secret_snippet = "UNTRUSTED_RAW_PROMPT_TOKEN_12345"
    trunc_client = VLMRoleClient(
        cfg,
        transport=lambda *_args: {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{"status":"passed","evidence":["' + raw_secret_snippet},
                }
            ]
        },
        max_format_repairs=1,
    )
    with pytest.raises(RoleValidationError) as exc_info:
        trunc_client.decide(
            "step_verify",
            RoleRequest(role="step_verify", payload={"state_before": _sample_scene(), "state_after": _sample_scene()}),
        )
    err = exc_info.value
    assert err.error_code == "json_decode_error"
    assert err.schema_field is None
    assert len(err.attempt_diagnostics) == 2
    assert all(d["finish_reason"] == "length" and d["error_code"] == "json_decode_error" for d in err.attempt_diagnostics)
    assert [d["attempt"] for d in err.attempt_diagnostics] == [1, 2]
    assert raw_secret_snippet not in json.dumps(err.attempt_diagnostics)


def test_role_client_exposes_redacted_http_status_on_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from email.message import Message

    monkeypatch.setenv("ROUTERAI_API_KEY", "sk-secret-key-99887766")
    cfg = RoleRoutingConfig.from_env(profile="routerai").with_override("decompose", frame_mode="none")

    def _http_401(*_args: Any) -> dict[str, Any]:
        body = io.BytesIO(b'{"error":{"message":"Invalid key sk-secret-key-99887766 provided"}}')
        raise urllib.error.HTTPError(
            "https://routerai.ru/api/v1/chat/completions",
            401,
            "Unauthorized",
            Message(),
            body,
        )

    client = VLMRoleClient(cfg, transport=_http_401)
    with pytest.raises(PlannerTransportError) as exc_info:
        client.decide(
            "decompose",
            RoleRequest(role="decompose", payload={"instruction": "Move red cube to left", "scene_state": _sample_scene()}),
        )
    assert exc_info.value.code == "vlm_transport_error"
    assert "HTTP 401" in str(exc_info.value)
    assert "sk-secret-key-99887766" not in str(exc_info.value)
    assert "HTTP 401" in client.call_history[0]["error_detail"]
    assert "sk-secret-key-99887766" not in client.call_history[0]["error_detail"]


