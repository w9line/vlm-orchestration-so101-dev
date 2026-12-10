"""Offline adversarial acceptance tests for the SO-101 v0.3 contract."""
from __future__ import annotations

import base64
import json
import urllib.request
from dataclasses import replace
from types import SimpleNamespace

import pytest

from orchestrator import cli, loop
from orchestrator.contracts import Decision, ErrorInfo, RunLimits, ToolResult, ToolSpec
from orchestrator.goal_resolver import build_transfer_goal, resolve_goal_from_observation
from orchestrator.planners.deterministic import DeterministicPlanner
from orchestrator.planners.vlm import VLMConfig, VLMPlanner, encode_rgb8_base64_to_png_data_url
from plugins import mock


RED = "red_cube_01"
GREEN = "green_cube_01"
LEFT = {"kind": "region", "region": "left"}
GOAL = build_transfer_goal("Move red_cube_01 to left", RED, "left")
PICK = Decision.tool_call("pick", {"target": RED})
PLACE = Decision.tool_call("place", {"destination": LEFT})
RELEASE = Decision.tool_call("release")
STOP = Decision.stop("operator_stop")
SECRET = "sk-adversarial-fixture-only-7d83fe"
IMAGE = "data:image/png;base64,iVBORw0KGgo="
PRIVATE = f"{SECRET} {IMAGE}"


class Probe(mock.MockOraclePlugin):
    """Run the contract mock with indexed faults at the public plugin boundary."""

    def __init__(self, *, hooks=None, held=None, **options):
        options.setdefault("enable_release", True)
        super().__init__(**options)
        self.hooks = hooks or {}
        self.invocations = []
        self.close_count = 0
        if held is not None:
            self.set_held(held)

    def set_held(self, object_id, *, gripper=None):
        self._held_object_id = object_id
        self._gripper = gripper or ("open" if object_id is None else "holding")
        for obj in self._objects.values():
            obj["held"] = obj["id"] == object_id
            obj["stable"] = not obj["held"]

    def invoke_tool(self, name, arguments):
        index = 1 + self.invocations.count(name)
        self.invocations.append(name)
        hook = self.hooks.get((name, index))
        if hook is not None:
            if name in {"pick", "place", "release"}:
                self.motion_calls.append((name, arguments))
                self._sim_time_s += 1
            return hook(self, name)
        return super().invoke_tool(name, arguments)

    def close(self):
        self.close_count += 1
        super().close()


class Script:
    """Supply decisions or callbacks and record the planner's inputs."""

    def __init__(self, *choices, mode="deterministic"):
        self.choices = iter(choices)
        self.mode = mode
        self.contexts = []

    def choose(self, context):
        self.contexts.append(context)
        choice = next(self.choices)
        return choice(context) if callable(choice) else choice


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def prohibit_http(*args, **kwargs):
        pytest.fail("unexpected network request from offline QA")

    monkeypatch.setattr(urllib.request, "urlopen", prohibit_http)


def completed(name, output=None):
    return ToolResult(f"fixture-{name}", name, True, "completed", 0, output=output)


def failed(name, code, *, retryable=False, message="injected test failure", details=None):
    return ToolResult(
        f"fixture-{name}", name, False, "failed", 0,
        error=ErrorInfo(code, message, retryable, details or {}),
    )


def raises_backend(*_):
    raise RuntimeError(PRIVATE)


def events(result, kind):
    return [event for event in result.events if event["event_type"] == kind]


def read_trace(path):
    def reject_constant(value):
        pytest.fail(f"invalid JSON numeric literal in trace: {value}")

    return [
        json.loads(line, parse_constant=reject_constant)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def assert_calls(plugin, motions, *, calls=None):
    assert [name for name, _ in plugin.motion_calls] == list(motions)
    if calls is None:
        calls = ["observe", "verify"]
        for name in motions:
            calls.extend([name, "observe", "verify"])
    assert plugin.invocations == calls


def episode(tmp_path, plugin, planner=None, *, motions=(), calls=None, limits=None):
    path = tmp_path / "trace.jsonl"
    result = loop.run(GOAL, planner or DeterministicPlanner(), plugin, limits=limits, trace_path=path)
    assert_calls(plugin, motions, calls=calls)
    assert result.steps_executed == len(motions)
    assert result.pick_attempts == motions.count("pick")
    trace = read_trace(path)
    assert trace == json.loads(json.dumps(result.events))
    assert [event["event_type"] for event in trace].count("final") == 1
    final = trace[-1]
    assert final["event_type"] == "final"
    assert final["steps_executed"] == len(motions)
    assert final["success"] is result.success
    assert final["reason"] == result.reason == result.final_report.final_reason
    assert final["final_report"] == json.loads(json.dumps(result.final_report.to_dict()))
    assert result.final_report.status == ("goal_satisfied" if result.success else "failed")
    assert result.final_report.headline and result.final_report.explanation
    if result.plan is not None:
        assert final["plan"] == json.loads(json.dumps(result.plan.to_dict()))
        assert result.plan.status == ("completed" if result.success else "aborted")
    return result


def outcome(result, success, reason):
    assert (result.success, result.reason) == (success, reason)


def rejected(result, code, reason):
    outcome(result, False, reason)
    step, = events(result, "step")
    assert step["status"] == "rejected"
    assert step["error"]["code"] == code
    assert step["execution_ms"] == 0
    assert "output_obs_seq" not in step


def scene(**changes):
    observation = Probe()._snapshot()
    observation.update(changes)
    return observation


def assert_resolution(instructions, reason, observation=None, *, candidates=None):
    mismatches = {}
    for instruction in instructions:
        result = resolve_goal_from_observation(instruction, scene() if observation is None else observation)
        if result.goal is not None or result.reason != reason:
            mismatches[instruction] = (result.reason, result.goal)
        if candidates is not None:
            assert set(result.candidates) == set(candidates)
    assert not mismatches, f"expected {reason}: {mismatches}"


# 1. Live goal grounding (10).


def test_goal_english_and_russian_inflections_ground_same_blue_cube():
    for phrase in ("Move the BLUE cube to the centre", "Синим кубиком займись, перемести его в середину", "Перенеси синюю фигуру в центр"):
        result = resolve_goal_from_observation(phrase, scene())
        assert result.reason is None
        assert result.candidates == ("blue_cube_01",)
        assert result.goal.predicate == build_transfer_goal(phrase, "blue_cube_01", "center").predicate


def test_goal_negation_covers_unicode_apostrophe_and_russian():
    assert_resolution(
        ["Don't move red left", "Don’t move red left", "Avoid moving red left",
         "Не надо двигать красный влево", "Нельзя переносить красный влево"],
        "unsupported_goal",
    )


def test_goal_explicit_id_does_not_override_conflicting_color():
    assert_resolution(["Move red_cube_01, the green cube, to left"], "ambiguous_goal", candidates=(RED,))


def test_goal_duplicate_live_color_needs_exact_id():
    obs = scene()
    obs["objects"].append({**obs["objects"][0], "id": "red_cube_02"})
    assert_resolution(["Move red left"], "ambiguous_goal", obs, candidates=(RED, "red_cube_02"))
    explicit = resolve_goal_from_observation("Move RED_CUBE_02 left", obs)
    assert explicit.goal.target_object == "red_cube_02"


def test_goal_missing_id_and_color_never_fall_back_to_another_cube():
    assert_resolution(
        ["Move red_cube_99 (red) left", "Move yellow cube left", "Move orange cube left"],
        "target_not_found", scene(objects=[{"id": RED, "kind": "cube", "color": "red"}]),
    )


def test_goal_scene_id_with_container_kind_cannot_be_moved():
    obs = scene(objects=[{"id": "bin_01", "kind": "container", "color": "green"}])
    assert_resolution(["Move bin_01 left"], "unsupported_goal", obs)


def test_goal_non_transfer_operations_never_become_transfer():
    assert_resolution(
        ["Stack red left", "Push red left", "Put red inside the left bin",
         "Поставь красный кубик в левую стопку", "Толкни красный влево"],
        "unsupported_goal",
    )


def test_goal_russian_color_and_region_substrings_are_not_tokens():
    assert_resolution(["Перемести прекрасный кубик влево", "Перемести красный в справочную"], "ambiguous_goal")
    assert_resolution(["Перемести белку влево"], "target_not_found")


def test_goal_empty_whitespace_and_garbage_are_ungrounded():
    assert_resolution(["", " \n\t ", "{!?} 💬", "правый !!!"], "ambiguous_goal")


def test_goal_multiple_regions_are_not_resolved_by_text_order():
    assert_resolution(["Move red left or right", "Красный в центр или налево"], "ambiguous_goal")


# 2. Tool discovery and schema dispatch (10).


def test_catalog_unknown_name_never_reaches_plugin(tmp_path):
    result = episode(tmp_path, Probe(), Script(Decision.tool_call("teleport")))
    rejected(result, "UNKNOWN_OR_DISALLOWED_TOOL", "unknown_tool")


def test_catalog_advertised_reset_remains_admin_even_with_limit_override(tmp_path, monkeypatch):
    plugin = Probe()
    specs = plugin.list_tools() + [ToolSpec(name="reset", description="Admin reset", input_schema={"type": "object"})]
    monkeypatch.setattr(plugin, "list_tools", lambda: specs)
    result = episode(tmp_path, plugin, Script(Decision.tool_call("reset")), limits=RunLimits(allowed_motion_tools=("pick", "reset")))
    rejected(result, "UNKNOWN_OR_DISALLOWED_TOOL", "unknown_tool")
    assert "reset" not in events(result, "tool_catalog")[0]["catalog"]["motion"]


def test_catalog_planner_cannot_request_observe_or_verify(tmp_path):
    for tool, arguments in [("observe", {}), ("verify", {"predicate": GOAL.predicate})]:
        result = episode(tmp_path, Probe(), Script(Decision.tool_call(tool, arguments)))
        rejected(result, "UNKNOWN_OR_DISALLOWED_TOOL", "unknown_tool")


def test_catalog_nested_additional_properties_rejected(tmp_path):
    decision = Decision.tool_call("place", {"destination": {**LEFT, "override": True}})
    result = episode(tmp_path, Probe(held=RED), Script(decision))
    rejected(result, "INVALID_ARGUMENTS", "invalid_arguments")


def numeric_pick(monkeypatch, kind):
    plugin = Probe()
    specs = [
        replace(spec, input_schema={
            **spec.input_schema,
            "properties": {"target": {"type": "string"}, "speed": {"type": kind}},
        }) if spec.name == "pick" else spec
        for spec in plugin.list_tools()
    ]
    monkeypatch.setattr(plugin, "list_tools", lambda: specs)
    return plugin


def test_catalog_bool_is_not_valid_integer(tmp_path, monkeypatch):
    result = episode(tmp_path, numeric_pick(monkeypatch, "integer"), Script(
        Decision.tool_call("pick", {"target": RED, "speed": True}),
    ))
    rejected(result, "INVALID_ARGUMENTS", "invalid_arguments")


def test_catalog_nonfinite_numbers_rejected_before_serialization(tmp_path, monkeypatch):
    for speed in [float("nan"), float("inf"), -float("inf")]:
        result = episode(tmp_path, numeric_pick(monkeypatch, "number"), Script(
            Decision.tool_call("pick", {"target": RED, "speed": speed}),
        ))
        rejected(result, "INVALID_ARGUMENTS", "invalid_arguments")


def test_catalog_wrong_primitive_argument_types_are_not_coerced(tmp_path):
    for target in [24, [RED], None]:
        result = episode(tmp_path, Probe(), Script(Decision.tool_call("pick", {"target": target})))
        rejected(result, "INVALID_ARGUMENTS", "invalid_arguments")


def test_catalog_empty_and_invalid_registries_fail_closed(tmp_path, monkeypatch):
    for specs, code in [([], "MISSING_REQUIRED_TOOLS"), ([{}], "BACKEND_UNAVAILABLE")]:
        plugin = Probe()
        planner = Script(PICK)
        monkeypatch.setattr(plugin, "list_tools", lambda: specs)
        result = episode(tmp_path, plugin, planner, calls=[])
        outcome(result, False, "backend_unavailable")
        assert events(result, "error")[0]["error"]["code"] == code
        assert planner.contexts == []


def test_catalog_missing_each_required_loop_tool_stops_before_observe(tmp_path, monkeypatch):
    for missing in ("observe", "verify"):
        plugin = Probe()
        specs = [spec for spec in plugin.list_tools() if spec.name != missing]
        monkeypatch.setattr(plugin, "list_tools", lambda: specs)
        result = episode(tmp_path, plugin, calls=[])
        outcome(result, False, "backend_unavailable")
        assert events(result, "error")[0]["error"]["code"] == "MISSING_REQUIRED_TOOLS"


def test_catalog_release_rediscovered_on_each_run(tmp_path, monkeypatch):
    plugin = Probe(held=GREEN)
    all_specs = plugin.list_tools()
    without_release = [spec for spec in all_specs if spec.name != "release"]
    catalogs = iter([without_release, all_specs, without_release])
    monkeypatch.setattr(plugin, "list_tools", lambda: next(catalogs))
    for advertised in (False, True, False):
        plugin.invocations.clear()
        plugin.motion_calls.clear()
        plugin._objects[RED]["region"] = "center"
        plugin.set_held(GREEN)
        planner = Script(RELEASE, STOP)
        result = episode(tmp_path, plugin, planner, motions=("release",) if advertised else ())
        assert ("release" in {spec.name for spec in planner.contexts[0].allowed_tools}) is advertised
        if advertised:
            outcome(result, False, "operator_stop")
        else:
            rejected(result, "UNKNOWN_OR_DISALLOWED_TOOL", "unknown_tool")


# 3. Scene preconditions (10).


def state_rejection(tmp_path, plugin, decision, code):
    result = episode(tmp_path, plugin, Script(decision))
    rejected(result, code, "invalid_state_precondition")


def test_state_pick_blocked_while_holding_other_cube(tmp_path):
    state_rejection(tmp_path, Probe(held=GREEN), PICK, "GRIPPER_OCCUPIED")


def test_state_pick_of_present_nontarget_is_rejected(tmp_path):
    state_rejection(tmp_path, Probe(), Decision.tool_call("pick", {"target": GREEN}), "TARGET_MISMATCH")


def test_state_pick_of_absent_id_is_rejected(tmp_path):
    state_rejection(tmp_path, Probe(), Decision.tool_call("pick", {"target": "red_cube_99"}), "TARGET_NOT_IN_SCENE")


def test_state_place_with_empty_gripper_is_rejected(tmp_path):
    state_rejection(tmp_path, Probe(), PLACE, "GRIPPER_EMPTY")


def test_state_place_held_foreign_cube_is_rejected(tmp_path):
    state_rejection(tmp_path, Probe(held=GREEN), PLACE, "HELD_OBJECT_MISMATCH")


def test_state_place_into_wrong_region_is_rejected(tmp_path):
    wrong = Decision.tool_call("place", {"destination": {"kind": "region", "region": "right"}})
    state_rejection(tmp_path, Probe(held=RED), wrong, "DESTINATION_MISMATCH")


def test_state_release_with_empty_gripper_is_rejected(tmp_path):
    state_rejection(tmp_path, Probe(), RELEASE, "GRIPPER_EMPTY")


def test_state_release_cannot_drop_held_target(tmp_path):
    state_rejection(tmp_path, Probe(held=RED), RELEASE, "RELEASE_TARGET_FORBIDDEN")


def test_state_mandatory_fields_cannot_be_inferred_from_omission(tmp_path):
    for missing in ("gripper", "held_object_id", "objects"):
        partial = scene()
        del partial[missing]
        plugin = Probe(hooks={("observe", 1): lambda _, name: completed(name, partial)})
        if missing == "objects":
            result = episode(tmp_path, plugin, Script(PICK), calls=["observe"])
            outcome(result, False, "backend_unavailable")
        else:
            state_rejection(tmp_path, plugin, PICK, "MISSING_OBSERVATION_FIELDS")


def test_state_unknown_gripper_allows_first_pick_but_never_confirms_release(tmp_path):
    def uncertain_release(plugin, name):
        plugin.set_held(None, gripper="unknown")
        plugin._objects[RED]["region"] = "left"
        return completed(name, {})

    plugin = Probe(hooks={("place", 1): uncertain_release})
    plugin.set_held(None, gripper="unknown")
    result = episode(tmp_path, plugin, Script(PICK, PLACE, STOP), motions=("pick", "place"))
    outcome(result, False, "operator_stop")
    assert result.final_verify["predicate_success"] is True
    assert result.final_verify["gripper_released"] is False
    assert result.final_verify["goal_satisfied"] is False


# 4. Plan evolution and drift (10).


def plan_steps(plan):
    return [step["action"] for step in plan["steps"]]


def test_plan_nominal_progress_keeps_version_one_without_replan(tmp_path):
    result = episode(tmp_path, Probe(), motions=("pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert events(result, "plan_updated") == []
    assert plan_steps(events(result, "plan_created")[0]["plan"]) == ["pick", "place"]
    assert result.plan.version == 1
    assert result.plan.steps == ()


def test_plan_already_placed_has_no_plan_no_steps_and_no_choose(tmp_path):
    planner = Script(PICK)
    result = episode(tmp_path, Probe(initial_region="left"), planner, limits=RunLimits(max_actions=0))
    outcome(result, True, "goal_satisfied")
    assert planner.contexts == []
    assert result.plan is None
    assert result.final_report.steps_taken == ()
    assert result.events[-1]["obs_seq"] == 1


def test_plan_grasp_failure_increments_version_once_using_new_observation(tmp_path):
    result = episode(tmp_path, Probe(fail_pick_attempts={1}), motions=("pick", "pick", "place"))
    update, = events(result, "plan_updated")
    assert (update["obs_seq"], update["plan"]["version"]) == (2, 2)
    assert [step["plan_version"] for step in events(result, "step")] == [1, 2, 2]
    assert result.plan.version == 2


def drop_in_observe(plugin, name):
    plugin.set_held(None)
    return completed(name, plugin._snapshot())


def test_plan_target_dropped_after_completed_pick_replans_from_drift(tmp_path):
    plugin = Probe(hooks={("observe", 2): drop_in_observe})
    result = episode(tmp_path, plugin, motions=("pick", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    update, = events(result, "plan_updated")
    assert update["plan"]["note"] == "state_drift_replan"
    assert plan_steps(update["plan"]) == ["pick", "place"]
    assert result.final_report.recovery_events == ()


def test_plan_external_completion_after_pick_suppresses_place(tmp_path):
    def external_completion(plugin, name):
        plugin._objects[RED]["region"] = "left"
        return drop_in_observe(plugin, name)

    result = episode(tmp_path, Probe(hooks={("observe", 2): external_completion}), motions=("pick",))
    outcome(result, True, "goal_satisfied")
    assert events(result, "plan_updated") == []
    assert result.final_report.steps_taken == ("1:pick(completed)",)


def test_plan_external_held_object_swap_inserts_release_before_second_pick(tmp_path):
    def swap(plugin, name):
        plugin.set_held(GREEN)
        return completed(name, plugin._snapshot())

    result = episode(tmp_path, Probe(hooks={("observe", 2): swap}), motions=("pick", "release", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    update, = events(result, "plan_updated")
    assert plan_steps(update["plan"]) == ["release", "pick", "place"]
    assert update["plan"]["steps"][0]["target_object"] == GREEN


def test_plan_start_holding_target_places_without_using_any_pick_budget(tmp_path):
    result = episode(tmp_path, Probe(held=RED), motions=("place",), limits=RunLimits(max_pick_attempts=0))
    outcome(result, True, "goal_satisfied")
    assert plan_steps(events(result, "plan_created")[0]["plan"]) == ["place"]
    assert result.plan.version == 1


def test_plan_start_holding_foreign_cube_plans_release_before_pick(tmp_path):
    plugin = Probe(held=GREEN)
    result = episode(tmp_path, plugin, motions=("release", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert plan_steps(events(result, "plan_created")[0]["plan"]) == ["release", "pick", "place"]
    assert plugin.motion_calls == [("release", {}), ("pick", {"target": RED}), ("place", {"destination": LEFT})]


def test_plan_start_holding_foreign_cube_without_release_aborts(tmp_path):
    result = episode(tmp_path, Probe(held=GREEN, enable_release=False))
    outcome(result, False, "gripper_occupied_other_object")
    assert result.plan.version == 1
    assert result.plan.steps == ()
    assert events(result, "plan_updated") == []


def test_plan_obs_seq_links_fresh_observations_and_planner_contexts(tmp_path):
    planner = Script(PICK, PLACE)
    result = episode(tmp_path, Probe(), planner, motions=("pick", "place"))
    steps = events(result, "step")
    assert [(step["input_obs_seq"], step["output_obs_seq"]) for step in steps] == [(1, 2), (2, 3)]
    assert [step["input_sim_time_s"] for step in steps] == [0, 1]
    assert [ctx.obs_seq for ctx in planner.contexts] == [1, 2]
    assert planner.contexts[1].observation["held_object_id"] == RED
    assert result.events[-1]["obs_seq"] == 3


# 5. Failure diagnosis and cascades (10).


def inject_error(name, code, retryable, *, occurrence=1):
    return {(name, occurrence): lambda _, tool: failed(tool, code, retryable=retryable)}


def assert_analysis(result, step, category, action):
    diagnosis = events(result, "step")[step - 1]["failure_analysis"]
    assert diagnosis["category"] == category
    assert diagnosis["recommended_action"] == action
    assert diagnosis["retryable"] is (category != "fatal")


def test_failure_grasp_flag_changes_fatality_and_retry(tmp_path):
    for retryable in (True, False):
        plugin = Probe(hooks=inject_error("pick", "GRASP_FAILED", retryable))
        result = episode(tmp_path, plugin, motions=("pick", "pick", "place") if retryable else ("pick",))
        if retryable:
            outcome(result, True, "goal_satisfied")
            assert_analysis(result, 1, "recoverable", "re_observe_and_retry_pick")
        else:
            outcome(result, False, "non_retryable_action_error")
            assert_analysis(result, 1, "fatal", "stop_and_explain")


def test_failure_object_lost_nonretryable_flag_still_allows_fresh_grasp(tmp_path):
    result = episode(tmp_path, Probe(fail_place_object_lost_attempts={1}), motions=("pick", "place", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert events(result, "step")[1]["error"]["retryable"] is False
    assert_analysis(result, 2, "recoverable", "replan_pick_then_place")


def test_failure_retryable_placement_retries_place_when_target_still_held(tmp_path):
    plugin = Probe(held=RED, hooks=inject_error("place", "PLACEMENT_FAILED", True))
    result = episode(tmp_path, plugin, motions=("place", "place"))
    outcome(result, True, "goal_satisfied")
    assert_analysis(result, 1, "recoverable", "replan_from_fresh_observation")
    assert plan_steps(events(result, "plan_updated")[0]["plan"]) == ["place"]


def test_failure_nonretryable_placement_preserves_held_target(tmp_path):
    plugin = Probe(held=RED, hooks=inject_error("place", "PLACEMENT_FAILED", False))
    result = episode(tmp_path, plugin, motions=("place",))
    outcome(result, False, "non_retryable_action_error")
    assert_analysis(result, 1, "fatal", "stop_and_explain")
    assert result.final_observation["held_object_id"] == RED
    assert events(result, "plan_updated") == []


def test_failure_unstable_placement_requires_new_grasp_after_release(tmp_path):
    def unstable(plugin, name):
        plugin.set_held(None)
        plugin._objects[RED].update(region="left", stable=False)
        return failed(name, "UNSTABLE_PLACEMENT", retryable=True)

    result = episode(tmp_path, Probe(held=RED, hooks={("place", 1): unstable}), motions=("place", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert events(result, "step")[0]["verify"]["goal_satisfied"] is False
    assert_analysis(result, 1, "recoverable", "replan_from_fresh_observation")


def test_failure_release_failed_keeps_foreign_cube_and_retries_release(tmp_path):
    plugin = Probe(held=GREEN, hooks=inject_error("release", "RELEASE_FAILED", True))
    result = episode(tmp_path, plugin, motions=("release", "release", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert_analysis(result, 1, "recoverable", "replan_from_fresh_observation")
    assert events(result, "step")[0]["observation"]["held_object_id"] == GREEN


def test_failure_target_unreachable_replans_after_failed_pick(tmp_path):
    plugin = Probe(hooks=inject_error("pick", "TARGET_UNREACHABLE", True))
    result = episode(tmp_path, plugin, motions=("pick", "pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert_analysis(result, 1, "recoverable", "replan_from_fresh_observation")


def test_failure_gripper_occupied_uses_release_only_when_available(tmp_path):
    def occupied(plugin, name):
        plugin.set_held(GREEN)
        return failed(name, "GRIPPER_OCCUPIED")

    for release_enabled in (True, False):
        plugin = Probe(enable_release=release_enabled, hooks={("pick", 1): occupied})
        motions = ("pick", "release", "pick", "place") if release_enabled else ("pick",)
        result = episode(tmp_path, plugin, motions=motions)
        if release_enabled:
            outcome(result, True, "goal_satisfied")
            assert_analysis(result, 1, "needs_clear_gripper", "release_then_replan")
        else:
            outcome(result, False, "non_retryable_action_error")
            assert_analysis(result, 1, "fatal", "stop_gripper_occupied")


def test_failure_release_grasp_loss_cascade_succeeds_at_both_budget_limits(tmp_path):
    plugin = Probe(held=GREEN, fail_pick_attempts={1}, fail_place_object_lost_attempts={1})
    result = episode(tmp_path, plugin, motions=("release", "pick", "pick", "place", "pick", "place"),
                     limits=RunLimits(max_actions=6, max_pick_attempts=3))
    outcome(result, True, "goal_satisfied")
    assert [event["plan"]["version"] for event in events(result, "plan_updated")] == [2, 3]
    assert result.final_report.recovery_events == (
        "step2:GRASP_FAILED->re_observe_and_retry_pick",
        "step4:OBJECT_LOST->replan_pick_then_place",
    )


def test_failure_object_lost_does_not_dispatch_futile_pick_with_one_action_left(tmp_path):
    result = episode(tmp_path, Probe(fail_place_object_lost_attempts={1}),
                     motions=("pick", "place"), limits=RunLimits(max_actions=3))
    outcome(result, False, "action_budget_exhausted")
    assert_analysis(result, 2, "fatal", "stop_budget_insufficient")
    assert events(result, "plan_updated") == []


# 6. Budgets and deadlines (10).


def test_budget_zero_actions_never_calls_planner(tmp_path):
    planner = Script(PICK)
    result = episode(tmp_path, Probe(), planner, limits=RunLimits(max_actions=0))
    outcome(result, False, "action_budget_exhausted")
    assert planner.contexts == []
    assert events(result, "step") == []


def test_budget_verified_success_wins_on_last_authorized_action(tmp_path):
    result = episode(tmp_path, Probe(), motions=("pick", "place"), limits=RunLimits(max_actions=2, max_pick_attempts=1))
    outcome(result, True, "goal_satisfied")
    assert events(result, "step")[-1]["verify"]["goal_satisfied"] is True


def test_budget_zero_one_two_picks_counts_failed_dispatch_and_allows_recovery(tmp_path):
    cases = [
        (0, (), "pick_budget_exhausted"),
        (1, ("pick",), "pick_budget_exhausted"),
        (2, ("pick", "pick", "place"), "goal_satisfied"),
    ]
    for picks, motions, reason in cases:
        plugin = Probe(fail_pick_attempts={1})
        result = episode(tmp_path, plugin, Script(PICK, PICK, PLACE), motions=motions,
                         limits=RunLimits(max_pick_attempts=picks))
        outcome(result, picks == 2, reason)
        if picks == 0:
            assert events(result, "step")[0]["status"] == "blocked_budget"


def test_budget_action_exhaustion_and_explicit_stop_remain_distinct(tmp_path):
    stopped = episode(tmp_path, Probe(), Script(STOP), limits=RunLimits(max_pick_attempts=0))
    outcome(stopped, False, "operator_stop")
    assert events(stopped, "step")[0]["decision"] == {"type": "stop", "reason": "operator_stop"}
    exhausted = episode(tmp_path, Probe(), Script(PICK, STOP), motions=("pick",), limits=RunLimits(max_actions=1))
    outcome(exhausted, False, "action_budget_exhausted")
    assert exhausted.final_report.steps_taken == ("1:pick(completed)",)


def test_budget_grasp_failure_with_one_remaining_action_does_not_retry(tmp_path):
    result = episode(tmp_path, Probe(fail_pick_attempts={1}), motions=("pick",), limits=RunLimits(max_actions=2))
    outcome(result, False, "action_budget_exhausted")
    assert_analysis(result, 1, "fatal", "stop_action_budget_exhausted")


def test_budget_invalid_episode_timeouts_fail_during_limit_construction():
    for timeout in (float("nan"), 0.0, -0.01, float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="timeout_s"):
            RunLimits(timeout_s=timeout)


def fake_clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(loop, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def test_budget_deadline_expires_during_initial_verify_before_choose(tmp_path, monkeypatch):
    clock = fake_clock(monkeypatch)

    def verify_at_deadline(_, name):
        clock.now = 1.0
        return completed(name, {"success": False, "status": "unsatisfied"})

    planner = Script(PICK)
    plugin = Probe(hooks={("verify", 1): verify_at_deadline})
    result = episode(tmp_path, plugin, planner, limits=RunLimits(timeout_s=1))
    outcome(result, False, "timeout_exceeded")
    assert planner.contexts == []


def test_budget_deadline_expires_inside_choose_before_dispatch(tmp_path, monkeypatch):
    clock = fake_clock(monkeypatch)

    def late_pick(_):
        clock.now = 1.001
        return PICK

    result = episode(tmp_path, Probe(), Script(late_pick), limits=RunLimits(timeout_s=1))
    outcome(result, False, "timeout_exceeded")
    assert events(result, "step")[0]["status"] == "timeout_before_dispatch"


def test_budget_deadline_expires_inside_format_repair_even_if_repair_raises(tmp_path, monkeypatch):
    clock = fake_clock(monkeypatch)

    def late_malformed_reply(_):
        clock.now = 1.1
        raise ValueError("malformed reply")

    planner = Script(Decision.tool_call("typo"), late_malformed_reply, mode="vlm")
    result = episode(tmp_path, Probe(), planner, limits=RunLimits(timeout_s=1))
    assert [ctx.format_repair_error for ctx in planner.contexts] == [None, "UNKNOWN_OR_DISALLOWED_TOOL"]
    outcome(result, False, "timeout_exceeded")


def test_budget_vlm_timeout_clamps_above_and_below_config(tmp_path):
    seen_timeouts = []

    def transport(_url, _payload, _headers, timeout):
        seen_timeouts.append(timeout)
        return completion(json.dumps(STOP.to_dict()))

    vlm = VLMPlanner(VLMConfig("https://vlm.invalid", timeout_s=2), transport=transport)
    for remaining in (10, 0.4, 0.00001):
        planner = Script(lambda ctx: vlm.choose(replace(ctx, remaining_timeout_s=remaining)))
        result = episode(tmp_path, Probe(), planner)
        outcome(result, False, "operator_stop")
    assert seen_timeouts == [2, 0.4, 0.001]


# 7. Backend failures and ambiguous side effects (10).


def test_backend_observe_raises_at_start_without_verify_or_choose(tmp_path):
    plugin = Probe(hooks={("observe", 1): raises_backend})
    planner = Script(PICK)
    result = episode(tmp_path, plugin, planner, calls=["observe"])
    outcome(result, False, "backend_unavailable")
    assert planner.contexts == []
    assert result.events[-1]["obs_seq"] == 0


def test_backend_post_action_observe_exception_records_dispatched_pick(tmp_path):
    plugin = Probe(hooks={("observe", 2): raises_backend})
    result = episode(tmp_path, plugin, motions=("pick",), calls=["observe", "verify", "pick", "observe"])
    outcome(result, False, "backend_unavailable")
    step, = events(result, "step")
    assert step["post_observe_error"] == "BACKEND_UNAVAILABLE"
    assert result.events[-1]["obs_seq"] == 1
    assert result.final_report.steps_taken == ("1:pick(completed)",)


def test_backend_malformed_observation_payload_is_controlled_failure(tmp_path):
    defects = {}
    for value in (None, {}, {"objects": None, "gripper": "open", "held_object_id": None}):
        plugin = Probe(hooks={("observe", 1): lambda _, name: completed(name, value)})
        planner = Script(PICK)
        try:
            result = loop.run(GOAL, planner, plugin, trace_path=tmp_path / "trace.jsonl")
        except Exception as exc:
            assert not plugin.motion_calls
            defects[repr(value)] = f"{type(exc).__name__}: {exc}"
        else:
            assert_calls(plugin, (), calls=["observe"])
            assert planner.contexts == []
            outcome(result, False, "backend_unavailable")
            assert read_trace(tmp_path / "trace.jsonl")[-1]["final_report"]["final_reason"] == result.reason
    assert not defects, f"malformed observations escaped the backend boundary: {defects}"


def test_backend_verify_exception_fails_closed_at_start_and_after_pick(tmp_path):
    for ordinal in (1, 2):
        plugin = Probe(hooks={("verify", ordinal): raises_backend})
        motions = () if ordinal == 1 else ("pick",)
        result = episode(tmp_path, plugin, motions=motions)
        outcome(result, False, "backend_unavailable")
        error_event = events(result, "initial_verify" if ordinal == 1 else "step")[0]
        if ordinal == 2:
            assert error_event["output_obs_seq"] == 2
            assert error_event["post_verify_error"] == "BACKEND_UNAVAILABLE"
        else:
            assert error_event["error"]["code"] == "BACKEND_UNAVAILABLE"


def refused_verify(_, name):
    return replace(failed(name, "VERIFY_UNAVAILABLE"), output={"success": True, "status": "satisfied"})


def test_backend_initial_verify_outer_failure_wins_over_true_inner_predicate(tmp_path):
    result = episode(tmp_path, Probe(initial_region="left", hooks={("verify", 1): refused_verify}))
    outcome(result, False, "verify_failed")
    assert result.final_verify["predicate_success"] is True
    assert result.final_verify["tool_success"] is False
    assert result.plan is None


def test_backend_post_step_verify_outer_failure_stops_even_after_real_placement(tmp_path):
    result = episode(tmp_path, Probe(held=RED, hooks={("verify", 2): refused_verify}), motions=("place",))
    outcome(result, False, "verify_failed")
    assert result.final_verify["gripper_released"] is True
    assert result.final_verify["goal_satisfied"] is False
    assert result.final_report.steps_taken == ("1:place(completed)",)


def test_backend_unknown_verify_status_is_logged_and_never_accepted(tmp_path):
    unknown = lambda _, name: completed(name, {"success": True, "status": "unknown"})
    result = episode(tmp_path, Probe(held=RED, hooks={("verify", 2): unknown}), Script(PLACE, STOP), motions=("place",))
    outcome(result, False, "operator_stop")
    assert result.final_verify["status"] == "unknown"
    assert result.final_verify["gripper_released"] is True
    assert result.final_verify["goal_satisfied"] is False


def test_backend_satisfied_verify_does_not_override_held_object(tmp_path):
    claims_success = lambda _, name: completed(name, {"success": True, "status": "satisfied"})
    plugin = Probe(held=RED, hooks={("verify", 1): claims_success})
    result = episode(tmp_path, plugin, Script(STOP))
    outcome(result, False, "operator_stop")
    assert result.final_verify["predicate_success"] is True
    assert result.final_verify["gripper_released"] is False


def test_backend_place_exception_after_physical_success_is_verified(tmp_path):
    def commit_then_raise(plugin, _):
        plugin.set_held(None)
        plugin._objects[RED]["region"] = "left"
        raises_backend()

    plugin = Probe(held=RED, hooks={("place", 1): commit_then_raise})
    result = episode(tmp_path, plugin, motions=("place",))
    outcome(result, True, "goal_satisfied")
    assert result.final_verify["goal_satisfied"] is True
    assert result.final_report.steps_taken == ("1:place->exception",)


def test_backend_motion_exception_without_verified_success_never_retries(tmp_path):
    for decision, held in [(PICK, None), (PLACE, RED)]:
        plugin = Probe(held=held, hooks={(decision.tool, 1): raises_backend})
        planner = Script(decision, decision)
        result = episode(tmp_path, plugin, planner, motions=(decision.tool,))
        outcome(result, False, "action_execution_error")
        assert len(planner.contexts) == 1
        assert events(result, "plan_updated") == []
        assert result.final_report.steps_taken == (f"1:{decision.tool}->exception",)


# 8. VLM replies, repair and camera encoding (10).


def completion(content):
    return {"choices": [{"message": {"content": content}}]}


def fake_vlm(*responses, frame_mode="none", frame_provider=None):
    replies = iter(responses)
    prompts = []

    def transport(_url, payload, _headers, _timeout):
        prompts.append(json.loads(payload["messages"][-1]["content"]))
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        return response

    planner = VLMPlanner(VLMConfig("https://vlm.invalid", frame_mode=frame_mode),
                         transport=transport, frame_provider=frame_provider)
    return planner, prompts


def test_vlm_exact_decision_keys_for_both_union_branches():
    for payload in [PICK.to_dict(), STOP.to_dict()]:
        assert Decision.from_dict(payload).to_dict() == payload
        with pytest.raises(ValueError, match="exact keys"):
            Decision.from_dict({**payload, "comment": "untrusted metadata"})


def test_vlm_arguments_must_be_json_object_even_when_pairs_are_convertible():
    for arguments in ([["target", RED]], RED, None):
        with pytest.raises(ValueError, match="JSON object"):
            Decision.from_dict({**PICK.to_dict(), "arguments": arguments})


def test_vlm_stop_reason_requires_snake_case_string():
    for reason in (" human approval ", "STOP_NOW", 17):
        with pytest.raises(ValueError, match="snake_case"):
            Decision.from_dict({"type": "stop", "reason": reason})


def test_vlm_empty_choices_or_content_are_repaired_never_dispatched(tmp_path):
    for response in ({"choices": []}, completion(" \n\t ")):
        planner, prompts = fake_vlm(response, completion(json.dumps(STOP.to_dict())))
        result = episode(tmp_path, Probe(), planner)
        outcome(result, False, "operator_stop")
        assert len(prompts) == 2
        assert prompts[1]["format_repair_error"] == "INVALID_DECISION_FORMAT"


def test_vlm_fenced_and_surrounded_json_produce_same_stop_decision(tmp_path):
    encoded = json.dumps(STOP.to_dict())
    for content in (f"```json\n{encoded}\n```", f"Decision follows. {encoded} End."):
        planner, prompts = fake_vlm(completion(content))
        result = episode(tmp_path, Probe(), planner)
        outcome(result, False, "operator_stop")
        assert len(prompts) == 1


def test_vlm_successful_format_repair_preserves_step_budget_and_obs_seq(tmp_path):
    planner, prompts = fake_vlm(completion("bad"), completion(json.dumps(PICK.to_dict())),
                                completion(json.dumps(PLACE.to_dict())))
    result = episode(tmp_path, Probe(), planner, motions=("pick", "place"))
    outcome(result, True, "goal_satisfied")
    assert [prompt["obs_seq"] for prompt in prompts] == [1, 1, 2]
    assert prompts[0]["budgets"] == prompts[1]["budgets"]
    assert prompts[1]["format_repair_error"] == "INVALID_DECISION_FORMAT"
    assert "format_repair_error" not in prompts[2]
    assert result.plan.version == 1


def test_vlm_two_malformed_replies_exhaust_exactly_one_repair(tmp_path):
    planner, prompts = fake_vlm(completion("{"), completion("no decision"), completion(json.dumps(PICK.to_dict())))
    result = episode(tmp_path, Probe(), planner)
    rejected(result, "INVALID_DECISION_FORMAT", "invalid_arguments")
    assert len(prompts) == 2
    assert result.final_report.steps_taken == ()


def test_vlm_transport_exception_does_not_use_format_repair(tmp_path):
    planner, prompts = fake_vlm(TimeoutError(PRIVATE), completion(json.dumps(PICK.to_dict())))
    result = episode(tmp_path, Probe(), planner)
    outcome(result, False, "vlm_transport_error")
    assert len(prompts) == 1
    assert events(result, "step")[0]["error"]["code"] == "VLM_TRANSPORT_ERROR"


def test_vlm_missing_camera_frame_never_falls_back_to_text(tmp_path):
    cameras = []

    def camera(name):
        cameras.append(name)
        return None

    planner, prompts = fake_vlm(completion(json.dumps(PICK.to_dict())), frame_mode="wrist", frame_provider=camera)
    result = episode(tmp_path, Probe(), planner)
    outcome(result, False, "frame_unavailable")
    assert cameras == ["wrist"]
    assert prompts == []


def test_vlm_png_rejects_bad_base64_and_impossible_dimensions():
    encoded = base64.b64encode(b"\x01\x02\x03").decode()
    valid = encode_rgb8_base64_to_png_data_url(encoded, 1, 1)
    assert base64.b64decode(valid.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
    accepted = []
    for bad_frame in [("%%%?", 1, 1), (encoded + "$!", 1, 1), (encoded, 2, 1), ("", 0, 1)]:
        try:
            encode_rgb8_base64_to_png_data_url(*bad_frame)
        except ValueError:
            continue
        accepted.append(bad_frame)
    assert not accepted, f"invalid frames accepted: {accepted}"


# 9. JSONL redaction and final report integrity (10).


def assert_private_absent(path):
    raw = path.read_text(encoding="utf-8")
    leaks = [marker for marker in (SECRET, IMAGE) if marker in raw]
    assert not leaks, f"synthetic private values reached JSONL: {leaks}"


def test_trace_error_message_is_removed_from_every_event_and_report(tmp_path):
    hook = lambda _, name: failed(name, "GRASP_FAILED", message=PRIVATE)
    result = episode(tmp_path, Probe(hooks={("pick", 1): hook}), motions=("pick",))
    outcome(result, False, "non_retryable_action_error")
    assert events(result, "step")[0]["error"] == {"code": "GRASP_FAILED", "retryable": False}
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_error_details_keep_only_typed_allowlisted_fault_metadata(tmp_path):
    detail = {
        "fault_source": "injected_adapter_fault",
        "synthetic_interface_fault": True,
        "attempt": True,
        "authorization": SECRET,
        "camera": {"value": IMAGE},
    }
    hook = lambda _, name: failed(name, "GRASP_FAILED", details=detail)
    result = episode(tmp_path, Probe(hooks={("pick", 1): hook}), motions=("pick",))
    assert events(result, "step")[0]["error"]["details"] == {
        "fault_source": "injected_adapter_fault", "synthetic_interface_fault": True,
    }
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_error_code_does_not_echo_credential_or_image_payload(tmp_path):
    leaked_codes = []
    for code in (SECRET, IMAGE):
        hook = lambda _, name: failed(name, code)
        result = episode(tmp_path, Probe(hooks={("pick", 1): hook}), motions=("pick",))
        outcome(result, False, "non_retryable_action_error")
        if code in (tmp_path / "trace.jsonl").read_text(encoding="utf-8"):
            leaked_codes.append(code)
    assert not leaked_codes, f"structured error codes leaked synthetic private values: {leaked_codes}"


def test_trace_rejected_decision_does_not_echo_untrusted_tool_name_or_args(tmp_path):
    planner = Script(Decision.tool_call(SECRET, {"snapshot": IMAGE, "credential": SECRET}))
    result = episode(tmp_path, Probe(), planner)
    rejected(result, "UNKNOWN_OR_DISALLOWED_TOOL", "unknown_tool")
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_stop_reason_does_not_treat_credential_shaped_input_as_code(tmp_path):
    for reason in (PRIVATE, SECRET):
        result = episode(tmp_path, Probe(), Script(Decision.stop(reason)))
        assert result.success is False
        assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_motion_exception_text_never_enters_trace(tmp_path):
    result = episode(tmp_path, Probe(hooks={("pick", 1): raises_backend}), motions=("pick",))
    outcome(result, False, "action_execution_error")
    assert events(result, "step")[0]["error"]["code"] == "BACKEND_EXCEPTION"
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_observation_extensions_are_removed_at_top_and_object_levels(tmp_path):
    obs = scene(authorization=SECRET, debug_frame=IMAGE)
    obs["objects"][0]["diagnostics"] = {"env": SECRET, "frame": IMAGE}
    plugin = Probe(hooks={("observe", 1): lambda _, name: completed(name, obs)})
    result = episode(tmp_path, plugin, Script(STOP))
    compact = events(result, "initial_check")[0]["observation"]
    assert compact["objects"][0]["id"] == RED
    assert "diagnostics" not in compact["objects"][0]
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_plan_created_does_not_reintroduce_raw_observation_id(tmp_path):
    fixture_id = f"foreign {PRIVATE}"
    plugin = Probe(held=fixture_id, extra_objects=[{"id": fixture_id, "kind": "cube", "color": "blue"}])
    result = episode(tmp_path, plugin, Script(STOP))
    initial = events(result, "initial_check")[0]
    assert initial["observation"]["held_object_id"] == "unknown_obj"
    assert plan_steps(events(result, "plan_created")[0]["plan"])[0] == "release"
    assert_private_absent(tmp_path / "trace.jsonl")


def test_trace_nonfinite_plugin_sim_time_must_still_be_valid_jsonl(tmp_path):
    plugin = Probe(hooks={("observe", 1): lambda _, name: completed(name, scene(sim_time_s=float("nan")))})
    result = episode(tmp_path, plugin, Script(STOP))
    outcome(result, False, "operator_stop")
    assert result.final_observation["sim_time_s"] is None


def test_trace_final_report_keeps_exact_legitimate_steps_and_recovery_codes(tmp_path):
    result = episode(tmp_path, Probe(fail_place_object_lost_attempts={1}), motions=("pick", "place", "pick", "place"))
    final = read_trace(tmp_path / "trace.jsonl")[-1]["final_report"]
    assert final["steps_taken"] == ["1:pick(completed)", "2:place(failed)", "3:pick(completed)", "4:place(completed)"]
    assert final["recovery_events"] == ["step2:OBJECT_LOST->replan_pick_then_place"]
    assert final["final_reason"] == result.reason == "goal_satisfied"


# 10. CLI integration with mocked plugin and transport (10).


def cli_run(monkeypatch, capsys, tmp_path, plugin, instruction, *flags):
    monkeypatch.setattr(mock, "MockOraclePlugin", lambda **_: plugin)
    path = tmp_path / "nested" / "cli.jsonl"
    code = cli.main(["--backend", "mock", "--instruction", instruction, "--trace-out", str(path), *flags])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert plugin.close_count == 1
    return code, json.loads(captured.out), path


def test_cli_english_success_returns_zero_and_closes(tmp_path, monkeypatch, capsys):
    plugin = Probe()
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move the red cube to the left")
    assert (code, payload["success"], payload["reason"]) == (0, True, "goal_satisfied")
    assert plugin.motion_calls == [("pick", {"target": RED}), ("place", {"destination": LEFT})]
    assert plugin.invocations == ["observe", "observe", "verify", "pick", "observe", "verify", "place", "observe", "verify"]
    assert read_trace(path)[-1]["final_report"] == payload["final_report"]


def test_cli_russian_yo_and_dative_region_reach_grounded_destination(tmp_path, monkeypatch, capsys):
    plugin = Probe()
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Перенеси зелёный кубик к левой зоне")
    assert (code, payload["reason"]) == (0, "goal_satisfied")
    assert plugin.motion_calls == [("pick", {"target": GREEN}), ("place", {"destination": LEFT})]
    assert read_trace(path)[-1]["obs_seq"] == 3


def test_cli_execution_failure_returns_one_and_closes(tmp_path, monkeypatch, capsys):
    plugin = Probe(held=GREEN, enable_release=False)
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left")
    assert (code, payload["reason"]) == (1, "gripper_occupied_other_object")
    assert_calls(plugin, (), calls=["observe", "observe", "verify"])
    assert read_trace(path)[-1]["plan"]["status"] == "aborted"


def test_cli_resolver_refusal_returns_two_and_creates_final_trace(tmp_path, monkeypatch, capsys):
    plugin = Probe()
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Push red left")
    assert (code, payload["reason"]) == (2, "unsupported_goal")
    assert_calls(plugin, (), calls=["observe"])
    final, = read_trace(path)
    assert final["event_type"] == "final"
    assert final["reason"] == payload["reason"]
    assert final["steps_executed"] == final["pick_attempts"] == 0


def test_cli_live_duplicate_color_reports_all_candidates_before_verify(tmp_path, monkeypatch, capsys):
    plugin = Probe(extra_objects=[{"id": "red_cube_02", "color": "red", "kind": "cube"}])
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left")
    assert (code, payload["reason"]) == (2, "ambiguous_goal")
    assert_calls(plugin, (), calls=["observe"])
    assert set(payload["candidates"]) == {RED, "red_cube_02"}
    assert read_trace(path)[0]["candidates"] == payload["candidates"]


def test_cli_failed_startup_observe_returns_one_and_closes(tmp_path, monkeypatch, capsys):
    plugin = Probe(hooks={("observe", 1): lambda _, name: failed(name, "SIMULATION_ERROR")})
    code, payload, _ = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left")
    assert (code, payload["reason"], payload["steps_executed"]) == (1, "backend_unavailable", 0)
    assert_calls(plugin, (), calls=["observe"])


def test_cli_startup_observe_exception_has_same_public_failure_as_failed_result(tmp_path, monkeypatch, capsys):
    plugin = Probe(hooks={("observe", 1): raises_backend})
    try:
        code, payload, _ = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left")
    finally:
        assert plugin.close_count == 1
        assert_calls(plugin, (), calls=["observe"])
    assert (code, payload["reason"]) == (1, "backend_unavailable")


def test_cli_unexpected_runner_exception_still_closes_once(monkeypatch):
    plugin = Probe()
    monkeypatch.setattr(mock, "MockOraclePlugin", lambda **_: plugin)

    def crash_in_run(**_):
        raise RuntimeError("run fixture exception")

    monkeypatch.setattr(cli, "run", crash_in_run)
    with pytest.raises(RuntimeError, match="run fixture exception"):
        cli.main(["--backend", "mock", "--instruction", "Move red left"])
    assert plugin.close_count == 1
    assert_calls(plugin, (), calls=["observe"])


def test_cli_vlm_profiles_select_env_endpoint_model_and_credential(tmp_path, monkeypatch, capsys):
    captured_configs = []

    def make_planner(config, *, frame_provider):
        captured_configs.append((config.base_url, config.model, config.api_key))
        assert frame_provider is None
        return Script(STOP)

    monkeypatch.setattr(cli, "VLMPlanner", make_planner)
    for prefix, endpoint, model, key in [
        ("MTR", "mtr", "mtr-model", "fixture-mtr-key"),
        ("ROUTERAI", "routerai", "routerai-model", "fixture-routerai-key"),
        ("LOCAL_VLM", "local", "local-model", "fixture-local-key"),
    ]:
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{endpoint}.invalid/v1/")
        monkeypatch.setenv(f"{prefix}_MODEL", model)
        monkeypatch.setenv(f"{prefix}_API_KEY", key)

    for profile in ("mtr", "routerai", "local_qwen"):
        if profile == "routerai":
            for suffix in ("BASE_URL", "MODEL", "API_KEY"):
                monkeypatch.delenv(f"MTR_{suffix}")
        plugin = Probe()
        code, payload, _ = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left",
                                   "--planner", "vlm", "--vlm-profile", profile)
        assert (code, payload["reason"]) == (1, "operator_stop")
        assert_calls(plugin, (), calls=["observe", "observe", "verify"])

    assert captured_configs == [
        ("https://mtr.invalid/v1", "mtr-model", "fixture-mtr-key"),
        ("https://routerai.invalid/v1", "routerai-model", "fixture-routerai-key"),
        ("https://local.invalid/v1", "local-model", "fixture-local-key"),
    ]


def test_cli_vlm_key_stays_in_http_header_even_if_transport_error_echoes_it(tmp_path, monkeypatch, capsys):
    headers_seen = []
    monkeypatch.setenv("MTR_API_KEY", SECRET)
    monkeypatch.setenv("MTR_BASE_URL", "https://vlm.invalid/v1")
    monkeypatch.setenv("MTR_MODEL", "fake-model")

    def transport(_url, _payload, headers, _timeout):
        headers_seen.append(headers)
        raise TimeoutError(f"transport echoed {headers['Authorization']} alongside {IMAGE}")

    monkeypatch.setattr("orchestrator.planners.vlm._default_http_post", transport)
    plugin = Probe()
    code, payload, path = cli_run(monkeypatch, capsys, tmp_path, plugin, "Move red left", "--planner", "vlm")
    assert (code, payload["reason"]) == (1, "vlm_transport_error")
    assert [headers["Authorization"] for headers in headers_seen] == [f"Bearer {SECRET}"]
    assert_calls(plugin, (), calls=["observe", "observe", "verify"])
    assert SECRET not in json.dumps(payload)
    assert IMAGE not in json.dumps(payload)
    assert_private_absent(path)
