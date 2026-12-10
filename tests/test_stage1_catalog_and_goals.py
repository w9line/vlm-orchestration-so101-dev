"""Unit tests for dynamic ToolCatalog and observation-grounded GoalResolver (Stage 1)."""
from __future__ import annotations

from orchestrator.contracts import ToolSpec
from orchestrator.goal_resolver import resolve_goal_from_observation
from orchestrator.tool_catalog import ToolCatalog
from plugins.mock import MockOraclePlugin, default_oracle_tool_specs


def _sample_observation(*, extra_red: bool = False) -> dict:
    objects = [
        {"id": "red_cube_01", "name": "red cube", "color": "red", "kind": "cube", "region": "right"},
        {"id": "green_cube_01", "name": "green cube", "color": "green", "kind": "cube", "region": "center"},
        {"id": "blue_cube_01", "name": "blue cube", "color": "blue", "kind": "cube", "region": "center"},
        {"id": "yellow_cube_01", "name": "yellow cube", "color": "yellow", "kind": "cube", "region": "center"},
        {"id": "green_container_01", "name": "green container", "color": "green", "kind": "container", "region": "left"},
    ]
    if extra_red:
        objects.append(
            {"id": "red_cube_02", "name": "red cube 2", "color": "red", "kind": "cube", "region": "center"}
        )
    return {"gripper": "open", "held_object_id": None, "objects": objects}


def test_tool_catalog_categorizes_and_excludes_disallowed_tools() -> None:
    specs = default_oracle_tool_specs() + [
        ToolSpec(name="release", description="Open gripper.", input_schema={"type": "object", "properties": {}, "additionalProperties": False}),
        ToolSpec(name="get_frame", description="Camera frame.", input_schema={"type": "object", "properties": {"camera": {"type": "string"}}, "required": ["camera"]}),
        ToolSpec(name="reset", description="Admin reset.", input_schema={"type": "object", "properties": {}}),
    ]
    catalog = ToolCatalog.from_specs(specs)

    assert catalog.has_required_loop_tools() is True
    assert sorted(catalog.motion_tools) == ["pick", "place", "release"]
    assert "get_frame" in catalog.observation_tools
    assert "verify" in catalog.verification_tools
    assert "reset" not in catalog.motion_tools
    assert catalog.has_motion_tool("release") is True


def test_tool_catalog_detects_missing_required_loop_tools() -> None:
    incomplete = ToolCatalog.from_specs([s for s in default_oracle_tool_specs() if s.name != "verify"])
    assert incomplete.has_required_loop_tools() is False


def test_tool_catalog_from_plugin() -> None:
    plugin = MockOraclePlugin()
    catalog = ToolCatalog.from_plugin(plugin)
    assert catalog.has_required_loop_tools() is True
    assert set(catalog.motion_tools) <= {"pick", "place", "release"}


def test_goal_resolver_supports_all_cubes_and_russian_cases() -> None:
    obs = _sample_observation()

    cases = [
        ("Перенеси красного кубика в левую зону", "red_cube_01", "left"),
        ("Переложи зелёного кубика в правую зону", "green_cube_01", "right"),
        ("Поставь синего кубика в центр", "blue_cube_01", "center"),
        ("Move yellow cube to left", "yellow_cube_01", "left"),
        ("Move blue_cube_01 to right", "blue_cube_01", "right"),
    ]
    for phrase, expected_id, expected_region in cases:
        res = resolve_goal_from_observation(phrase, obs)
        assert res.goal is not None, f"failed for {phrase}: {res.explanation}"
        assert res.reason is None
        assert res.goal.target_object == expected_id
        assert res.goal.destination == {"kind": "region", "region": expected_region}


def test_goal_resolver_catches_duplicate_color_ambiguity_against_live_scene() -> None:
    obs_dup = _sample_observation(extra_red=True)

    res_ambig = resolve_goal_from_observation("Move red cube to left", obs_dup)
    assert res_ambig.goal is None
    assert res_ambig.reason == "ambiguous_goal"
    assert set(res_ambig.candidates) == {"red_cube_01", "red_cube_02"}

    # Explicit ID resolves ambiguity cleanly!
    res_exact = resolve_goal_from_observation("Move red_cube_02 to left", obs_dup)
    assert res_exact.goal is not None
    assert res_exact.goal.target_object == "red_cube_02"
    assert res_exact.goal.destination == {"kind": "region", "region": "left"}


def test_goal_resolver_rejects_missing_noncube_and_unsupported_goals() -> None:
    obs = _sample_observation()

    res_missing_color = resolve_goal_from_observation("Move purple cube to left", obs)
    assert res_missing_color.goal is None
    assert res_missing_color.reason == "target_not_found"

    res_missing_id = resolve_goal_from_observation("Move red_cube_99 to left", obs)
    assert res_missing_id.goal is None
    assert res_missing_id.reason == "target_not_found"

    res_container = resolve_goal_from_observation("Move green_container_01 to right", obs)
    assert res_container.goal is None
    assert res_container.reason == "unsupported_goal"

    res_stack = resolve_goal_from_observation("Stack red cube on green cube left", obs)
    assert res_stack.goal is None
    assert res_stack.reason == "unsupported_goal"

    res_empty = resolve_goal_from_observation("   ", obs)
    assert res_empty.goal is None
    assert res_empty.reason == "ambiguous_goal"
