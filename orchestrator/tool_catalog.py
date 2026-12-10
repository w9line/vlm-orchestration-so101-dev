"""Dynamic plugin tool catalog discovery, role categorization, and pre-dispatch validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .contracts import DEFAULT_ALLOWED_MOTION_TOOLS, RobotPlugin, ToolCall, ToolSpec, validate_tool_call

OBSERVATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "observe",
        "list_objects",
        "find",
        "inspect",
        "list_regions",
        "find_free_space",
        "get_frame",
        "is_holding",
        "is_reachable",
    }
)
VERIFICATION_TOOL_NAMES: frozenset[str] = frozenset({"verify"})


@dataclass(frozen=True)
class ToolCatalog:
    """Categorized snapshot of tools dynamically advertised by a RobotPlugin."""

    all_tools: dict[str, ToolSpec]
    motion_tools: dict[str, ToolSpec]
    observation_tools: dict[str, ToolSpec]
    verification_tools: dict[str, ToolSpec]

    @classmethod
    def from_specs(
        cls,
        specs: Iterable[ToolSpec],
        *,
        allowed_motion_tools: tuple[str, ...] = DEFAULT_ALLOWED_MOTION_TOOLS,
    ) -> "ToolCatalog":
        all_map = {spec.name: spec for spec in specs}
        motion = {
            name: spec for name, spec in all_map.items() if name in allowed_motion_tools and name in DEFAULT_ALLOWED_MOTION_TOOLS
        }
        obs = {
            name: spec for name, spec in all_map.items() if name in OBSERVATION_TOOL_NAMES
        }
        ver = {
            name: spec for name, spec in all_map.items() if name in VERIFICATION_TOOL_NAMES
        }
        return cls(
            all_tools=all_map,
            motion_tools=motion,
            observation_tools=obs,
            verification_tools=ver,
        )

    @classmethod
    def from_plugin(
        cls,
        plugin: RobotPlugin,
        *,
        allowed_motion_tools: tuple[str, ...] = DEFAULT_ALLOWED_MOTION_TOOLS,
    ) -> "ToolCatalog":
        return cls.from_specs(plugin.list_tools(), allowed_motion_tools=allowed_motion_tools)

    def has_required_loop_tools(self) -> bool:
        return "observe" in self.all_tools and "verify" in self.all_tools

    def has_motion_tool(self, name: str) -> bool:
        return name in self.motion_tools

    def sorted_motion_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self.motion_tools[name] for name in sorted(self.motion_tools))

    def validate_motion_call(self, call: ToolCall) -> None:
        validate_tool_call(call, self.motion_tools)

    def summary_for_trace(self) -> dict[str, list[str]]:
        return {
            "motion": sorted(self.motion_tools),
            "observation": sorted(self.observation_tools),
            "verification": sorted(self.verification_tools),
        }
