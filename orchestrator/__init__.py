"""VLM-ready bounded agent loop for SO-101 manipulation."""
from __future__ import annotations

from .contracts import (
    Decision,
    ErrorInfo,
    ExecutionPlan,
    FailureAnalysis,
    FinalReport,
    FrameUnavailableError,
    Goal,
    Planner,
    PlannerTransportError,
    PlanStep,
    RECOVERABLE_ERROR_CODES,
    RobotPlugin,
    RunLimits,
    RunResult,
    StepContext,
    ToolCall,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    validate_tool_call,
)
from .goal_resolver import GoalResolution, build_transfer_goal, resolve_goal_from_observation
from .loop import run
from .tool_catalog import ToolCatalog

__all__ = [
    "Decision",
    "ErrorInfo",
    "ExecutionPlan",
    "FailureAnalysis",
    "FinalReport",
    "FrameUnavailableError",
    "Goal",
    "GoalResolution",
    "Planner",
    "PlannerTransportError",
    "PlanStep",
    "RECOVERABLE_ERROR_CODES",
    "RobotPlugin",
    "RunLimits",
    "RunResult",
    "StepContext",
    "ToolCall",
    "ToolCatalog",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "build_transfer_goal",
    "resolve_goal_from_observation",
    "run",
    "validate_tool_call",
]
