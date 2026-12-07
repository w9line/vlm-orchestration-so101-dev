"""VLM-ready bounded agent loop for SO-101 manipulation."""
from __future__ import annotations

from .contracts import (
    Decision,
    ErrorInfo,
    FrameUnavailableError,
    Goal,
    Planner,
    PlannerTransportError,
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
from .loop import run

__all__ = [
    "Decision",
    "ErrorInfo",
    "FrameUnavailableError",
    "Goal",
    "Planner",
    "PlannerTransportError",
    "RobotPlugin",
    "RunLimits",
    "RunResult",
    "StepContext",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "run",
    "validate_tool_call",
]
