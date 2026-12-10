"""Core contracts, ports, planning/failure models, and strict pre-dispatch schema validation."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

CONTRACT_VERSION = "0.3"
PINNED_ORACLE_BACKEND_SHA = "234b1404f5febf08d888aa3992957b3b0c68f4e1"
DEFAULT_ALLOWED_MOTION_TOOLS: tuple[str, ...] = ("pick", "place", "release")
RECOVERABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "GRASP_FAILED",
        "OBJECT_LOST",
        "PLACEMENT_FAILED",
        "UNSTABLE_PLACEMENT",
        "RELEASE_FAILED",
        "TARGET_UNREACHABLE",
    }
)
_STOP_REASON_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


class ToolValidationError(ValueError):
    """Raised when a proposed tool call violates the allowed tool registry or JSON Schema."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class PlannerTransportError(RuntimeError):
    """Raised when an external planner API fails at transport/HTTP/timeout level (not format error)."""

    def __init__(self, code: str = "vlm_transport_error", message: str = "planner transport failed") -> None:
        super().__init__(message)
        self.code = code


class FrameUnavailableError(RuntimeError):
    """Raised when a required camera frame is unavailable in front/wrist VLM mode."""

    def __init__(self, camera: str) -> None:
        super().__init__(f"camera frame unavailable: {camera}")
        self.camera = camera
        self.code = "frame_unavailable"


@dataclass(frozen=True)
class Goal:
    """Structured task objective passed to the orchestrator loop."""

    instruction: str
    predicate: dict[str, Any]
    target_object: str | None = None
    destination: dict[str, Any] | None = None
    scenario: str = "tabletop"

    def __post_init__(self) -> None:
        if not self.instruction or not self.instruction.strip():
            raise ValueError("goal instruction must be nonempty")
        if not isinstance(self.predicate, dict) or not self.predicate:
            raise ValueError("goal predicate must be a nonempty dict")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanStep:
    """Single planned high-level manipulation step in ExecutionPlan."""

    step_id: str
    action: Literal["pick", "place", "release"]
    target_object: str | None = None
    destination: dict[str, Any] | None = None
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionPlan:
    """Explicit multi-step plan constructed from the task, live state, and tool catalog."""

    version: int
    goal_summary: str
    steps: tuple[PlanStep, ...]
    status: Literal["active", "replanned", "completed", "aborted"] = "active"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "goal_summary": self.goal_summary,
            "status": self.status,
            "note": self.note,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class FailureAnalysis:
    """Structured diagnosis produced after a motion failure or unexpected world state."""

    error_code: str
    category: Literal["recoverable", "needs_clear_gripper", "fatal"]
    retryable: bool
    recommended_action: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalReport:
    """Human-readable outcome report ('сообщить о результате' / 'объяснись')."""

    status: Literal["goal_satisfied", "failed"]
    headline: str
    explanation: str
    steps_taken: tuple[str, ...]
    recovery_events: tuple[str, ...]
    final_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolSpec:
    """Public tool specification matching OracleBackend.list_tools() entries."""

    name: str
    description: str
    input_schema: dict[str, Any]
    preconditions: tuple[str, ...] = ()
    returns: str = "ToolResult"
    errors: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ToolSpec":
        return cls(
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            input_schema=dict(raw["input_schema"]),
            preconditions=tuple(raw.get("preconditions", ())),
            returns=str(raw.get("returns", "ToolResult")),
            errors=tuple(raw.get("errors", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "preconditions": list(self.preconditions),
            "returns": self.returns,
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class ToolCall:
    """A single validated or proposed tool invocation."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tool, str) or not self.tool:
            raise ValueError("tool name must be a nonempty string")
        if not isinstance(self.arguments, dict):
            raise ValueError("tool arguments must be a dict")

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "arguments": self.arguments}


@dataclass(frozen=True)
class Decision:
    """Single-step planner output: either one tool_call or an explicit stop."""

    type: Literal["tool_call", "stop"]
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.type == "tool_call":
            if not isinstance(self.tool, str) or not self.tool:
                raise ValueError("tool_call decision requires a nonempty tool name")
            if not isinstance(self.arguments, dict):
                raise ValueError("tool_call decision requires dict arguments")
        elif self.type == "stop":
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("stop decision requires a nonempty reason")
        else:
            raise ValueError(f"unsupported decision type: {self.type!r}")

    @classmethod
    def tool_call(cls, tool: str, arguments: dict[str, Any] | None = None) -> "Decision":
        return cls(type="tool_call", tool=tool, arguments=dict(arguments or {}))

    @classmethod
    def stop(cls, reason: str) -> "Decision":
        return cls(type="stop", reason=reason)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Decision":
        if not isinstance(raw, dict):
            raise ValueError("decision payload must be a JSON object")
        dtype = raw.get("type")
        if dtype == "tool_call":
            expected_keys = {"type", "tool", "arguments"}
            if set(raw.keys()) != expected_keys:
                raise ValueError("tool_call decision must contain exact keys: type, tool, arguments")
            tool = raw["tool"]
            arguments = raw["arguments"]
            if not isinstance(tool, str) or not tool:
                raise ValueError("tool_call.tool must be a nonempty string")
            if not isinstance(arguments, dict):
                raise ValueError("tool_call.arguments must be a JSON object")
            return cls(type="tool_call", tool=tool, arguments=dict(arguments))
        if dtype == "stop":
            expected_keys = {"type", "reason"}
            if set(raw.keys()) != expected_keys:
                raise ValueError("stop decision must contain exact keys: type, reason")
            reason = raw["reason"]
            if not isinstance(reason, str) or not _STOP_REASON_RE.fullmatch(reason):
                raise ValueError("stop.reason must be a snake_case string code")
            return cls(type="stop", reason=reason)
        raise ValueError(f"unsupported decision type: {dtype!r}")

    def as_tool_call(self) -> ToolCall:
        if self.type != "tool_call" or self.tool is None:
            raise ValueError("decision is not a tool_call")
        return ToolCall(tool=self.tool, arguments=self.arguments)

    def to_dict(self) -> dict[str, Any]:
        if self.type == "tool_call":
            return {"type": "tool_call", "tool": self.tool, "arguments": self.arguments}
        return {"type": "stop", "reason": self.reason}


@dataclass(frozen=True)
class ErrorInfo:
    """Structured tool error compatible with so101-oracle-backend ErrorInfo."""

    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code or not self.message:
            raise ValueError("error code and message must be nonempty")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ErrorInfo":
        return cls(
            code=str(raw["code"]),
            message=str(raw["message"]),
            retryable=bool(raw.get("retryable", False)),
            details=dict(raw.get("details") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolResult:
    """Structured result of invoking a plugin tool."""

    action_id: str
    tool: str
    success: bool
    status: Literal["completed", "failed", "cancelled"]
    duration_ms: float
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    verification: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        if not self.action_id or not self.tool:
            raise ValueError("action_id and tool must be nonempty")
        if self.status not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"invalid status: {self.status!r}")
        if self.success != (self.status == "completed" and self.error is None):
            raise ValueError("success/status/error are inconsistent")
        if self.status != "completed" and self.error is None:
            raise ValueError("failed/cancelled results require structured error information")
        if not math.isfinite(float(self.duration_ms)) or self.duration_ms < 0:
            raise ValueError("duration_ms must be finite and nonnegative")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ToolResult":
        err_raw = raw.get("error")
        err = ErrorInfo.from_dict(err_raw) if isinstance(err_raw, dict) else err_raw
        return cls(
            action_id=str(raw["action_id"]),
            tool=str(raw["tool"]),
            success=bool(raw["success"]),
            status=raw["status"],
            duration_ms=float(raw["duration_ms"]),
            state_before=raw.get("state_before"),
            state_after=raw.get("state_after"),
            verification=dict(raw.get("verification") or {}),
            output=dict(raw.get("output") or {}),
            error=err,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepContext:
    """Read-only context provided to any Planner (deterministic or VLM) on each step."""

    instruction: str
    goal: Goal
    allowed_tools: tuple[ToolSpec, ...]
    observation: dict[str, Any]
    last_step: dict[str, Any] | None
    step_index: int
    remaining_actions: int
    remaining_pick_attempts: int
    format_repair_error: str | None = None
    obs_seq: int = 0
    plan: ExecutionPlan | None = None
    failure_analysis: FailureAnalysis | None = None
    remaining_timeout_s: float | None = None


@dataclass(frozen=True)
class RunLimits:
    """Deterministic safety and budget limits for one agent run."""

    max_actions: int = 6
    max_pick_attempts: int = 2
    timeout_s: float = 120.0
    max_format_repairs: int = 1
    allowed_motion_tools: tuple[str, ...] = DEFAULT_ALLOWED_MOTION_TOOLS

    def __post_init__(self) -> None:
        if self.max_actions < 0:
            raise ValueError("max_actions must be >= 0")
        if self.max_pick_attempts < 0:
            raise ValueError("max_pick_attempts must be >= 0")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and > 0")
        if self.max_format_repairs < 0:
            raise ValueError("max_format_repairs must be >= 0")


@dataclass(frozen=True)
class RunResult:
    """Final outcome of an orchestrator run."""

    run_id: str
    success: bool
    reason: str
    seed: int
    scenario: str
    backend_sha: str
    planner_mode: str
    steps_executed: int
    pick_attempts: int
    final_verify: dict[str, Any] | None
    final_observation: dict[str, Any] | None
    trace_path: str | None = None
    fault_source: str | None = None
    events: tuple[dict[str, Any], ...] = ()
    plan: ExecutionPlan | None = None
    final_report: FinalReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class RobotPlugin(Protocol):
    """Swappable execution backend (MuJoCo oracle, mock, or future real SO-101)."""

    def list_tools(self) -> list[ToolSpec]:
        ...

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class Planner(Protocol):
    """Swappable decision maker (deterministic baseline or VLM client)."""

    mode: str

    def choose(self, context: StepContext) -> Decision:
        ...


def validate_tool_call(call: ToolCall, allowed_tools: dict[str, ToolSpec]) -> None:
    """Validate tool name and arguments against the allowed JSON-Schema subset before dispatch."""
    if call.tool not in allowed_tools:
        raise ToolValidationError(
            "UNKNOWN_OR_DISALLOWED_TOOL",
            f"tool {call.tool!r} is not in allowed tools: {sorted(allowed_tools)}",
        )
    spec = allowed_tools[call.tool]
    try:
        _validate_schema(spec.input_schema, call.arguments, path="$")
    except ValueError as exc:
        raise ToolValidationError("INVALID_ARGUMENTS", str(exc)) from exc


def _validate_schema(schema: dict[str, Any], value: Any, path: str = "$") -> None:
    """Strict JSON-Schema subset validator aligned with so101-oracle-backend registry."""
    if not isinstance(schema, dict):
        raise ValueError(f"schema at {path} must be an object")

    for key in ("allOf", "anyOf", "oneOf"):
        if key in schema:
            options = schema[key]
            if not isinstance(options, list) or not options:
                raise ValueError(f"{key} at {path} must be a nonempty array")
            matched = 0
            for option in options:
                try:
                    _validate_schema(option, value, path)
                    matched += 1
                except ValueError:
                    pass
            if key == "allOf" and matched != len(options):
                raise ValueError(f"value at {path} does not match allOf")
            if key == "anyOf" and matched < 1:
                raise ValueError(f"value at {path} does not match anyOf")
            if key == "oneOf" and matched != 1:
                raise ValueError(f"value at {path} must match exactly one oneOf schema")

    if "const" in schema and value != schema["const"]:
        raise ValueError(f"value at {path} must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"value at {path} must be one of {schema['enum']!r}")

    typ = schema.get("type")
    type_map = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v),
        "null": lambda v: v is None,
    }
    if typ is not None:
        allowed = typ if isinstance(typ, list) else [typ]
        if not any(t in type_map and type_map[t](value) for t in allowed):
            raise ValueError(f"value at {path} must have JSON type {typ!r}")

    if isinstance(value, dict):
        required = schema.get("required", [])
        missing = [k for k in required if k not in value]
        if missing:
            raise ValueError(f"missing required arguments at {path}: {missing}")
        props = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, val in value.items():
            child = f"{path}.{key}"
            if key in props:
                _validate_schema(props[key], val, child)
            elif additional is False:
                raise ValueError(f"unexpected argument at {child}")
            elif isinstance(additional, dict):
                _validate_schema(additional, val, child)

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ValueError(f"array at {path} has too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValueError(f"array at {path} has too many items")
        if "items" in schema:
            for idx, item in enumerate(value):
                _validate_schema(schema["items"], item, f"{path}[{idx}]")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValueError(f"string at {path} is too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValueError(f"string at {path} is too long")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            raise ValueError(f"string at {path} does not match pattern")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"number at {path} is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"number at {path} is above maximum")
