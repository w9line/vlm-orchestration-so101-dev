"""Strict typed contracts and schema parsers for the six-role VLM orchestrator architecture."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

RoleName = Literal[
    "decompose",
    "tool_plan",
    "step_verify",
    "recovery",
    "mission_verify",
    "subtask_verify",
]

ALL_ROLES: tuple[RoleName, ...] = (
    "decompose",
    "tool_plan",
    "step_verify",
    "recovery",
    "mission_verify",
    "subtask_verify",
)

VALID_REGIONS: frozenset[str] = frozenset({"left", "center", "right"})
VALID_POSTCONDITIONS: frozenset[str] = frozenset(
    {
        "holding_target",
        "object_in_region_released",
        "gripper_released",
    }
)
_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class RoleValidationError(ValueError):
    """Raised when a role response violates its strict output contract."""

    def __init__(
        self,
        role: RoleName,
        code: str,
        message: str,
        *,
        error_code: str | None = None,
        schema_field: str | None = None,
        attempt_diagnostics: tuple[dict[str, Any], ...] = (),
    ) -> None:
        super().__init__(message)
        self.role = role
        self.code = code
        self.message = message
        self.error_code = error_code
        self.schema_field = schema_field
        self.attempt_diagnostics = tuple(dict(item) for item in attempt_diagnostics)


_FIELD_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_.\[\]]*)\s+")


def classify_role_validation_failure(exc: Exception) -> tuple[str, str | None]:
    """Map a role parse/schema exception to safe `(error_code, schema_field)` without raw VLM text."""
    if isinstance(exc, RoleValidationError) and exc.error_code:
        return exc.error_code, exc.schema_field
    if isinstance(exc, json.JSONDecodeError):
        return "json_decode_error", None

    msg = str(exc)
    if "No JSON object found" in msg:
        return "json_not_found", None

    match = _FIELD_PREFIX_RE.match(msg)
    field_name = match.group(1) if match else None
    if "must contain exact keys" in msg:
        return "invalid_keys", field_name
    if "exceeds max length" in msg:
        return "max_length_exceeded", field_name
    if "must be snake_case" in msg:
        return "invalid_code_format", field_name
    if "must be a JSON object" in msg:
        return "non_object_json", field_name
    if "must be a nonempty string" in msg:
        return "invalid_nonempty_string", field_name
    if "must be a list" in msg:
        return "invalid_list", field_name
    if "must be a boolean" in msg:
        return "invalid_boolean", field_name
    if "must be an integer" in msg or "must be >=" in msg:
        return "invalid_integer", field_name
    if "must be" in msg:
        return "invalid_enum_or_value", field_name
    return "schema_validation_error", field_name


def _require_exact_keys(raw: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object")
    if set(raw.keys()) != expected:
        raise ValueError(
            f"{label} must contain exact keys {sorted(expected)}, got {sorted(raw.keys())}"
        )
    return raw


def _require_nonempty_str(value: Any, label: str, *, max_len: int = 240) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    if len(value) > max_len:
        raise ValueError(f"{label} exceeds max length {max_len}")
    return value.strip()


def _require_code(value: Any, label: str) -> str:
    s = _require_nonempty_str(value, label, max_len=64)
    if not _CODE_RE.fullmatch(s):
        raise ValueError(f"{label} must be snake_case matching {_CODE_RE.pattern}: {s!r}")
    return s


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return value


def _parse_region_destination(raw: Any, label: str) -> dict[str, Any]:
    dest = _require_exact_keys(raw, {"kind", "region"}, label)
    if dest["kind"] != "region":
        raise ValueError(f"{label}.kind must be 'region'")
    region = dest["region"]
    if not isinstance(region, str) or region not in VALID_REGIONS:
        raise ValueError(f"{label}.region must be one of {sorted(VALID_REGIONS)}")
    return {"kind": "region", "region": region}


@dataclass(frozen=True)
class SubtaskSpec:
    """One ordered transfer subtask inside TaskPlan (up to 2 distinct cubes in v1.1)."""

    subtask_id: str
    instruction: str
    target_object: str
    destination: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: Any) -> "SubtaskSpec":
        obj = _require_exact_keys(
            raw,
            {"subtask_id", "instruction", "target_object", "destination"},
            "subtask",
        )
        sid = _require_nonempty_str(obj["subtask_id"], "subtask.subtask_id", max_len=64)
        if not _ID_RE.fullmatch(sid):
            raise ValueError(f"subtask.subtask_id contains invalid characters: {sid!r}")
        instr = _require_nonempty_str(obj["instruction"], "subtask.instruction", max_len=240)
        target = _require_nonempty_str(obj["target_object"], "subtask.target_object", max_len=64)
        if not _ID_RE.fullmatch(target):
            raise ValueError(f"subtask.target_object contains invalid characters: {target!r}")
        dest = _parse_region_destination(obj["destination"], "subtask.destination")
        return cls(
            subtask_id=sid,
            instruction=instr,
            target_object=target,
            destination=dest,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskPlan:
    """Output of Role 1 (decompose): ordered subtasks or explicit pre-motion rejection."""

    status: Literal["ok", "rejected"]
    task_plan_version: int
    subtasks: tuple[SubtaskSpec, ...]
    reason: str

    @classmethod
    def from_dict(cls, raw: Any) -> "TaskPlan":
        obj = _require_exact_keys(
            raw,
            {"status", "task_plan_version", "subtasks", "reason"},
            "TaskPlan",
        )
        status = obj["status"]
        if status not in {"ok", "rejected"}:
            raise ValueError("TaskPlan.status must be 'ok' or 'rejected'")
        version = _require_int(obj["task_plan_version"], "TaskPlan.task_plan_version", minimum=1)
        reason = _require_code(obj["reason"], "TaskPlan.reason")
        raw_subtasks = obj["subtasks"]
        if not isinstance(raw_subtasks, list):
            raise ValueError("TaskPlan.subtasks must be a list")
        subtasks = tuple(SubtaskSpec.from_dict(item) for item in raw_subtasks)
        if status == "rejected" and subtasks:
            raise ValueError("TaskPlan with status='rejected' must have empty subtasks")
        if status == "ok":
            if not (1 <= len(subtasks) <= 2):
                raise ValueError("TaskPlan with status='ok' must have 1 or 2 ordered subtasks in v1.1")
            seen_ids: set[str] = set()
            seen_targets: set[str] = set()
            for st in subtasks:
                if st.subtask_id in seen_ids:
                    raise ValueError(f"Duplicate subtask_id in TaskPlan: {st.subtask_id!r}")
                if st.target_object in seen_targets:
                    raise ValueError(f"Duplicate target_object in TaskPlan: {st.target_object!r}")
                seen_ids.add(st.subtask_id)
                seen_targets.add(st.target_object)
        return cls(
            status=status,
            task_plan_version=version,
            subtasks=subtasks,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "task_plan_version": self.task_plan_version,
            "subtasks": [st.to_dict() for st in self.subtasks],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PlannedToolStep:
    """Single candidate tool step inside ToolPlan with a typed post-condition invariant."""

    tool: str
    arguments: dict[str, Any]
    expected_postcondition: Literal[
        "holding_target",
        "object_in_region_released",
        "gripper_released",
    ]

    @classmethod
    def from_dict(cls, raw: Any) -> "PlannedToolStep":
        obj = _require_exact_keys(
            raw,
            {"tool", "arguments", "expected_postcondition"},
            "PlannedToolStep",
        )
        tool = _require_nonempty_str(obj["tool"], "PlannedToolStep.tool", max_len=64)
        if not isinstance(obj["arguments"], dict):
            raise ValueError("PlannedToolStep.arguments must be a dict")
        post = obj["expected_postcondition"]
        if not isinstance(post, str) or post not in VALID_POSTCONDITIONS:
            raise ValueError(
                f"PlannedToolStep.expected_postcondition must be one of {sorted(VALID_POSTCONDITIONS)}"
            )
        return cls(
            tool=tool,
            arguments=dict(obj["arguments"]),
            expected_postcondition=post,  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolPlan:
    """Output of Role 2 (tool_plan): bounded queue of candidate ToolCalls tied to obs_seq."""

    status: Literal["ok", "stop"]
    subtask_id: str
    tool_plan_version: int
    base_obs_seq: int
    steps: tuple[PlannedToolStep, ...]
    reason: str

    @classmethod
    def from_dict(cls, raw: Any) -> "ToolPlan":
        obj = _require_exact_keys(
            raw,
            {"status", "subtask_id", "tool_plan_version", "base_obs_seq", "steps", "reason"},
            "ToolPlan",
        )
        status = obj["status"]
        if status not in {"ok", "stop"}:
            raise ValueError("ToolPlan.status must be 'ok' or 'stop'")
        subtask_id = _require_nonempty_str(obj["subtask_id"], "ToolPlan.subtask_id", max_len=64)
        version = _require_int(obj["tool_plan_version"], "ToolPlan.tool_plan_version", minimum=1)
        base_obs_seq = _require_int(obj["base_obs_seq"], "ToolPlan.base_obs_seq", minimum=1)
        reason = _require_code(obj["reason"], "ToolPlan.reason")
        raw_steps = obj["steps"]
        if not isinstance(raw_steps, list):
            raise ValueError("ToolPlan.steps must be a list")
        steps = tuple(PlannedToolStep.from_dict(item) for item in raw_steps)
        if status == "stop" and steps:
            raise ValueError("ToolPlan with status='stop' must have empty steps")
        if status == "ok" and not (1 <= len(steps) <= 3):
            raise ValueError("ToolPlan with status='ok' must have 1 to 3 steps")
        return cls(
            status=status,
            subtask_id=subtask_id,
            tool_plan_version=version,
            base_obs_seq=base_obs_seq,
            steps=steps,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "subtask_id": self.subtask_id,
            "tool_plan_version": self.tool_plan_version,
            "base_obs_seq": self.base_obs_seq,
            "steps": [step.to_dict() for step in self.steps],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StepAssessment:
    """Output of Role 3 (step_verify): step outcome evidence (advisory to controller checks)."""

    status: Literal["passed", "failed", "uncertain"]
    reason_code: str
    evidence: tuple[str, ...]
    state_matches_expected: bool

    @classmethod
    def from_dict(cls, raw: Any) -> "StepAssessment":
        obj = _require_exact_keys(
            raw,
            {"status", "reason_code", "evidence", "state_matches_expected"},
            "StepAssessment",
        )
        status = obj["status"]
        if status not in {"passed", "failed", "uncertain"}:
            raise ValueError("StepAssessment.status must be passed, failed, or uncertain")
        reason_code = _require_code(obj["reason_code"], "StepAssessment.reason_code")
        raw_ev = obj["evidence"]
        if not isinstance(raw_ev, list) or not (1 <= len(raw_ev) <= 8):
            raise ValueError("StepAssessment.evidence must be a list of 1..8 strings")
        evidence = tuple(_require_nonempty_str(item, "StepAssessment.evidence[]", max_len=240) for item in raw_ev)
        if not isinstance(obj["state_matches_expected"], bool):
            raise ValueError("StepAssessment.state_matches_expected must be a boolean")
        return cls(
            status=status,
            reason_code=reason_code,
            evidence=evidence,
            state_matches_expected=obj["state_matches_expected"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "evidence": list(self.evidence),
            "state_matches_expected": self.state_matches_expected,
        }


@dataclass(frozen=True)
class RecoveryDecision:
    """Output of Role 4 (recovery): proposed transition gated by controller FailureAnalyzer."""

    action: Literal["retry_step", "replan_subtask", "escalate", "stop"]
    reason_code: str
    suggested_tool_hint: str | None = None

    @classmethod
    def from_dict(cls, raw: Any) -> "RecoveryDecision":
        obj = _require_exact_keys(
            raw,
            {"action", "reason_code", "suggested_tool_hint"},
            "RecoveryDecision",
        )
        action = obj["action"]
        if action not in {"retry_step", "replan_subtask", "escalate", "stop"}:
            raise ValueError("RecoveryDecision.action must be retry_step, replan_subtask, escalate, or stop")
        reason_code = _require_code(obj["reason_code"], "RecoveryDecision.reason_code")
        hint_raw = obj["suggested_tool_hint"]
        if hint_raw is not None:
            hint = _require_nonempty_str(hint_raw, "RecoveryDecision.suggested_tool_hint", max_len=64)
        else:
            hint = None
        return cls(
            action=action,
            reason_code=reason_code,
            suggested_tool_hint=hint,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MissionAssessment:
    """Output of Role 5 (mission_verify): outer-loop assessment vs original user instruction."""

    decision: Literal["complete", "replan_task", "stop"]
    reason_code: str
    summary: str

    @classmethod
    def from_dict(cls, raw: Any) -> "MissionAssessment":
        obj = _require_exact_keys(
            raw,
            {"decision", "reason_code", "summary"},
            "MissionAssessment",
        )
        decision = obj["decision"]
        if decision not in {"complete", "replan_task", "stop"}:
            raise ValueError("MissionAssessment.decision must be complete, replan_task, or stop")
        reason_code = _require_code(obj["reason_code"], "MissionAssessment.reason_code")
        summary = _require_nonempty_str(obj["summary"], "MissionAssessment.summary", max_len=240)
        return cls(decision=decision, reason_code=reason_code, summary=summary)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubtaskAssessment:
    """Output of Role 6 (subtask_verify): inner-loop subtask completion vs continuation."""

    decision: Literal["complete", "continue", "escalate"]
    reason_code: str
    unmet_condition: str | None = None

    @classmethod
    def from_dict(cls, raw: Any) -> "SubtaskAssessment":
        obj = _require_exact_keys(
            raw,
            {"decision", "reason_code", "unmet_condition"},
            "SubtaskAssessment",
        )
        decision = obj["decision"]
        if decision not in {"complete", "continue", "escalate"}:
            raise ValueError("SubtaskAssessment.decision must be complete, continue, or escalate")
        reason_code = _require_code(obj["reason_code"], "SubtaskAssessment.reason_code")
        unmet_raw = obj["unmet_condition"]
        unmet = (
            _require_nonempty_str(unmet_raw, "SubtaskAssessment.unmet_condition", max_len=160)
            if unmet_raw is not None
            else None
        )
        return cls(decision=decision, reason_code=reason_code, unmet_condition=unmet)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RoleOutput = (
    TaskPlan
    | ToolPlan
    | StepAssessment
    | RecoveryDecision
    | MissionAssessment
    | SubtaskAssessment
)


@dataclass(frozen=True)
class WorkflowLimits:
    """Monotonic run-wide budgets for the nested two-loop six-role orchestrator."""

    max_actions: int = 10
    max_pick_attempts_per_goal: int = 2
    max_role_calls: int = 24
    max_format_repairs_per_call: int = 1
    max_tool_replans_per_subtask: int = 2
    max_task_replans: int = 1
    max_uncertain_rechecks: int = 1
    timeout_s: float = 180.0

    def __post_init__(self) -> None:
        for name, val in (
            ("max_actions", self.max_actions),
            ("max_pick_attempts_per_goal", self.max_pick_attempts_per_goal),
            ("max_role_calls", self.max_role_calls),
            ("max_format_repairs_per_call", self.max_format_repairs_per_call),
            ("max_tool_replans_per_subtask", self.max_tool_replans_per_subtask),
            ("max_task_replans", self.max_task_replans),
            ("max_uncertain_rechecks", self.max_uncertain_rechecks),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and > 0")


@dataclass(frozen=True)
class RoleRequest:
    """Read-only per-role context slice (no cross-role chat history)."""

    role: RoleName
    payload: dict[str, Any]
    frame: dict[str, Any] | None = None
    frame_camera: Literal["front", "wrist"] | None = None
    format_repair_error: str | None = None
    remaining_timeout_s: float | None = None
    remaining_role_calls: int | None = None


@dataclass(frozen=True)
class RoleResult:
    """Typed result returned by `RoleDecider.decide(role, context)`."""

    role: RoleName
    model: str
    parsed: RoleOutput
    latency_ms: float
    usage: dict[str, Any] | None = None
    format_repairs: int = 0
    attempts_made: int = 1
    raw_valid: bool = True
    frame_attached: bool = False
    frame_camera: str | None = None
    attempt_diagnostics: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model": self.model,
            "parsed": self.parsed.to_dict(),
            "latency_ms": self.latency_ms,
            "usage": self.usage,
            "format_repairs": self.format_repairs,
            "attempts_made": self.attempts_made,
            "raw_valid": self.raw_valid,
            "frame_attached": self.frame_attached,
            "frame_camera": self.frame_camera,
            "attempt_diagnostics": [dict(d) for d in self.attempt_diagnostics],
        }


@runtime_checkable
class RoleDecider(Protocol):
    """Unified interface for six-role VLM and deterministic decision backends."""

    mode: str

    def decide(self, role: RoleName, context: RoleRequest) -> RoleResult:
        ...


_ROLE_PARSERS: dict[RoleName, type[RoleOutput]] = {
    "decompose": TaskPlan,
    "tool_plan": ToolPlan,
    "step_verify": StepAssessment,
    "recovery": RecoveryDecision,
    "mission_verify": MissionAssessment,
    "subtask_verify": SubtaskAssessment,
}


def parse_role_output(role: RoleName, raw: Any) -> RoleOutput:
    """Strictly parse and validate a JSON dict according to the named role's contract."""
    parser_cls = _ROLE_PARSERS.get(role)
    if parser_cls is None:
        raise RoleValidationError(role, "UNKNOWN_ROLE", f"Unsupported role: {role!r}")
    try:
        return parser_cls.from_dict(raw)  # type: ignore[attr-defined]
    except ValueError as exc:
        raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", str(exc)) from exc
