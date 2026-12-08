"""Six-role VLM orchestrator contracts, routing, prompts, and offline deterministic deciders."""
from __future__ import annotations

from .contracts import (
    ALL_ROLES,
    MissionAssessment,
    PlannedToolStep,
    RecoveryDecision,
    RoleDecider,
    RoleName,
    RoleOutput,
    RoleRequest,
    RoleResult,
    RoleValidationError,
    StepAssessment,
    SubtaskAssessment,
    SubtaskSpec,
    TaskPlan,
    ToolPlan,
    WorkflowLimits,
    classify_role_validation_failure,
    parse_role_output,
)
from .deterministic import DeterministicRoleDecider
from .prompts import ROLE_SYSTEM_PROMPTS, build_role_messages
from .routing import RoleRoute, RoleRoutingConfig, VLMRoleClient

__all__ = [
    "ALL_ROLES",
    "DeterministicRoleDecider",
    "MissionAssessment",
    "PlannedToolStep",
    "ROLE_SYSTEM_PROMPTS",
    "RecoveryDecision",
    "RoleDecider",
    "RoleName",
    "RoleOutput",
    "RoleRequest",
    "RoleResult",
    "RoleRoute",
    "RoleRoutingConfig",
    "RoleValidationError",
    "StepAssessment",
    "SubtaskAssessment",
    "SubtaskSpec",
    "TaskPlan",
    "ToolPlan",
    "VLMRoleClient",
    "WorkflowLimits",
    "build_role_messages",
    "classify_role_validation_failure",
    "parse_role_output",
]
