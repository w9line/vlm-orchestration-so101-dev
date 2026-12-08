"""MuJoCo OracleBackend adapter implementing orchestrator.contracts.RobotPlugin."""
from __future__ import annotations

from typing import Any

from orchestrator.contracts import ErrorInfo, PINNED_ORACLE_BACKEND_SHA, ToolResult, ToolSpec


class OraclePluginAdapter:
    """Adapter around so101_oracle.OracleBackend pinned to SHA 234b140."""

    backend_sha: str = PINNED_ORACLE_BACKEND_SHA

    def __init__(self, *, seed: int = 0, scenario: str = "tabletop") -> None:
        from so101_oracle import OracleBackend

        self._backend = OracleBackend(seed=seed, scenario=scenario)
        self._closed = False

    def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec.from_dict(item) for item in self._backend.list_tools()]

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        raw_result = self._backend.invoke_tool(name, arguments)
        return ToolResult.from_dict(raw_result.to_dict())

    def admin_reset(self, *, seed: int | None = None, scenario: str = "tabletop") -> dict[str, Any]:
        """Administrative reset exposed only to experiment drivers, never to planners."""
        return self._backend.reset(seed=seed, scenario=scenario)

    def close(self) -> None:
        if not self._closed:
            self._backend.close()
            self._closed = True


class SyntheticFirstGraspFaultPlugin:
    """Test/experiment wrapper injecting one synthetic GRASP_FAILED on the first pick call.

    Mode name: `injected_adapter_fault`. This is an explicit synthetic interface fault
    used until a team-agreed physical fault injection protocol is finalized.
    """

    fault_source: str = "injected_adapter_fault"

    def __init__(self, inner: Any, *, fail_pick_call_number: int = 1) -> None:
        self._inner = inner
        self._fail_pick_call_number = fail_pick_call_number
        self._pick_calls = 0

    def list_tools(self) -> list[ToolSpec]:
        return self._inner.list_tools()

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name == "pick":
            self._pick_calls += 1
            if self._pick_calls == self._fail_pick_call_number:
                obs = self._inner.invoke_tool("observe", {})
                state_snap = obs.output if obs.success else None
                return ToolResult(
                    action_id=f"injected-fault-pick-{self._pick_calls}",
                    tool="pick",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    state_before=state_snap,
                    state_after=state_snap,
                    error=ErrorInfo(
                        code="GRASP_FAILED",
                        message="Synthetic first grasp failure (injected_adapter_fault)",
                        retryable=True,
                        details={
                            "fault_source": self.fault_source,
                            "synthetic_interface_fault": True,
                            "attempt": self._pick_calls,
                        },
                    ),
                )
        return self._inner.invoke_tool(name, arguments)

    def close(self) -> None:
        self._inner.close()


class SyntheticFirstPlaceObjectLostPlugin:
    """Wrapper physically releasing the held object on the first place call to simulate OBJECT_LOST."""

    fault_source: str = "injected_adapter_fault"

    def __init__(self, inner: Any, *, fail_place_call_number: int = 1) -> None:
        self._inner = inner
        self._fail_place_call_number = fail_place_call_number
        self._place_calls = 0

    def list_tools(self) -> list[ToolSpec]:
        return self._inner.list_tools()

    def invoke_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name == "place":
            self._place_calls += 1
            if self._place_calls == self._fail_place_call_number:
                obs_before = self._inner.invoke_tool("observe", {})
                before_snap = obs_before.output if obs_before.success else None
                # Physically release in MuJoCo so the cube settles back on the table and gripper is empty.
                self._inner.invoke_tool("release", {})
                obs_after = self._inner.invoke_tool("observe", {})
                after_snap = obs_after.output if obs_after.success else None
                return ToolResult(
                    action_id=f"injected-fault-place-lost-{self._place_calls}",
                    tool="place",
                    success=False,
                    status="failed",
                    duration_ms=0.0,
                    state_before=before_snap,
                    state_after=after_snap,
                    error=ErrorInfo(
                        code="OBJECT_LOST",
                        message="Synthetic object lost during transfer (injected_adapter_fault)",
                        retryable=False,
                        details={
                            "fault_source": self.fault_source,
                            "synthetic_interface_fault": True,
                            "attempt": self._place_calls,
                        },
                    ),
                )
        return self._inner.invoke_tool(name, arguments)

    def close(self) -> None:
        self._inner.close()
