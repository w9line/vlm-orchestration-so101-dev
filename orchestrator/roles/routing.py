"""Per-role model routing and single shared OpenAI-compatible VLM client (`decide(role, context)`)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from ..contracts import FrameUnavailableError, PlannerTransportError
from ..planners.vlm import (
    DEFAULT_LOCAL_QWEN_MODEL,
    DEFAULT_LOCAL_QWEN_URL,
    DEFAULT_ROUTERAI_MODEL,
    DEFAULT_ROUTERAI_URL,
    FrameMode,
    FrameProviderFn,
    TransportFn,
    _default_http_post,
    _extract_json_object,
)
from .contracts import (
    ALL_ROLES,
    RoleName,
    RoleRequest,
    RoleResult,
    RoleValidationError,
    parse_role_output,
)
from .prompts import build_role_messages

_DEFAULT_ROLE_FRAME_MODES: dict[RoleName, FrameMode] = {
    "decompose": "none",
    "tool_plan": "none",
    "step_verify": "front",
    "recovery": "none",
    "mission_verify": "none",
    "subtask_verify": "none",
}


def _resolve_profile_defaults(profile: Literal["routerai", "mtr", "local_qwen"]) -> tuple[str, str, str | None]:
    if profile == "local_qwen":
        return (
            (os.getenv("LOCAL_VLM_BASE_URL") or DEFAULT_LOCAL_QWEN_URL).rstrip("/"),
            os.getenv("LOCAL_VLM_MODEL") or DEFAULT_LOCAL_QWEN_MODEL,
            os.getenv("LOCAL_VLM_API_KEY"),
        )
    return (
        (os.getenv("MTR_BASE_URL") or os.getenv("ROUTERAI_BASE_URL") or DEFAULT_ROUTERAI_URL).rstrip("/"),
        os.getenv("MTR_MODEL") or os.getenv("ROUTERAI_MODEL") or DEFAULT_ROUTERAI_MODEL,
        os.getenv("MTR_API_KEY") or os.getenv("ROUTERAI_API_KEY"),
    )


@dataclass(frozen=True)
class RoleRoute:
    """Endpoint, model, and visual-input route configuration for a single VLM role."""

    role: RoleName
    base_url: str
    model: str
    api_key: str | None = None
    frame_mode: FrameMode = "none"
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 384

    def __post_init__(self) -> None:
        if self.role not in ALL_ROLES:
            raise ValueError(f"unsupported role: {self.role!r}")
        if not self.base_url or not self.base_url.strip():
            raise ValueError(f"role {self.role}: base_url must be nonempty")
        if not self.model or not self.model.strip():
            raise ValueError(f"role {self.role}: model must be nonempty")
        if self.frame_mode not in {"none", "front", "wrist"}:
            raise ValueError(f"role {self.role}: unsupported frame_mode {self.frame_mode!r}")
        if self.timeout_s <= 0:
            raise ValueError(f"role {self.role}: timeout_s must be > 0")
        if self.max_tokens <= 0:
            raise ValueError(f"role {self.role}: max_tokens must be > 0")


@dataclass(frozen=True)
class RoleRoutingConfig:
    """Independent per-role route table; all six roles default to Gemini 3.1 Flash-Lite."""

    routes: dict[RoleName, RoleRoute]

    def __post_init__(self) -> None:
        missing = [r for r in ALL_ROLES if r not in self.routes]
        if missing:
            raise ValueError(f"RoleRoutingConfig missing routes for roles: {missing}")

    def for_role(self, role: RoleName) -> RoleRoute:
        if role not in self.routes:
            raise ValueError(f"No route configured for role {role!r}")
        return self.routes[role]

    def with_override(self, role: RoleName, **kwargs: Any) -> "RoleRoutingConfig":
        updated = dict(self.routes)
        updated[role] = replace(self.routes[role], **kwargs)
        return RoleRoutingConfig(routes=updated)

    @classmethod
    def from_env(
        cls,
        *,
        profile: Literal["routerai", "mtr", "local_qwen"] = "routerai",
        config_path: str | Path | None = None,
        timeout_s: float = 60.0,
    ) -> "RoleRoutingConfig":
        """Build per-role routing from defaults, optional JSON file, and SO101_ROLE_<ROLE>_* env vars."""
        base_url, model, api_key = _resolve_profile_defaults(profile)
        routes: dict[RoleName, RoleRoute] = {
            role: RoleRoute(
                role=role,
                base_url=base_url,
                model=model,
                api_key=api_key,
                frame_mode=_DEFAULT_ROLE_FRAME_MODES[role],
                timeout_s=timeout_s,
            )
            for role in ALL_ROLES
        }

        if config_path is not None:
            raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Role config JSON must be an object")
            defaults = raw.get("defaults", {})
            if defaults and not isinstance(defaults, dict):
                raise ValueError("Role config defaults must be an object")
            roles_cfg = raw.get("roles", {})
            if roles_cfg and not isinstance(roles_cfg, dict):
                raise ValueError("Role config roles must be an object")

            for role in ALL_ROLES:
                merged = dict(defaults)
                specific = roles_cfg.get(role, {})
                if specific:
                    if not isinstance(specific, dict):
                        raise ValueError(f"Role config for {role} must be an object")
                    merged.update(specific)
                if merged:
                    resolved_key = routes[role].api_key
                    if isinstance(merged.get("api_key_env"), str) and merged["api_key_env"].strip():
                        resolved_key = os.getenv(merged["api_key_env"].strip())
                    routes[role] = RoleRoute(
                        role=role,
                        base_url=str(merged.get("base_url", routes[role].base_url)).rstrip("/"),
                        model=str(merged.get("model", routes[role].model)),
                        api_key=resolved_key,
                        frame_mode=merged.get("frame_mode", routes[role].frame_mode),
                        timeout_s=float(merged.get("timeout_s", routes[role].timeout_s)),
                        temperature=float(merged.get("temperature", routes[role].temperature)),
                        max_tokens=int(merged.get("max_tokens", routes[role].max_tokens)),
                    )

        # Apply highest-priority per-role env overrides: SO101_ROLE_<ROLE>_MODEL, etc.
        for role in ALL_ROLES:
            prefix = f"SO101_ROLE_{role.upper()}_"
            r = routes[role]
            env_url = os.getenv(prefix + "BASE_URL")
            env_model = os.getenv(prefix + "MODEL")
            env_key = os.getenv(prefix + "API_KEY")
            env_frame = os.getenv(prefix + "FRAME_MODE")
            env_timeout = os.getenv(prefix + "TIMEOUT_S")
            if any(v is not None for v in (env_url, env_model, env_key, env_frame, env_timeout)):
                routes[role] = RoleRoute(
                    role=role,
                    base_url=(env_url or r.base_url).rstrip("/"),
                    model=env_model or r.model,
                    api_key=env_key if env_key is not None else r.api_key,
                    frame_mode=(env_frame or r.frame_mode),  # type: ignore[arg-type]
                    timeout_s=float(env_timeout) if env_timeout is not None else r.timeout_s,
                    temperature=r.temperature,
                    max_tokens=r.max_tokens,
                )

        return cls(routes=routes)


def _merge_usage(acc: dict[str, Any] | None, current: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(current, dict):
        return acc
    if acc is None:
        return dict(current)
    merged = dict(acc)
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if isinstance(current.get(k), int):
            merged[k] = int(merged.get(k, 0)) + int(current[k])
    if isinstance(current.get("cost"), (int, float)):
        merged["cost"] = float(merged.get("cost", 0.0)) + float(current["cost"])
    return merged


class VLMRoleClient:
    """Single shared VLM client executing stateless requests across all six roles."""

    mode: str = "vlm_roles"

    def __init__(
        self,
        routing: RoleRoutingConfig,
        *,
        transport: TransportFn | None = None,
        frame_provider: FrameProviderFn | None = None,
        max_format_repairs: int = 1,
    ) -> None:
        self.routing = routing
        self._transport = transport or _default_http_post
        self._frame_provider = frame_provider
        self._max_format_repairs = max(0, int(max_format_repairs))
        self.call_history: list[dict[str, Any]] = []

    def _headers(self, route: RoleRoute) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if route.api_key:
            headers["Authorization"] = f"Bearer {route.api_key}"
        return headers

    def decide(self, role: RoleName, context: RoleRequest) -> RoleResult:
        """Send one stateless role request (plus bounded JSON format repair) and return RoleResult."""
        if context.role != role:
            raise ValueError(f"Role mismatch: decide({role!r}) received context for {context.role!r}")
        route = self.routing.for_role(role)
        url = f"{route.base_url.rstrip('/')}/chat/completions"

        req = context
        repairs = 0
        total_latency_ms = 0.0
        merged_usage: dict[str, Any] | None = None
        last_exc: Exception | None = None
        start_mono = time.monotonic()

        for attempt in range(1 + self._max_format_repairs):
            messages, frame_attached, frame_camera = build_role_messages(
                role,
                req,
                frame_mode=route.frame_mode,
                frame_provider=self._frame_provider,
            )
            payload: dict[str, Any] = {
                "model": route.model,
                "messages": messages,
                "temperature": route.temperature,
                "max_tokens": route.max_tokens,
            }
            req_timeout_s = route.timeout_s
            if req.remaining_timeout_s is not None:
                rem = float(req.remaining_timeout_s) - (time.monotonic() - start_mono)
                if rem <= 0:
                    raise PlannerTransportError("timeout_exceeded", "remaining_timeout_s exhausted before role retry")
                req_timeout_s = max(0.001, min(route.timeout_s, rem))

            t0 = time.monotonic()
            try:
                response = self._transport(url, payload, self._headers(route), req_timeout_s)
            except (urllib.error.URLError, TimeoutError, OSError, PlannerTransportError) as exc:
                if isinstance(exc, PlannerTransportError):
                    raise
                raise PlannerTransportError("vlm_transport_error", f"{type(exc).__name__}") from exc
            total_latency_ms += (time.monotonic() - t0) * 1000.0

            if not isinstance(response, dict):
                raise PlannerTransportError("vlm_transport_error", "non-object transport response")
            merged_usage = _merge_usage(merged_usage, response.get("usage"))

            try:
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", "VLM response missing choices")
                content = choices[0].get("message", {}).get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", "VLM response content is empty")
                raw_obj = _extract_json_object(content)
                parsed = parse_role_output(role, raw_obj)
            except (ValueError, json.JSONDecodeError, RoleValidationError) as exc:
                last_exc = exc
                if attempt < self._max_format_repairs:
                    repairs += 1
                    req = replace(req, format_repair_error=str(exc))
                    continue
                if isinstance(exc, RoleValidationError):
                    raise
                raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", str(exc)) from exc

            result = RoleResult(
                role=role,
                model=route.model,
                parsed=parsed,
                latency_ms=round(total_latency_ms, 2),
                usage=merged_usage,
                format_repairs=repairs,
                raw_valid=True,
                frame_attached=frame_attached,
                frame_camera=frame_camera,
            )
            self.call_history.append(
                {
                    "role": role,
                    "model": route.model,
                    "latency_ms": result.latency_ms,
                    "format_repairs": repairs,
                    "frame_attached": frame_attached,
                    "frame_camera": frame_camera,
                    "usage": merged_usage,
                }
            )
            return result

        assert last_exc is not None  # pragma: no cover
        raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", str(last_exc))  # pragma: no cover
