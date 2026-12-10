"""Per-role model routing and single shared OpenAI-compatible VLM client (`decide(role, context)`)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Literal

from ..contracts import FrameUnavailableError, PlannerTransportError
from ..planners.vlm import (
    FrameMode,
    FrameProviderFn,
    TransportFn,
    _default_http_post,
    _extract_json_object,
    _host_of,
    describe_transport_error,
    resolve_profile_defaults,
)
from .contracts import (
    ALL_ROLES,
    RoleName,
    RoleRequest,
    RoleResult,
    RoleValidationError,
    classify_role_validation_failure,
    parse_role_output,
)
from .prompts import build_role_messages

AuthMode = Literal["bearer", "none"]
BeforeRequestFn = Callable[[RoleName, str], None]

_DEFAULT_ROLE_FRAME_MODES: dict[RoleName, FrameMode] = {
    "decompose": "none",
    "tool_plan": "none",
    "step_verify": "front",
    "recovery": "none",
    "mission_verify": "none",
    "subtask_verify": "none",
}


def _resolve_profile_defaults(
    profile: Literal["routerai", "mtr", "local_qwen"],
) -> tuple[str, str, str | None, AuthMode]:
    base_url, model, key = resolve_profile_defaults(profile)
    auth_mode: AuthMode = "none" if (profile == "local_qwen" and not key) else "bearer"
    return base_url, model, key, auth_mode


def _resolve_host_bound_route(
    *,
    role: RoleName,
    current: "RoleRoute",
    new_base_url: str,
    new_model: str,
    explicit_key: str | None,
    has_explicit_key: bool,
    explicit_auth_mode: AuthMode | None,
    frame_mode: FrameMode,
    timeout_s: float,
    temperature: float,
    max_tokens: int,
) -> "RoleRoute":
    """Prevent RouterAI credentials from leaking across host overrides without explicit key or auth_mode='none'."""
    host_changed = _host_of(new_base_url) != _host_of(current.base_url)
    target_auth: AuthMode = explicit_auth_mode or current.auth_mode

    if has_explicit_key:
        final_key = explicit_key or None
        if final_key is None and explicit_auth_mode is None:
            raise ValueError(f"role {role}: empty explicit key requires auth_mode='none'")
        if final_key is not None and explicit_auth_mode == "none":
            raise ValueError(f"role {role}: cannot combine explicit api_key with auth_mode='none'")
    elif host_changed:
        if target_auth == "none":
            final_key = None
        else:
            raise ValueError(
                f"role {role}: base_url host changed to {_host_of(new_base_url)!r}; "
                "provide an explicit key for this provider or set auth_mode='none'"
            )
    else:
        final_key = None if target_auth == "none" else current.api_key

    return RoleRoute(
        role=role,
        base_url=new_base_url.rstrip("/"),
        model=new_model,
        api_key=final_key,
        auth_mode=target_auth,
        frame_mode=frame_mode,
        timeout_s=timeout_s,
        temperature=temperature,
        max_tokens=max_tokens,
    )


@dataclass(frozen=True)
class RoleRoute:
    """Endpoint, model, auth policy, and visual-input route for one VLM role (redacts api_key in repr)."""

    role: RoleName
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    auth_mode: AuthMode = "bearer"
    frame_mode: FrameMode = "none"
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 384

    def __post_init__(self) -> None:
        if self.role not in ALL_ROLES:
            raise ValueError(f"unsupported role: {self.role!r}")
        if not self.base_url or not self.base_url.strip():
            raise ValueError(f"role {self.role}: base_url must be nonempty")
        _host_of(self.base_url)
        if not self.model or not self.model.strip():
            raise ValueError(f"role {self.role}: model must be nonempty")
        if self.auth_mode not in {"bearer", "none"}:
            raise ValueError(f"role {self.role}: unsupported auth_mode {self.auth_mode!r}")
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

    def with_override(
        self,
        role: RoleName,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        auth_mode: AuthMode | None = None,
        frame_mode: FrameMode | None = None,
        timeout_s: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> "RoleRoutingConfig":
        current = self.for_role(role)
        updated = dict(self.routes)
        updated[role] = _resolve_host_bound_route(
            role=role,
            current=current,
            new_base_url=base_url if base_url is not None else current.base_url,
            new_model=model if model is not None else current.model,
            explicit_key=api_key,
            has_explicit_key=(api_key is not None),
            explicit_auth_mode=auth_mode,
            frame_mode=frame_mode if frame_mode is not None else current.frame_mode,
            timeout_s=float(timeout_s if timeout_s is not None else current.timeout_s),
            temperature=float(temperature if temperature is not None else current.temperature),
            max_tokens=int(max_tokens if max_tokens is not None else current.max_tokens),
        )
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
        base_url, model, api_key, default_auth = _resolve_profile_defaults(profile)
        routes: dict[RoleName, RoleRoute] = {
            role: RoleRoute(
                role=role,
                base_url=base_url,
                model=model,
                api_key=api_key,
                auth_mode=default_auth,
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
                    has_explicit_key = False
                    explicit_key: str | None = None
                    if "api_key_env" in merged:
                        env_name = str(merged["api_key_env"]).strip()
                        if not env_name:
                            raise ValueError(f"role {role}: api_key_env must be nonempty")
                        has_explicit_key = True
                        explicit_key = os.getenv(env_name)
                        if not explicit_key and merged.get("auth_mode") != "none":
                            raise ValueError(f"role {role}: env var {env_name!r} is missing or empty")
                    explicit_auth: AuthMode | None = merged.get("auth_mode")
                    if merged.get("no_auth") is True and explicit_auth is None:
                        explicit_auth = "none"

                    routes[role] = _resolve_host_bound_route(
                        role=role,
                        current=routes[role],
                        new_base_url=str(merged.get("base_url", routes[role].base_url)),
                        new_model=str(merged.get("model", routes[role].model)),
                        explicit_key=explicit_key,
                        has_explicit_key=has_explicit_key,
                        explicit_auth_mode=explicit_auth,
                        frame_mode=merged.get("frame_mode", routes[role].frame_mode),
                        timeout_s=float(merged.get("timeout_s", routes[role].timeout_s)),
                        temperature=float(merged.get("temperature", routes[role].temperature)),
                        max_tokens=int(merged.get("max_tokens", routes[role].max_tokens)),
                    )

        # Apply highest-priority per-role env overrides: SO101_ROLE_<ROLE>_*
        for role in ALL_ROLES:
            prefix = f"SO101_ROLE_{role.upper()}_"
            r = routes[role]
            env_url = os.getenv(prefix + "BASE_URL")
            env_model = os.getenv(prefix + "MODEL")
            env_key = os.getenv(prefix + "API_KEY")
            env_auth = os.getenv(prefix + "AUTH_MODE")
            env_frame = os.getenv(prefix + "FRAME_MODE")
            env_timeout = os.getenv(prefix + "TIMEOUT_S")
            if any(v is not None for v in (env_url, env_model, env_key, env_auth, env_frame, env_timeout)):
                routes[role] = _resolve_host_bound_route(
                    role=role,
                    current=r,
                    new_base_url=env_url or r.base_url,
                    new_model=env_model or r.model,
                    explicit_key=env_key,
                    has_explicit_key=(env_key is not None),
                    explicit_auth_mode=env_auth,  # type: ignore[arg-type]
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
        before_request: BeforeRequestFn | None = None,
    ) -> None:
        self.routing = routing
        self._transport = transport or _default_http_post
        self._frame_provider = frame_provider
        self._max_format_repairs = max(0, int(max_format_repairs))
        self._before_request = before_request
        self.call_history: list[dict[str, Any]] = []

    def _headers(self, route: RoleRoute) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if route.auth_mode == "bearer" and route.api_key:
            headers["Authorization"] = f"Bearer {route.api_key}"
        return headers

    def decide(self, role: RoleName, context: RoleRequest) -> RoleResult:
        """Send stateless role request(s) obeying pre-request budget accounting and strict response guards."""
        if context.role != role:
            raise ValueError(f"Role mismatch: decide({role!r}) received context for {context.role!r}")
        route = self.routing.for_role(role)
        url = f"{route.base_url.rstrip('/')}/chat/completions"

        allowed_attempts = 1 + self._max_format_repairs
        if context.remaining_role_calls is not None:
            if context.remaining_role_calls <= 0:
                raise RoleValidationError(
                    role,
                    "ROLE_CALL_BUDGET_EXHAUSTED",
                    "remaining_role_calls exhausted before role request",
                )
            allowed_attempts = min(allowed_attempts, context.remaining_role_calls)

        req = context
        repairs = 0
        attempts_made = 0
        total_latency_ms = 0.0
        merged_usage: dict[str, Any] | None = None
        last_exc: Exception | None = None
        attempt_diagnostics: list[dict[str, Any]] = []
        start_mono = time.monotonic()

        for attempt in range(allowed_attempts):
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
                    raise PlannerTransportError("timeout_exceeded", "remaining_timeout_s exhausted before role call")
                req_timeout_s = max(0.001, min(route.timeout_s, rem))

            # Spend budget & record attempt BEFORE sending HTTP request so even failed/broken attempts count.
            if self._before_request is not None:
                self._before_request(role, route.model)
            attempts_made += 1
            attempt_entry: dict[str, Any] = {
                "role": role,
                "model": route.model,
                "attempt": attempt + 1,
                "frame_attached": frame_attached,
                "frame_camera": frame_camera,
                "status": "pending",
                "finish_reason": None,
                "error_code": None,
                "schema_field": None,
                "latency_ms": 0.0,
                "usage": None,
            }
            self.call_history.append(attempt_entry)

            t0 = time.monotonic()
            try:
                response = self._transport(url, payload, self._headers(route), req_timeout_s)
            except (urllib.error.URLError, TimeoutError, OSError, PlannerTransportError) as exc:
                attempt_entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
                attempt_entry["status"] = "transport_error"
                if isinstance(exc, PlannerTransportError):
                    attempt_entry["error_detail"] = str(exc)
                    raise
                detail = describe_transport_error(exc)
                attempt_entry["error_detail"] = detail
                raise PlannerTransportError("vlm_transport_error", detail) from exc

            attempt_ms = (time.monotonic() - t0) * 1000.0
            total_latency_ms += attempt_ms
            attempt_entry["latency_ms"] = round(attempt_ms, 2)

            if not isinstance(response, dict):
                attempt_entry["status"] = "invalid_transport_response"
                raise PlannerTransportError("vlm_transport_error", "non-object transport response")

            step_usage = response.get("usage") if isinstance(response.get("usage"), dict) else None
            attempt_entry["usage"] = dict(step_usage) if step_usage is not None else None
            merged_usage = _merge_usage(merged_usage, step_usage)

            finish_reason: str | None = None
            try:
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RoleValidationError(
                        role,
                        "INVALID_ROLE_OUTPUT",
                        "VLM response missing choices",
                        error_code="missing_choices",
                        schema_field="choices",
                    )
                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    raise RoleValidationError(
                        role,
                        "INVALID_ROLE_OUTPUT",
                        "VLM response choices[0] must be an object",
                        error_code="non_object_choice",
                        schema_field="choices[0]",
                    )
                raw_fr = first_choice.get("finish_reason")
                if isinstance(raw_fr, str) and raw_fr.strip():
                    finish_reason = raw_fr.strip()[:64]
                    attempt_entry["finish_reason"] = finish_reason
                msg = first_choice.get("message")
                if not isinstance(msg, dict):
                    raise RoleValidationError(
                        role,
                        "INVALID_ROLE_OUTPUT",
                        "VLM response choice.message must be an object",
                        error_code="invalid_message",
                        schema_field="choices[0].message",
                    )
                content = msg.get("content", "")
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if not isinstance(part, dict):
                            raise RoleValidationError(
                                role,
                                "INVALID_ROLE_OUTPUT",
                                "VLM content part must be an object",
                                error_code="invalid_content_part",
                                schema_field="choices[0].message.content",
                            )
                        if part.get("type") == "text":
                            txt = part.get("text")
                            if not isinstance(txt, str):
                                raise RoleValidationError(
                                    role,
                                    "INVALID_ROLE_OUTPUT",
                                    "VLM text content must be string",
                                    error_code="non_string_text_part",
                                    schema_field="choices[0].message.content.text",
                                )
                            text_parts.append(txt)
                    content = "".join(text_parts)
                if not isinstance(content, str) or not content.strip():
                    raise RoleValidationError(
                        role,
                        "INVALID_ROLE_OUTPUT",
                        "VLM response content is empty or non-string",
                        error_code="empty_content",
                        schema_field="choices[0].message.content",
                    )
                raw_obj = _extract_json_object(content)
                parsed = parse_role_output(role, raw_obj)
            except (ValueError, json.JSONDecodeError, RoleValidationError) as exc:
                last_exc = exc
                err_code, schema_field = classify_role_validation_failure(exc)
                attempt_entry["status"] = "invalid_output"
                attempt_entry["finish_reason"] = finish_reason
                attempt_entry["error_code"] = err_code
                attempt_entry["schema_field"] = schema_field
                attempt_diagnostics.append(
                    {
                        "attempt": attempt + 1,
                        "status": "invalid_output",
                        "finish_reason": finish_reason,
                        "error_code": err_code,
                        "schema_field": schema_field,
                    }
                )
                if attempt + 1 < allowed_attempts:
                    repairs += 1
                    req = replace(req, format_repair_error=str(exc))
                    continue
                raise RoleValidationError(
                    role,
                    "INVALID_ROLE_OUTPUT",
                    str(exc),
                    error_code=err_code,
                    schema_field=schema_field,
                    attempt_diagnostics=tuple(attempt_diagnostics),
                ) from exc

            attempt_entry["status"] = "ok"
            attempt_entry["finish_reason"] = finish_reason
            attempt_diagnostics.append(
                {
                    "attempt": attempt + 1,
                    "status": "ok",
                    "finish_reason": finish_reason,
                    "error_code": None,
                    "schema_field": None,
                }
            )
            return RoleResult(
                role=role,
                model=route.model,
                parsed=parsed,
                latency_ms=round(total_latency_ms, 2),
                usage=merged_usage,
                format_repairs=repairs,
                attempts_made=attempts_made,
                raw_valid=True,
                frame_attached=frame_attached,
                frame_camera=frame_camera,
                attempt_diagnostics=tuple(attempt_diagnostics),
            )

        assert last_exc is not None  # pragma: no cover
        raise RoleValidationError(role, "INVALID_ROLE_OUTPUT", str(last_exc))  # pragma: no cover
