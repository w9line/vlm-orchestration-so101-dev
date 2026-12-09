"""OpenAI-compatible Chat Completions VLM planner (RouterAI Gemini 3.1 Flash-Lite / local Qwen fallback)."""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Literal
from urllib.parse import urlparse

from ..contracts import Decision, FrameUnavailableError, PlannerTransportError, StepContext

DEFAULT_ROUTERAI_URL = "https://routerai.ru/api/v1"
DEFAULT_ROUTERAI_MODEL = "google/gemini-3.1-flash-lite"
DEFAULT_MTR_MODEL = DEFAULT_ROUTERAI_MODEL
DEFAULT_LOCAL_QWEN_URL = "http://127.0.0.1:8080/v1"
DEFAULT_LOCAL_QWEN_MODEL = "qwen4-35b-a3b-uncensored"

FrameMode = Literal["none", "front", "wrist"]
TransportFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]
FrameProviderFn = Callable[[str], dict[str, Any] | None]


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)


def encode_rgb8_base64_to_png_bytes(
    rgb_b64: str,
    width: int,
    height: int,
    *,
    compress_level: int = 6,
) -> bytes:
    """Convert uncompressed rgb8/base64 frame from OracleBackend into raw PNG bytes (stdlib only)."""
    if any(type(size) is not int or not 1 <= size <= 0x7FFFFFFF for size in (width, height)):
        raise ValueError("Invalid PNG dimensions")
    raw_rgb = base64.b64decode(rgb_b64, validate=True)
    expected = width * height * 3
    if len(raw_rgb) != expected:
        raise ValueError(f"rgb8 buffer length {len(raw_rgb)} does not match {width}x{height}x3={expected}")

    stride = width * 3
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)  # PNG filter type 0 (None)
        start = y * stride
        scanlines.extend(raw_rgb[start : start + stride])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    idat = zlib.compress(bytes(scanlines), level=compress_level)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_rgb8_base64_to_png_data_url(rgb_b64: str, width: int, height: int) -> str:
    """Convert uncompressed rgb8/base64 frame from OracleBackend into a PNG data URL (stdlib only)."""
    png_bytes = encode_rgb8_base64_to_png_bytes(rgb_b64, width, height)
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


_KEY_REDACT_RE = re.compile(r"sk-[A-Za-z0-9_-]{6,}")


def describe_transport_error(exc: Exception) -> str:
    """Build a concise, secret-redacted diagnostic string for transport/HTTP failures."""
    if isinstance(exc, urllib.error.HTTPError):
        detail = ""
        try:
            raw = exc.read(512)
            if isinstance(raw, bytes) and raw:
                text = raw.decode("utf-8", errors="replace").strip()
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        err_obj = parsed.get("error")
                        if isinstance(err_obj, dict) and err_obj.get("message"):
                            detail = str(err_obj["message"]).strip()
                        elif parsed.get("message"):
                            detail = str(parsed["message"]).strip()
                        elif parsed.get("detail"):
                            detail = str(parsed["detail"]).strip()
                except Exception:  # noqa: BLE001
                    detail = text
        except Exception:  # noqa: BLE001
            detail = ""
        detail = _KEY_REDACT_RE.sub("sk-***", " ".join(detail.split()))[:160]
        reason = _KEY_REDACT_RE.sub("sk-***", str(getattr(exc, "reason", "") or "").strip())[:60]
        base = f"HTTP {exc.code}" + (f" {reason}" if reason else "")
        return f"{base}: {detail}" if detail else base
    raw_msg = _KEY_REDACT_RE.sub("sk-***", " ".join(str(exc).split()))[:160]
    return f"{type(exc).__name__}: {raw_msg}" if raw_msg else type(exc).__name__


def _default_http_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    last_exc: Exception | None = None
    for attempt in range(3):
        rem = deadline - time.monotonic()
        if rem <= 0.5:
            if last_exc is not None:
                raise last_exc
            raise TimeoutError("HTTP request deadline exceeded before connect")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=min(float(timeout_s), rem)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= 2:
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt >= 2:
                raise
        backoff = 0.4 * (attempt + 1)
        if deadline - time.monotonic() <= backoff + 0.5:
            raise last_exc
        time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def _default_http_get(url: str, headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _compact_state_for_prompt(observation: dict[str, Any]) -> dict[str, Any]:
    objects = []
    for obj in observation.get("objects", ()):
        if isinstance(obj, dict):
            objects.append(
                {
                    "id": obj.get("id"),
                    "color": obj.get("color"),
                    "kind": obj.get("kind"),
                    "region": obj.get("region"),
                    "held": obj.get("held"),
                    "stable": obj.get("stable"),
                }
            )
    return {
        "sim_time_s": observation.get("sim_time_s"),
        "gripper": observation.get("gripper"),
        "held_object_id": observation.get("held_object_id"),
        "objects": objects,
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response must be a JSON object")
    return parsed


def _host_of(url: str) -> str:
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"invalid URL: {url!r}")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def resolve_profile_defaults(
    profile: Literal["routerai", "mtr", "local_qwen"],
) -> tuple[str, str, str | None]:
    """Resolve (base_url, model, api_key) without mixing URL and API key across MTR and RouterAI."""
    if profile == "local_qwen":
        return (
            (os.getenv("LOCAL_VLM_BASE_URL") or DEFAULT_LOCAL_QWEN_URL).strip().rstrip("/"),
            (os.getenv("LOCAL_VLM_MODEL") or DEFAULT_LOCAL_QWEN_MODEL).strip(),
            os.getenv("LOCAL_VLM_API_KEY") or None,
        )

    r_url = (os.getenv("ROUTERAI_BASE_URL") or "").strip() or None
    r_model = (os.getenv("ROUTERAI_MODEL") or "").strip() or None
    r_key = (os.getenv("ROUTERAI_API_KEY") or "").strip() or None
    m_url = (os.getenv("MTR_BASE_URL") or "").strip() or None
    m_model = (os.getenv("MTR_MODEL") or "").strip() or None
    m_key = (os.getenv("MTR_API_KEY") or "").strip() or None

    if profile == "mtr":
        if m_url and not m_key and r_key:
            raise ValueError(
                "Mixed MTR_BASE_URL and ROUTERAI_API_KEY in profile='mtr'; set MTR_API_KEY explicitly"
            )
        return (
            (m_url or DEFAULT_ROUTERAI_URL).rstrip("/"),
            m_model or DEFAULT_ROUTERAI_MODEL,
            m_key,
        )

    if profile == "routerai":
        if m_url and not r_url and r_key and not m_key:
            raise ValueError(
                "Mixed MTR_BASE_URL and ROUTERAI_API_KEY; set MTR_API_KEY or ROUTERAI_BASE_URL explicitly"
            )
        if r_url and not r_key and m_key and not m_url:
            raise ValueError(
                "Mixed ROUTERAI_BASE_URL and MTR_API_KEY; set ROUTERAI_API_KEY or MTR_BASE_URL explicitly"
            )
        if r_url is not None or r_model is not None or r_key is not None:
            return (
                (r_url or DEFAULT_ROUTERAI_URL).rstrip("/"),
                r_model or DEFAULT_ROUTERAI_MODEL,
                r_key,
            )
        return (
            (m_url or DEFAULT_ROUTERAI_URL).rstrip("/"),
            m_model or DEFAULT_ROUTERAI_MODEL,
            m_key,
        )

    raise ValueError(f"unsupported VLM profile: {profile!r}")


@dataclass(frozen=True)
class VLMConfig:
    """Configuration for OpenAI-compatible VLM Chat Completions client (hides api_key in repr)."""

    base_url: str
    model: str = DEFAULT_MTR_MODEL
    api_key: str | None = field(default=None, repr=False)
    auth_mode: Literal["bearer", "none"] = "bearer"
    frame_mode: FrameMode = "none"
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 256

    def __post_init__(self) -> None:
        if not self.base_url or not self.base_url.strip():
            raise ValueError("VLM base_url must be nonempty")
        _host_of(self.base_url)
        if not self.model or not self.model.strip():
            raise ValueError("VLM model must be nonempty")
        if self.auth_mode not in {"bearer", "none"}:
            raise ValueError(f"unsupported auth_mode: {self.auth_mode!r}")
        if self.api_key and self.auth_mode == "none":
            raise ValueError("cannot combine nonempty api_key with auth_mode='none'")
        if self.frame_mode not in {"none", "front", "wrist"}:
            raise ValueError(f"unsupported frame_mode: {self.frame_mode!r}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

    @classmethod
    def from_env(
        cls,
        *,
        profile: Literal["routerai", "mtr", "local_qwen"] = "routerai",
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        auth_mode: Literal["bearer", "none"] | None = None,
        frame_mode: FrameMode = "none",
        timeout_s: float = 60.0,
    ) -> "VLMConfig":
        resolved_url, resolved_model, resolved_key = resolve_profile_defaults(profile)
        target_url = (base_url or resolved_url).strip().rstrip("/")
        host_changed = base_url is not None and _host_of(target_url) != _host_of(resolved_url)
        final_auth: Literal["bearer", "none"] = auth_mode or (
            "none" if (profile == "local_qwen" and not resolved_key and not host_changed) else "bearer"
        )

        if api_key is not None:
            final_key = api_key or None
            if final_key is None and auth_mode is None:
                raise ValueError("empty explicit api_key requires auth_mode='none'")
        elif host_changed:
            if final_auth == "none":
                final_key = None
            else:
                raise ValueError(
                    f"base_url host changed to {_host_of(target_url)!r}; "
                    "provide an explicit api_key or set auth_mode='none'"
                )
        else:
            final_key = None if final_auth == "none" else resolved_key

        return cls(
            base_url=target_url,
            model=model or resolved_model,
            api_key=final_key,
            auth_mode=final_auth,
            frame_mode=frame_mode,
            timeout_s=timeout_s,
        )


SYSTEM_PROMPT = (
    "You are the manipulation planner for a robotic arm (SO-101). "
    "Return EXACTLY ONE JSON object with no extra text. "
    "Allowed formats:\n"
    '1) {"type":"tool_call","tool":"<tool_name>","arguments":{...}}\n'
    '2) {"type":"stop","reason":"<short_snake_case_reason>"}\n'
    "Rules:\n"
    "- Choose ONLY one tool from allowed_tools and match its JSON Schema strictly (no extra keys).\n"
    "- Use ONLY object IDs present in scene_state.objects and matching goal_predicate.\n"
    "- Follow active_plan and failure_analysis when recovering from a step failure.\n"
    "- Never call pick when held_object_id is already set.\n"
    "- If holding the target object, call place. If holding a DIFFERENT object and release is in allowed_tools, call release first.\n"
    "- If the goal is ambiguous, target is missing, or state is incompatible, return type='stop'.\n"
    "- Goal verification is performed externally by the orchestrator; do not invent verify/observe calls."
)


class VLMPlanner:
    """Sequential OpenAI-compatible Chat Completions planner implementing Planner protocol."""

    mode: str = "vlm"

    def __init__(
        self,
        config: VLMConfig,
        *,
        transport: TransportFn | None = None,
        frame_provider: FrameProviderFn | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or _default_http_post
        self._frame_provider = frame_provider
        self.usage_history: list[dict[str, Any]] = []
        self.call_history: list[dict[str, Any]] = []
        self.request_count: int = 0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.auth_mode == "bearer" and self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def check_models(self) -> dict[str, Any]:
        """Query GET {base_url}/models sequentially to check endpoint reachability."""
        url = f"{self.config.base_url.rstrip('/')}/models"
        return _default_http_get(url, self._headers(), self.config.timeout_s)

    def build_messages(self, context: StepContext) -> list[dict[str, Any]]:
        """Build Chat Completions messages with goal text, active plan, failure diagnosis, and live state."""
        user_payload: dict[str, Any] = {
            "goal_instruction": context.instruction,
            "goal_predicate": context.goal.predicate,
            "obs_seq": context.obs_seq,
            "scene_state": _compact_state_for_prompt(context.observation),
            "active_plan": context.plan.to_dict() if context.plan is not None else None,
            "last_step": context.last_step,
            "failure_analysis": context.failure_analysis.to_dict() if context.failure_analysis is not None else None,
            "budgets": {
                "step_index": context.step_index,
                "remaining_actions": context.remaining_actions,
                "remaining_pick_attempts": context.remaining_pick_attempts,
            },
            "allowed_tools": [spec.to_dict() for spec in context.allowed_tools],
        }
        if context.format_repair_error:
            user_payload["format_repair_error"] = context.format_repair_error

        text_block = json.dumps(user_payload, ensure_ascii=False)

        if self.config.frame_mode != "none":
            if self._frame_provider is None:
                raise FrameUnavailableError(self.config.frame_mode)
            frame = self._frame_provider(self.config.frame_mode)
            if not isinstance(frame, dict) or frame.get("encoding") != "rgb8/base64":
                raise FrameUnavailableError(self.config.frame_mode)
            try:
                data_url = encode_rgb8_base64_to_png_data_url(
                    rgb_b64=frame["data_base64"],
                    width=int(frame["width"]),
                    height=int(frame["height"]),
                )
            except Exception as exc:  # noqa: BLE001
                raise FrameUnavailableError(self.config.frame_mode) from exc
            return [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_block},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ]

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text_block},
        ]

    def choose(self, context: StepContext) -> Decision:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        messages = self.build_messages(context)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        req_timeout_s = self.config.timeout_s
        if context.remaining_timeout_s is not None:
            req_timeout_s = max(0.001, min(self.config.timeout_s, float(context.remaining_timeout_s)))

        self.request_count += 1
        attempt_entry: dict[str, Any] = {
            "model": self.config.model,
            "step_index": context.step_index,
            "is_repair": bool(context.format_repair_error),
            "frame_attached": self.config.frame_mode != "none",
            "status": "pending",
            "latency_ms": 0.0,
            "usage": None,
        }
        self.call_history.append(attempt_entry)
        t0 = time.monotonic()
        try:
            response = self._transport(url, payload, self._headers(), req_timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError, PlannerTransportError) as exc:
            attempt_entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            attempt_entry["status"] = "transport_error"
            if isinstance(exc, PlannerTransportError):
                attempt_entry["error_detail"] = str(exc)
                raise
            detail = describe_transport_error(exc)
            attempt_entry["error_detail"] = detail
            raise PlannerTransportError("vlm_transport_error", detail) from exc
        attempt_entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        if not isinstance(response, dict):
            attempt_entry["status"] = "invalid_transport_response"
            raise PlannerTransportError("vlm_transport_error", "non-object transport response")
        if isinstance(response.get("usage"), dict):
            usage_copy = dict(response["usage"])
            self.usage_history.append(usage_copy)
            attempt_entry["usage"] = usage_copy
        try:
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("VLM response missing choices")
            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise ValueError("VLM response choices[0] must be an object")
            msg = first_choice.get("message")
            if not isinstance(msg, dict):
                raise ValueError("VLM response message must be an object")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError("VLM response content is empty")
            raw_decision = _extract_json_object(content)
            decision = Decision.from_dict(raw_decision)
        except Exception:
            attempt_entry["status"] = "invalid_output"
            raise
        attempt_entry["status"] = "ok"
        return decision
