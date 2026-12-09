"""Open-tool VLM agent loop for arbitrary RobotPlugin capabilities (e.g. `so101_ArUco-tools`)."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from ._step_executor import safe_trace_value, sanitize_code, write_trace
from .contracts import (
    FinalReport,
    PlannerTransportError,
    RobotPlugin,
    RunResult,
    ToolCall,
    ToolSpec,
    ToolValidationError,
    validate_tool_call,
)
from .planners.vlm import (
    TransportFn,
    VLMConfig,
    _default_http_post,
    _extract_json_object,
    describe_transport_error,
    encode_rgb8_base64_to_png_data_url,
)

OPEN_TOOL_SYSTEM_PROMPT = (
    "You are an autonomous VLM step planner for the SO-101 tabletop robotic arm.\n"
    "You have direct access to the robot's declared tool catalog (`allowed_tools`).\n"
    "The user's mission has already been decomposed into ordered subtasks. Focus ONLY on `active_subtask`.\n"
    "Return EXACTLY ONE JSON object per turn with NO extra text:\n"
    '1) {"type":"tool_call","tool":"<name>","arguments":{...},"rationale":"<short reason>"}\n'
    '2) {"type":"finish","success":true|false,"reason":"<snake_case>","summary":"<short explanation>"}\n'
    "Rules:\n"
    "- Use ONLY tools from `allowed_tools` and match each tool's JSON Schema strictly (types, enums, min/max bounds, no extra keys).\n"
    "- If `scene_state.calibrated` is false and `calibrate` is in `allowed_tools`, call `calibrate` first before any motion.\n"
    "- Inspect `active_subtask`, `scene_state`, `recent_steps`, and any attached camera image BEFORE deciding every step.\n"
    "- If a tool fails with a retryable or physical error (e.g. GRASP_FAILED), re-observe or adjust strategy (`pick`, `move_to`, `move_small`, `grip`, `set_gripper`, `release`) within remaining budgets.\n"
    "- If `pick`, `place`, or `calibrate` fails with `TARGET_UNREACHABLE` or `LOCALIZATION_FAILED` (the arm may be twisted in IK or blocking the ArUco board), call `home` FIRST to return to a clean posture before retrying; if `TARGET_UNREACHABLE` persists after `home`, stop honestly with `finish(success=false, reason=\"target_unreachable\")` instead of looping.\n"
    "- For table-zone transfers (`left`/`center`/`right`), prefer `place_left`, `place_center`, or `place_right` over arbitrary `place_in_sector` coordinates.\n"
    "- For stacking (`kind=\"stack\"`), pick `object_id` and place it onto `support_id` via `stack_cube` or `place(target_id=support_id)`.\n"
    "- Return `finish` with `success: true` ONLY after `active_subtask` has actually succeeded; the orchestrator always runs an independent RGB verification check on fresh state before accepting success. Otherwise return `finish` with `success: false` if infeasible."
)

TASK_DECOMPOSE_SYSTEM_PROMPT = (
    "You are Role 1 (task_decompose) of the SO-101 tabletop robotic arm orchestrator.\n"
    "Your job is to decompose ANY Russian or English user instruction into an ordered list of verifiable tabletop subtasks.\n"
    "Available cubes on the table: red, green, blue, yellow.\n"
    "Available verifiable subtask kinds:\n"
    '- "box": put a specific cube (`object_id`) into the green box/bin/container (`destination="box"`, `support_id=null`).\n'
    '- "zone": move/place a specific cube (`object_id`) into a table zone (`destination="left"|"center"|"right"`, `support_id=null`).\n'
    '- "stack": place one specific cube (`object_id`) on top of another cube (`support_id`, `destination=null`).\n'
    "Rules:\n"
    '- If the instruction forbids or negates touching/moving cubes (e.g. "не трогай", "запрещаю", "оставь кубик в покое", "do not move", "leave every cube alone"), return status="negated" with subtasks=[].\n'
    '- If the instruction is ambiguous about which cube to move or where to put it (e.g. "положи кубик рядом с жёлтым кубиком" without specifying which cube), return status="ambiguous" with subtasks=[].\n'
    '- If the instruction requests an unsupported free-form motion without a box/zone/stack goal (e.g. "подними руку", "помаши"), return status="unsupported" with subtasks=[].\n'
    "- If the instruction contains 1 to 6 clear sequential tasks (connected by 'и', 'а потом', 'затем', commas, 'and', 'then', etc.), decompose ALL of them in exact user order into `subtasks` (s1, s2, ...) and return status=\"ok\".\n"
    "- NEVER drop later subtasks. NEVER substitute a different cube color than requested.\n"
    "Return EXACTLY ONE JSON object with NO extra text:\n"
    '{"status":"ok"|"negated"|"ambiguous"|"unsupported","subtasks":[{"subtask_id":"s1","kind":"box"|"zone"|"stack","object_id":"red"|"green"|"blue"|"yellow","destination":"box"|"left"|"center"|"right"|null,"support_id":"red"|"green"|"blue"|"yellow"|null,"description":"<short description>"}],"reason":"<short explanation>"}'
)

_CUBE_IDS = frozenset({"red", "green", "blue", "yellow"})
_ZONE_IDS = frozenset({"left", "center", "right"})

_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don['’]t|never|avoid|refuse\s+to|forbid[a-z]*|prohibit[a-z]*)\b"
    r"|\bnot\s+(?:put|place|move|pick|touch|grab|drop|lift|transfer|stack)\b"
    r"|\b(?:запрещ[а-я]*|нельзя|не\s+смей(?:те)?|воздерж[а-я]*)\b"
    r"|\bне\s+(?:надо|нужно|следует|клади(?:те)?|ставь(?:те)?|переноси(?:те)?|перемещай(?:те)?|трогай(?:те)?|бери(?:те)?|двигай(?:те)?|убирай(?:те)?|помещай(?:те)?|поднимай(?:те)?|хватай(?:те)?)\b"
    r"|\bничего\s+не\b"
    r")",
    flags=re.IGNORECASE,
)


def has_negated_instruction(instruction: str) -> bool:
    """Fast safety guard for explicit prohibitions/negations before any VLM call or motion."""
    return bool(_NEGATION_RE.search(str(instruction or "").strip()))


def _parse_decompose_json(raw: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate Role 1 (task_decompose) JSON output with zero silent rewriting."""
    if not isinstance(raw, dict):
        raise ValueError("task_decompose output must be a JSON object")
    expected_top = {"status", "subtasks", "reason"}
    if set(raw.keys()) != expected_top:
        raise ValueError(f"task_decompose keys must match {sorted(expected_top)}, got {sorted(raw.keys())}")
    status = raw.get("status")
    if not isinstance(status, str) or status not in {"ok", "negated", "ambiguous", "unsupported"}:
        raise ValueError(f"Unsupported task_decompose.status: {status!r}")
    raw_reason = raw.get("reason")
    if not isinstance(raw_reason, str):
        raise ValueError(f"Invalid task_decompose.reason: expected str, got {type(raw_reason).__name__}")
    reason = raw_reason.strip()[:200]
    raw_subtasks = raw.get("subtasks")
    if not isinstance(raw_subtasks, list):
        raise ValueError("task_decompose.subtasks must be a list")

    if status != "ok":
        if len(raw_subtasks) != 0:
            raise ValueError(f"task_decompose.status={status!r} requires subtasks=[]")
        return {"status": status, "subtasks": [], "reason": reason}

    if not (1 <= len(raw_subtasks) <= 6):
        raise ValueError(f"task_decompose.status='ok' requires 1..6 subtasks, got {len(raw_subtasks)}")

    expected_st_keys = {"subtask_id", "kind", "object_id", "destination", "support_id", "description"}
    parsed_subtasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_subtasks):
        if not isinstance(item, dict):
            raise ValueError(f"subtasks[{idx}] must be a JSON object")
        if set(item.keys()) != expected_st_keys:
            raise ValueError(
                f"subtasks[{idx}] keys must match {sorted(expected_st_keys)}, got {sorted(item.keys())}"
            )
        sid = item.get("subtask_id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"subtasks[{idx}].subtask_id must be a non-empty string")
        sid = sid.strip()[:24]
        if sid in seen_ids:
            raise ValueError(f"Duplicate subtask_id: {sid!r}")
        seen_ids.add(sid)

        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in {"box", "zone", "stack"}:
            raise ValueError(f"subtasks[{idx}].kind invalid: {kind!r}")
        obj = item.get("object_id")
        dest = item.get("destination")
        sup = item.get("support_id")
        desc = item.get("description")
        if not isinstance(desc, str):
            raise ValueError(f"subtasks[{idx}].description must be a string")
        if not isinstance(obj, str) or obj not in _CUBE_IDS:
            raise ValueError(f"subtasks[{idx}].object_id invalid: {obj!r}")
        if dest is not None and (not isinstance(dest, str) or dest not in (_ZONE_IDS | {"box"})):
            raise ValueError(f"subtasks[{idx}].destination invalid: {dest!r}")
        if sup is not None and (not isinstance(sup, str) or sup not in _CUBE_IDS):
            raise ValueError(f"subtasks[{idx}].support_id invalid: {sup!r}")

        if kind == "box":
            if dest != "box" or sup is not None:
                raise ValueError(f"subtasks[{idx}] kind='box' requires destination='box' and support_id=null")
        elif kind == "zone":
            if dest not in _ZONE_IDS or sup is not None:
                raise ValueError(f"subtasks[{idx}] kind='zone' requires destination in left/center/right and support_id=null")
        elif kind == "stack":
            if sup is None or sup == obj or dest is not None:
                raise ValueError(f"subtasks[{idx}] kind='stack' requires distinct support_id and destination=null")

        parsed_subtasks.append(
            {
                "subtask_id": sid,
                "kind": kind,
                "object_id": obj,
                "destination": dest,
                "support_id": sup,
                "description": desc.strip()[:160],
            }
        )

    return {"status": "ok", "subtasks": parsed_subtasks, "reason": reason}


def _subtask_to_goal_pair(st: dict[str, Any]) -> tuple[str, str]:
    obj = str(st["object_id"])
    if st["kind"] == "box":
        return obj, "box"
    if st["kind"] == "zone":
        return obj, str(st["destination"])
    return obj, f"stack:{st['support_id']}"


def _verify_open_tool_finish(
    *,
    instruction: str,
    plugin: RobotPlugin,
    allowed_map: dict[str, ToolSpec],
    actions_executed: int,
    fresh_obs: dict[str, Any] | None,
    goal_override: tuple[str | None, str | None] | None = None,
    goals_override: list[tuple[str, str]] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Independently verify a model's `finish(success=true)` claim on fresh simulator state."""
    if goals_override is not None and len(goals_override) >= 2:
        if actions_executed < len(goals_override):
            return (
                False,
                "unverified_finish",
                {
                    "status": "unverified",
                    "goal_satisfied": False,
                    "model_claimed_success": True,
                    "source": "multi_verifier",
                    "expected_goals": [{"object": o, "destination": d} for o, d in goals_override],
                    "detail": f"Выполнено действий ({actions_executed}) меньше числа подзадач ({len(goals_override)}).",
                },
            )
        sub_results: list[dict[str, Any]] = []
        all_ok = True
        first_fail_detail = ""
        for obj_i, dest_i in goals_override:
            ok_i, _, info_i = _verify_open_tool_finish(
                instruction=instruction,
                plugin=plugin,
                allowed_map=allowed_map,
                actions_executed=actions_executed,
                fresh_obs=fresh_obs,
                goal_override=(obj_i, dest_i),
            )
            sub_results.append(info_i)
            if not ok_i:
                all_ok = False
                if not first_fail_detail:
                    first_fail_detail = f"{obj_i}→{dest_i}: {info_i.get('detail', 'unverified')}"
        if all_ok:
            return (
                True,
                "goal_satisfied",
                {
                    "status": "satisfied",
                    "goal_satisfied": True,
                    "model_claimed_success": True,
                    "source": "multi_verifier",
                    "expected_goals": [{"object": o, "destination": d} for o, d in goals_override],
                    "subtask_verifications": sub_results,
                    "detail": f"Все {len(goals_override)} подзадачи независимо подтверждены.",
                },
            )
        return (
            False,
            "unverified_finish",
            {
                "status": "unverified",
                "goal_satisfied": False,
                "model_claimed_success": True,
                "source": "multi_verifier",
                "expected_goals": [{"object": o, "destination": d} for o, d in goals_override],
                "subtask_verifications": sub_results,
                "detail": f"Не все подзадачи подтверждены ({first_fail_detail}).",
            },
        )

    expected_obj, expected_dest = (
        goals_override[0]
        if (goals_override is not None and len(goals_override) == 1)
        else (goal_override if goal_override is not None else (None, None))
    )
    if actions_executed <= 0:
        return (
            False,
            "unverified_finish",
            {
                "status": "unverified",
                "goal_satisfied": False,
                "model_claimed_success": True,
                "source": "independent_verifier",
                "expected_object": expected_obj,
                "destination": expected_dest,
                "detail": "Ни одно действие робота не выполнялось; заявление модели не подтверждено.",
            },
        )

    obs_available = isinstance(fresh_obs, dict)
    has_held_field = obs_available and ("held_object_id" in fresh_obs)
    has_release_field = obs_available and ("gripper_released" in fresh_obs)
    gripper_release_ok = has_release_field and (fresh_obs["gripper_released"] is True)
    held_clear = has_held_field and (fresh_obs["held_object_id"] is None) and gripper_release_ok

    def _obs_error_detail() -> str | None:
        if not obs_available:
            return "Свежее наблюдение (observe) недоступно; итог не подтверждён."
        if not has_held_field:
            return "В свежем наблюдении (observe) отсутствует поле held_object_id; итог не подтверждён."
        if not has_release_field:
            return "В свежем наблюдении (observe) отсутствует поле gripper_released; итог не подтверждён."
        if not gripper_release_ok or fresh_obs["held_object_id"] is not None:
            return "Датчик захвата показывает, что объект всё ещё удерживается (gripper_released != true)."
        return None

    if expected_obj is not None and expected_dest == "box" and "verify_placement" in allowed_map:
        ver_res = plugin.invoke_tool("verify_placement", {})
        out = ver_res.output if isinstance(ver_res.output, dict) else {}
        placed_ok = bool(ver_res.success and out.get("placement_verified") is True)
        verified_obj = out.get("object_id")
        obj_matches = verified_obj == expected_obj

        if placed_ok and obj_matches and held_clear:
            return (
                True,
                "goal_satisfied",
                {
                    "status": "satisfied",
                    "goal_satisfied": True,
                    "model_claimed_success": True,
                    "source": "verify_placement",
                    "expected_object": expected_obj,
                    "verified_object": verified_obj,
                    "destination": "box",
                    "detail": str(out.get("reason") or "placement_verified"),
                },
            )

        if ver_res.error is not None:
            detail = f"verify_placement={ver_res.error.code}: {ver_res.error.message}"
        elif placed_ok and not obj_matches:
            detail = f"verify_placement подтвердил объект '{verified_obj}', а требовался '{expected_obj}'."
        else:
            detail = _obs_error_detail() or f"verify_placement не подтвердил размещение '{expected_obj}' в 'box'."

        return (
            False,
            "unverified_finish",
            {
                "status": "unverified",
                "goal_satisfied": False,
                "model_claimed_success": True,
                "source": "verify_placement",
                "expected_object": expected_obj,
                "verified_object": verified_obj,
                "destination": "box",
                "detail": detail,
            },
        )

    if expected_obj is not None and expected_dest in {"left", "center", "right"} and "verify_zone" in allowed_map:
        ver_res = plugin.invoke_tool("verify_zone", {"object_id": expected_obj, "zone_id": expected_dest})
        out = ver_res.output if isinstance(ver_res.output, dict) else {}
        placed_ok = bool(ver_res.success and out.get("placement_verified") is True)
        verified_obj = out.get("object_id")
        verified_zone = out.get("zone_id")
        matches = verified_obj == expected_obj and verified_zone == expected_dest

        if placed_ok and matches and held_clear:
            return (
                True,
                "goal_satisfied",
                {
                    "status": "satisfied",
                    "goal_satisfied": True,
                    "model_claimed_success": True,
                    "source": "verify_zone",
                    "expected_object": expected_obj,
                    "verified_object": verified_obj,
                    "destination": expected_dest,
                    "verified_zone": verified_zone,
                    "detail": str(out.get("reason") or "zone_verified"),
                },
            )

        if ver_res.error is not None:
            detail = f"verify_zone={ver_res.error.code}: {ver_res.error.message}"
        elif placed_ok and not matches:
            detail = f"verify_zone подтвердил ({verified_obj}, {verified_zone}), а требовалось ({expected_obj}, {expected_dest})."
        else:
            detail = _obs_error_detail() or f"verify_zone не подтвердил '{expected_obj}' в зоне '{expected_dest}'."

        return (
            False,
            "unverified_finish",
            {
                "status": "unverified",
                "goal_satisfied": False,
                "model_claimed_success": True,
                "source": "verify_zone",
                "expected_object": expected_obj,
                "verified_object": verified_obj,
                "destination": expected_dest,
                "verified_zone": verified_zone,
                "detail": detail,
            },
        )

    if (
        expected_obj is not None
        and isinstance(expected_dest, str)
        and expected_dest.startswith("stack:")
        and "verify_stack" in allowed_map
    ):
        expected_support = expected_dest.split(":", 1)[1]
        ver_res = plugin.invoke_tool("verify_stack", {"object_id": expected_obj, "support_id": expected_support})
        out = ver_res.output if isinstance(ver_res.output, dict) else {}
        placed_ok = bool(ver_res.success and out.get("placement_verified") is True)
        verified_obj = out.get("object_id")
        verified_support = out.get("support_id")
        matches = verified_obj == expected_obj and verified_support == expected_support

        if placed_ok and matches and held_clear:
            return (
                True,
                "goal_satisfied",
                {
                    "status": "satisfied",
                    "goal_satisfied": True,
                    "model_claimed_success": True,
                    "source": "verify_stack",
                    "expected_object": expected_obj,
                    "verified_object": verified_obj,
                    "expected_support": expected_support,
                    "verified_support": verified_support,
                    "destination": expected_dest,
                    "detail": str(out.get("reason") or "stack_verified"),
                },
            )

        if ver_res.error is not None:
            detail = f"verify_stack={ver_res.error.code}: {ver_res.error.message}"
        elif placed_ok and not matches:
            detail = (
                f"verify_stack подтвердил ({verified_obj} на {verified_support}), "
                f"а требовалось ({expected_obj} на {expected_support})."
            )
        else:
            detail = _obs_error_detail() or f"verify_stack не подтвердил '{expected_obj}' на опоре '{expected_support}'."

        return (
            False,
            "unverified_finish",
            {
                "status": "unverified",
                "goal_satisfied": False,
                "model_claimed_success": True,
                "source": "verify_stack",
                "expected_object": expected_obj,
                "verified_object": verified_obj,
                "expected_support": expected_support,
                "verified_support": verified_support,
                "destination": expected_dest,
                "detail": detail,
            },
        )

    return (
        False,
        "unverified_finish",
        {
            "status": "unverified",
            "goal_satisfied": False,
            "model_claimed_success": True,
            "source": "none",
            "expected_object": expected_obj,
            "destination": expected_dest,
            "detail": "Отсутствует независимая проверка результата для данной команды; зелёный verify не выставлен.",
        },
    )


@dataclass(frozen=True)
class OpenToolLimits:
    """Bounded execution limits for open-tool VLM runs."""

    max_actions: int = 16
    max_pick_attempts: int = 10
    max_format_repairs: int = 1
    timeout_s: float = 240.0


def _parse_open_decision(raw: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ValueError("Decision must be a JSON object")
    dtype = raw.get("type")
    if dtype == "tool_call":
        tool = raw.get("tool")
        arguments = raw.get("arguments")
        rationale = str(raw.get("rationale") or "").strip()[:200]
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("tool_call.tool must be a nonempty string")
        if not isinstance(arguments, dict):
            raise ValueError("tool_call.arguments must be a JSON object")
        return "tool_call", {"tool": tool.strip(), "arguments": dict(arguments), "rationale": rationale}
    if dtype == "finish":
        success = raw.get("success")
        if not isinstance(success, bool):
            raise ValueError("finish.success must be a boolean")
        reason = sanitize_code(str(raw.get("reason") or ("goal_satisfied" if success else "stopped")), "stopped")
        summary = str(raw.get("summary") or "").strip()[:240]
        return "finish", {"success": success, "reason": reason, "summary": summary}
    raise ValueError("Decision.type must be 'tool_call' or 'finish'")


class OpenToolVLMClient:
    """Stateless single-turn OpenAI-compatible VLM client for open-tool selection."""

    def __init__(self, config: VLMConfig, *, transport: TransportFn | None = None) -> None:
        self.config = config
        self._transport = transport or _default_http_post
        self.call_history: list[dict[str, Any]] = []

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.auth_mode == "bearer" and self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def decide(
        self,
        *,
        payload: dict[str, Any],
        frame_data_url: str | None,
        remaining_timeout_s: float,
        max_format_repairs: int = 1,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        allowed_attempts = 1 + max(0, int(max_format_repairs))
        repair_err: str | None = None
        total_latency_ms = 0.0
        merged_usage: dict[str, Any] | None = None
        last_exc: Exception | None = None
        start_mono = time.monotonic()

        for attempt in range(allowed_attempts):
            rem = remaining_timeout_s - (time.monotonic() - start_mono)
            if rem <= 0:
                raise PlannerTransportError("timeout_exceeded", "episode deadline exceeded before VLM call")
            req_timeout = max(0.001, min(self.config.timeout_s, rem))

            user_obj = dict(payload)
            if repair_err:
                user_obj["format_repair_error"] = repair_err
            text_block = json.dumps(user_obj, ensure_ascii=False)
            if frame_data_url is not None:
                user_content: Any = [
                    {"type": "text", "text": text_block},
                    {"type": "image_url", "image_url": {"url": frame_data_url}},
                ]
            else:
                user_content = text_block

            body = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": OPEN_TOOL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": self.config.temperature,
                "max_tokens": max(320, self.config.max_tokens),
            }

            entry: dict[str, Any] = {
                "role": "open_vlm",
                "model": self.config.model,
                "attempt": attempt + 1,
                "is_repair": attempt > 0,
                "frame_attached": frame_data_url is not None,
                "status": "pending",
                "latency_ms": 0.0,
                "usage": None,
            }
            self.call_history.append(entry)

            t0 = time.monotonic()
            try:
                response = self._transport(url, body, self._headers(), req_timeout)
            except (urllib.error.URLError, TimeoutError, OSError, PlannerTransportError) as exc:
                entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
                entry["status"] = "transport_error"
                if isinstance(exc, PlannerTransportError):
                    entry["error_detail"] = str(exc)
                    raise
                detail = describe_transport_error(exc)
                entry["error_detail"] = detail
                raise PlannerTransportError("vlm_transport_error", detail) from exc

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            total_latency_ms += elapsed_ms
            entry["latency_ms"] = round(elapsed_ms, 2)

            if not isinstance(response, dict):
                entry["status"] = "invalid_transport_response"
                raise PlannerTransportError("vlm_transport_error", "non-object transport response")

            usage = response.get("usage") if isinstance(response.get("usage"), dict) else None
            entry["usage"] = dict(usage) if usage is not None else None
            if usage is not None:
                if merged_usage is None:
                    merged_usage = dict(usage)
                else:
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(usage.get(k), int):
                            merged_usage[k] = int(merged_usage.get(k, 0)) + int(usage[k])
                    if isinstance(usage.get("cost"), (int, float)):
                        merged_usage["cost"] = float(merged_usage.get("cost", 0.0)) + float(usage["cost"])

            try:
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise ValueError("VLM response missing choices[0]")
                msg = choices[0].get("message")
                if not isinstance(msg, dict):
                    raise ValueError("VLM response missing choice.message")
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("VLM response content is empty")
                parsed_obj = _extract_json_object(content)
                kind, data = _parse_open_decision(parsed_obj)
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                entry["status"] = "invalid_output"
                if attempt + 1 < allowed_attempts:
                    repair_err = str(exc)
                    continue
                raise ValueError(str(exc)) from exc

            entry["status"] = "ok"
            meta = {
                "model": self.config.model,
                "attempts_made": attempt + 1,
                "format_repairs": attempt,
                "latency_ms": round(total_latency_ms, 2),
                "usage": merged_usage,
                "frame_attached": frame_data_url is not None,
            }
            return kind, data, meta

        raise ValueError(str(last_exc or "invalid_vlm_output"))

    def decompose_task(
        self,
        *,
        instruction: str,
        scene_state: dict[str, Any] | None,
        remaining_timeout_s: float,
        max_format_repairs: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Role 1 (task_decompose): decompose arbitrary RU/EN instruction into ordered subtasks via VLM."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        allowed_attempts = 1 + max(0, max_format_repairs)
        repair_err: str | None = None
        total_latency_ms = 0.0
        merged_usage: dict[str, Any] | None = None
        last_exc: Exception | None = None

        visible_objects = [
            {"id": o.get("id"), "kind": o.get("kind")}
            for o in (scene_state.get("objects", []) if isinstance(scene_state, dict) else [])
            if isinstance(o, dict)
        ]
        user_payload = {"instruction": instruction, "visible_objects": visible_objects}

        for attempt in range(allowed_attempts):
            if remaining_timeout_s <= 0:
                raise PlannerTransportError("timeout_exceeded", "episode deadline exceeded before task_decompose call")
            req_timeout = max(0.001, min(self.config.timeout_s, remaining_timeout_s))
            user_text = json.dumps(user_payload, ensure_ascii=False)
            if repair_err is not None:
                user_text += (
                    f"\n\nYour previous JSON was invalid ({repair_err}). "
                    "Return ONLY one valid JSON object matching the exact task_decompose schema."
                )
            body = {
                "model": self.config.model,
                "temperature": 0.0,
                "max_tokens": 450,
                "messages": [
                    {"role": "system", "content": TASK_DECOMPOSE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
            }
            entry: dict[str, Any] = {
                "role": "task_decompose",
                "model": self.config.model,
                "attempt": attempt + 1,
                "is_repair": attempt > 0,
                "frame_attached": False,
                "status": "pending",
                "latency_ms": 0.0,
                "usage": None,
            }
            self.call_history.append(entry)
            t0 = time.monotonic()
            try:
                raw = self._transport(url, body, self._headers(), req_timeout)
            except Exception as exc:  # noqa: BLE001
                entry["status"] = "transport_error"
                entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
                if isinstance(exc, PlannerTransportError):
                    raise
                raise PlannerTransportError("vlm_transport_error", describe_transport_error(exc)) from exc

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            total_latency_ms += elapsed_ms
            entry["latency_ms"] = round(elapsed_ms, 2)
            usage = raw.get("usage") if isinstance(raw, dict) and isinstance(raw.get("usage"), dict) else None
            entry["usage"] = dict(usage) if usage is not None else None
            if usage is not None:
                if merged_usage is None:
                    merged_usage = dict(usage)
                else:
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(usage.get(k), int):
                            merged_usage[k] = int(merged_usage.get(k, 0)) + int(usage[k])
                    if isinstance(usage.get("cost"), (int, float)):
                        merged_usage["cost"] = float(merged_usage.get("cost", 0.0)) + float(usage["cost"])
            try:
                choices = raw.get("choices") if isinstance(raw, dict) else None
                first = choices[0] if isinstance(choices, list) and choices else None
                msg = first.get("message") if isinstance(first, dict) else None
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("task_decompose response content is empty")
                parsed = _parse_decompose_json(_extract_json_object(content))
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                entry["status"] = "invalid_output"
                if attempt + 1 < allowed_attempts:
                    repair_err = str(exc)
                    continue
                raise ValueError(str(exc)) from exc

            entry["status"] = "ok"
            meta = {
                "model": self.config.model,
                "attempts_made": attempt + 1,
                "format_repairs": attempt,
                "latency_ms": round(total_latency_ms, 2),
                "usage": merged_usage,
                "frame_attached": False,
            }
            return parsed, meta

        raise ValueError(str(last_exc or "invalid_task_decompose_output"))


def run_open_tool_loop(
    instruction: str,
    client: OpenToolVLMClient,
    plugin: RobotPlugin,
    *,
    limits: OpenToolLimits | None = None,
    seed: int = 0,
    scenario: str = "tabletop",
    backend_sha: str = "unknown",
    trace_path: str | Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_phase: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """Run an open-tool VLM loop over any RobotPlugin without restricting goals to left/center/right."""
    limits = limits or OpenToolLimits()
    run_id = uuid.uuid4().hex[:12]
    start_mono = time.monotonic()
    events: list[dict[str, Any]] = []
    steps_taken: list[str] = []
    recent_steps: list[dict[str, Any]] = []
    actions_executed = 0
    pick_attempts = 0
    obs_seq = 0
    current_obs: dict[str, Any] | None = None

    def _emit(ev: dict[str, Any]) -> None:
        safe_ev = safe_trace_value(ev)
        events.append(safe_ev)
        if on_event is not None:
            try:
                on_event(dict(safe_ev))
            except Exception:  # noqa: BLE001
                pass

    def _phase(name: str, step: int = 0, detail: str = "", **extra: Any) -> None:
        if on_phase is not None:
            try:
                on_phase(
                    safe_trace_value(
                        {"run_id": run_id, "event_type": "phase", "phase": name, "step": step, "detail": detail, **extra}
                    )
                )
            except Exception:  # noqa: BLE001
                pass

    def _finish(
        success: bool,
        reason: str,
        summary: str = "",
        *,
        verify_payload: dict[str, Any] | None = None,
        report_status: Literal["completed", "failed", "stopped"] | None = None,
        headline_override: str | None = None,
    ) -> RunResult:
        safe_reason = sanitize_code(reason, "stopped")
        verify_obj = dict(verify_payload) if verify_payload is not None else {
            "status": "satisfied" if success else "unsatisfied",
            "goal_satisfied": bool(success),
        }
        headline = headline_override or summary or (
            f"Задача выполнена ({safe_reason})." if success else f"Остановлено ({safe_reason})."
        )
        explanation = summary or f"Stopped with reason={safe_reason} after {actions_executed} action(s)."
        status_final: Literal["completed", "failed", "stopped"] = (
            report_status if report_status is not None else ("completed" if success else "failed")
        )
        report = FinalReport(
            status=status_final,
            headline=headline,
            explanation=explanation,
            steps_taken=tuple(steps_taken),
            recovery_events=(),
            final_reason=safe_reason,
        )
        final_ev = {
            "run_id": run_id,
            "event_type": "final",
            "seed": seed,
            "scenario": scenario,
            "backend_sha": backend_sha,
            "planner_mode": "vlm_open_tools",
            "step": actions_executed,
            "success": success,
            "reason": safe_reason,
            "steps_executed": actions_executed,
            "pick_attempts": pick_attempts,
            "obs_seq": obs_seq,
            "observation": current_obs,
            "verify": verify_obj,
            "final_report": report.to_dict(),
            "elapsed_ms": round((time.monotonic() - start_mono) * 1000.0, 2),
        }
        _emit(final_ev)
        if trace_path is not None:
            write_trace(Path(trace_path), events)
        return RunResult(
            run_id=run_id,
            success=success,
            reason=safe_reason,
            seed=seed,
            scenario=scenario,
            backend_sha=backend_sha,
            planner_mode="vlm_open_tools",
            steps_executed=actions_executed,
            pick_attempts=pick_attempts,
            final_verify=final_ev["verify"],
            final_observation=current_obs,
            trace_path=str(trace_path) if trace_path else None,
            events=tuple(events),
            final_report=report,
        )

    _phase("tool_catalog", 0, "Чтение каталога инструментов плагина")
    all_specs: list[ToolSpec] = plugin.list_tools()
    all_specs_map: dict[str, ToolSpec] = {s.name: s for s in all_specs}
    allowed_map: dict[str, ToolSpec] = {
        s.name: s for s in all_specs if s.name not in {"get_frame", "verify_zone", "verify_stack"}
    }
    _emit(
        {
            "run_id": run_id,
            "event_type": "tool_catalog",
            "step": 0,
            "catalog": {
                "motion": sorted(allowed_map.keys()),
                "observation": ["observe", "get_frame"],
                "verification": sorted(n for n in all_specs_map if n.startswith("verify_")),
            },
        }
    )

    def _refresh_obs() -> dict[str, Any] | None:
        nonlocal current_obs, obs_seq
        res = plugin.invoke_tool("observe", {})
        if res.success and isinstance(res.output, dict):
            current_obs = res.output
            obs_seq += 1
            return current_obs
        return None

    def _fetch_frame_url() -> str | None:
        cam = client.config.frame_mode
        if cam == "none":
            return None
        res = plugin.invoke_tool("get_frame", {"camera": cam})
        if res.success and isinstance(res.output, dict) and res.output.get("encoding") == "rgb8/base64":
            return encode_rgb8_base64_to_png_data_url(
                rgb_b64=res.output["data_base64"],
                width=int(res.output["width"]),
                height=int(res.output["height"]),
            )
        return None

    _phase("observing", 0, "Начальное наблюдение (ArUco RGB)")
    if _refresh_obs() is None:
        return _finish(False, "backend_unavailable", "Начальное наблюдение завершилось ошибкой.")

    if has_negated_instruction(instruction):
        return _finish(
            False,
            "negated_instruction",
            "Команда содержит отрицание (запрет действия); манипулятор остановлен до начала движения.",
            verify_payload={
                "status": "unsatisfied",
                "goal_satisfied": False,
                "source": "instruction_guard",
                "detail": "Команда содержит отрицание; движения не выполнялись.",
            },
            report_status="stopped",
            headline_override="Команда отклонена до запуска (отрицание / запрет действия)",
        )

    # Role 1 (task_decompose): VLM decomposes ANY RU/EN instruction into ordered verifiable subtasks (zero regex parsing).
    rem_dec = limits.timeout_s - (time.monotonic() - start_mono)
    _phase("role_task_decompose", 0, "Декомпозиция команды через VLM (Role 1: task_decompose)")
    visible_objects_summary = [
        {"id": o.get("id"), "kind": o.get("kind")}
        for o in (current_obs.get("objects", []) if isinstance(current_obs, dict) else [])
        if isinstance(o, dict)
    ]
    decompose_input_summary = {
        "instruction": instruction,
        "calibrated": bool(current_obs.get("calibrated")) if isinstance(current_obs, dict) else False,
        "visible_objects": visible_objects_summary,
    }
    try:
        dec_obj, dec_meta = client.decompose_task(
            instruction=instruction,
            scene_state=current_obs,
            remaining_timeout_s=rem_dec,
            max_format_repairs=limits.max_format_repairs,
        )
    except PlannerTransportError as exc:
        reason_code = "timeout_exceeded" if exc.code == "timeout_exceeded" else "vlm_transport_error"
        detail = str(exc).strip()[:200]
        _emit(
            {
                "run_id": run_id,
                "event_type": "role_decision",
                "step": 0,
                "role": "task_decompose",
                "status": "failed",
                "reason": reason_code,
                "model": client.config.model,
                "error_code": exc.code,
                "error_detail": detail,
                "attempts_made": 1,
                "format_repairs": 0,
                "input_summary": decompose_input_summary,
                "output": None,
            }
        )
        return _finish(False, reason_code, f"Сбой API/сети на декомпозиции (task_decompose): {detail}")
    except Exception as exc:  # noqa: BLE001
        detail = str(exc).strip()[:180]
        _emit(
            {
                "run_id": run_id,
                "event_type": "role_decision",
                "step": 0,
                "role": "task_decompose",
                "status": "failed",
                "reason": "invalid_goal_parse",
                "model": client.config.model,
                "error_code": "invalid_goal_parse",
                "error_detail": detail,
                "attempts_made": 1,
                "format_repairs": 0,
                "input_summary": decompose_input_summary,
                "output": None,
            }
        )
        return _finish(
            False,
            "invalid_goal_parse",
            f"Ошибка декомпозиции команды (task_decompose, движения не выполнялись): {detail}",
            verify_payload={
                "status": "unverified",
                "goal_satisfied": False,
                "source": "task_decompose",
                "detail": detail,
            },
            report_status="stopped",
            headline_override="Ошибка декомпозиции команды (движение остановлено)",
        )

    _emit(
        {
            "run_id": run_id,
            "event_type": "role_decision",
            "step": 0,
            "role": "task_decompose",
            "model": dec_meta["model"],
            "latency_ms": dec_meta["latency_ms"],
            "attempts_made": dec_meta["attempts_made"],
            "format_repairs": dec_meta["format_repairs"],
            "frame_attached": False,
            "frame_camera": None,
            "usage": dec_meta["usage"],
            "input_summary": decompose_input_summary,
            "output": dec_obj,
        }
    )

    if dec_obj["status"] == "negated":
        return _finish(
            False,
            "negated_instruction",
            f"VLM task_decompose определил запрет действия ({dec_obj.get('reason') or 'negated'}); манипулятор остановлен до движения.",
            verify_payload={
                "status": "unsatisfied",
                "goal_satisfied": False,
                "source": "task_decompose",
                "detail": "Команда содержит отрицание/запрет действия; движения не выполнялись.",
            },
            report_status="stopped",
            headline_override="Команда отклонена до запуска (отрицание / запрет действия)",
        )

    if dec_obj["status"] in {"ambiguous", "unsupported"}:
        reason_txt = dec_obj.get("reason") or dec_obj["status"]
        return _finish(
            False,
            "goal_confirmation_required",
            f"VLM task_decompose запросил уточнение ({dec_obj['status']}: {reason_txt}). Движения не выполнялись.",
            verify_payload={
                "status": "unverified",
                "goal_satisfied": False,
                "source": "task_decompose",
                "decompose_status": dec_obj["status"],
                "detail": f"Требуется уточнение цели до движения ({reason_txt}).",
            },
            report_status="stopped",
            headline_override="Требуется уточнение цели до запуска (движения не выполнялись)",
        )

    subtasks: list[dict[str, Any]] = [dict(st) for st in dec_obj["subtasks"]]
    parsed_goals: list[tuple[str, str]] = [_subtask_to_goal_pair(st) for st in subtasks]
    _latest_by_obj: dict[str, str] = {}
    for _obj_g, _dest_g in parsed_goals:
        _latest_by_obj[_obj_g] = _dest_g
    final_verify_goals: list[tuple[str, str]] = list(_latest_by_obj.items())
    subtask_statuses: list[str] = ["pending"] * len(subtasks)
    plan_version = 1

    def _build_plan_payload(overall_status: str, note: str = "") -> dict[str, Any]:
        plan_steps: list[dict[str, Any]] = []
        for idx_s, st_item in enumerate(subtasks):
            _, goal_dest = parsed_goals[idx_s]
            plan_steps.append(
                {
                    "action": f"{st_item['subtask_id']}: {st_item['object_id']} → {goal_dest}",
                    "arguments": {"kind": st_item["kind"], "status": subtask_statuses[idx_s]},
                    "rationale": st_item.get("description") or f"{st_item['object_id']} → {goal_dest}",
                }
            )
        return {
            "version": plan_version,
            "status": overall_status,
            "note": note,
            "steps": plan_steps,
        }

    _emit(
        {
            "run_id": run_id,
            "event_type": "task_plan_accepted",
            "step": 0,
            "obs_seq": obs_seq,
            "task_plan_version": plan_version,
            "subtasks": [
                {
                    "subtask_id": st_item["subtask_id"],
                    "target_object": st_item["object_id"],
                    "destination": {"region": parsed_goals[i][1]},
                    "kind": st_item["kind"],
                    "description": st_item.get("description", ""),
                }
                for i, st_item in enumerate(subtasks)
            ],
        }
    )
    _emit(
        {
            "run_id": run_id,
            "event_type": "plan_created",
            "step": 0,
            "plan": _build_plan_payload("active", f"{len(subtasks)} подзадач(и) от VLM task_decompose"),
        }
    )

    _PLACEMENT_TOOLS = frozenset({"place", "place_left", "place_center", "place_right", "stack_cube"})
    completed_subtasks: list[dict[str, Any]] = []

    # Outer loop: execute each VLM-decomposed subtask in order with independent physical RGB verification.
    for st_idx, active_st in enumerate(subtasks):
        st_id = str(active_st["subtask_id"])
        st_goal = parsed_goals[st_idx]
        is_last_subtask = st_idx == (len(subtasks) - 1)
        subtask_statuses[st_idx] = "running"
        _emit(
            {
                "run_id": run_id,
                "event_type": "plan_updated",
                "step": actions_executed,
                "plan": _build_plan_payload("active", f"Выполнение {st_id}: {st_goal[0]} → {st_goal[1]}"),
            }
        )

        subtask_done = False
        while not subtask_done:
            remaining_s = limits.timeout_s - (time.monotonic() - start_mono)
            if remaining_s <= 0:
                return _finish(False, "timeout_exceeded")
            if actions_executed >= limits.max_actions:
                return _finish(False, "action_budget_exhausted", f"Исчерпан лимит шагов ({limits.max_actions}).")

            _phase("planning", actions_executed + 1, f"Выбор шага VLM для {st_id} ({st_goal[0]} → {st_goal[1]})")
            frame_url = _fetch_frame_url()
            remaining_subtasks = subtasks[st_idx + 1 :]
            payload = {
                "instruction": instruction,
                "active_subtask": active_st,
                "completed_subtasks": completed_subtasks,
                "remaining_subtasks": remaining_subtasks,
                "obs_seq": obs_seq,
                "scene_state": current_obs,
                "recent_steps": recent_steps[-6:],
                "budgets": {
                    "remaining_actions": limits.max_actions - actions_executed,
                    "remaining_pick_attempts": max(0, limits.max_pick_attempts - pick_attempts),
                },
                "allowed_tools": [spec.to_dict() for spec in allowed_map.values()],
            }
            step_input_summary = {
                "instruction": instruction,
                "active_subtask": active_st,
                "completed_subtasks": [s["subtask_id"] for s in completed_subtasks],
                "remaining_subtasks": [s["subtask_id"] for s in remaining_subtasks],
                "obs_seq": obs_seq,
                "budgets": payload["budgets"],
                "allowed_tools_count": len(allowed_map),
                "recent_steps_count": len(payload["recent_steps"]),
            }
            try:
                kind, decision, meta = client.decide(
                    payload=payload,
                    frame_data_url=frame_url,
                    remaining_timeout_s=remaining_s,
                    max_format_repairs=limits.max_format_repairs,
                )
            except PlannerTransportError as exc:
                reason_code = "timeout_exceeded" if exc.code == "timeout_exceeded" else "vlm_transport_error"
                detail = str(exc).strip()[:200]
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "role_decision",
                        "step": actions_executed,
                        "role": "open_vlm",
                        "subtask_id": st_id,
                        "status": "failed",
                        "reason": reason_code,
                        "model": client.config.model,
                        "error_code": exc.code,
                        "error_detail": detail,
                        "attempts_made": 1,
                        "format_repairs": 0,
                        "input_summary": step_input_summary,
                        "output": None,
                    }
                )
                return _finish(False, reason_code, f"Сбой API/сети: {detail}")
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "role_decision",
                        "step": actions_executed,
                        "role": "open_vlm",
                        "subtask_id": st_id,
                        "status": "failed",
                        "reason": "invalid_role_output",
                        "model": client.config.model,
                        "error_code": "invalid_vlm_output",
                        "error_detail": str(exc)[:180],
                        "attempts_made": 1,
                        "format_repairs": 0,
                        "input_summary": step_input_summary,
                        "output": None,
                    }
                )
                return _finish(False, "invalid_role_output", f"Невалидный ответ VLM: {str(exc)[:160]}")

            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": actions_executed,
                    "role": "open_vlm",
                    "subtask_id": st_id,
                    "model": meta["model"],
                    "latency_ms": meta["latency_ms"],
                    "attempts_made": meta["attempts_made"],
                    "format_repairs": meta["format_repairs"],
                    "frame_attached": meta["frame_attached"],
                    "frame_camera": client.config.frame_mode if meta["frame_attached"] else None,
                    "usage": meta["usage"],
                    "input_summary": step_input_summary,
                    "output": {"type": kind, **decision},
                }
            )

            if kind == "finish":
                model_summary = str(decision.get("summary") or "").strip()
                if not bool(decision["success"]):
                    subtask_statuses[st_idx] = "failed"
                    _emit(
                        {
                            "run_id": run_id,
                            "event_type": "plan_updated",
                            "step": actions_executed,
                            "plan": _build_plan_payload("aborted", f"Остановлено на {st_id}"),
                        }
                    )
                    return _finish(
                        False,
                        str(decision["reason"]),
                        model_summary,
                        verify_payload={
                            "status": "unsatisfied",
                            "goal_satisfied": False,
                            "model_claimed_success": False,
                            "source": "model_stop",
                        },
                    )
                _phase("post_verify", actions_executed, f"Независимая проверка {st_id} на свежем состоянии")
                fresh_obs = _refresh_obs()
                if is_last_subtask:
                    verified_ok, ver_reason, ver_info = _verify_open_tool_finish(
                        instruction=instruction,
                        plugin=plugin,
                        allowed_map=all_specs_map,
                        actions_executed=actions_executed,
                        fresh_obs=fresh_obs,
                        goals_override=final_verify_goals,
                    )
                else:
                    verified_ok, ver_reason, ver_info = _verify_open_tool_finish(
                        instruction=instruction,
                        plugin=plugin,
                        allowed_map=all_specs_map,
                        actions_executed=actions_executed,
                        fresh_obs=fresh_obs,
                        goal_override=st_goal,
                    )
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "verify_check",
                        "step": actions_executed,
                        "subtask_id": st_id,
                        "obs_seq": obs_seq,
                        "verify": ver_info,
                    }
                )
                if verified_ok:
                    subtask_statuses[st_idx] = "completed"
                    completed_subtasks.append(active_st)
                    subtask_done = True
                    if is_last_subtask:
                        _emit(
                            {
                                "run_id": run_id,
                                "event_type": "plan_updated",
                                "step": actions_executed,
                                "plan": _build_plan_payload("completed", "Все подзадачи подтверждены"),
                            }
                        )
                        return _finish(
                            True,
                            ver_reason,
                            model_summary or f"Независимая проверка подтвердила: {ver_info.get('detail', 'ok')}.",
                            verify_payload=ver_info,
                        )
                    _emit(
                        {
                            "run_id": run_id,
                            "event_type": "plan_updated",
                            "step": actions_executed,
                            "plan": _build_plan_payload("active", f"{st_id} подтверждена; переход к следующей подзадаче"),
                        }
                    )
                    break

                detail = str(ver_info.get("detail") or "Итог не подтверждён.")
                expl = f"Модель сообщила о завершении ({model_summary or decision['reason']}), но независимая проверка не подтвердила результат: {detail}"
                subtask_statuses[st_idx] = "failed"
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "plan_updated",
                        "step": actions_executed,
                        "plan": _build_plan_payload("aborted", f"Не подтверждено на {st_id}"),
                    }
                )
                return _finish(
                    False,
                    ver_reason,
                    expl,
                    verify_payload=ver_info,
                    report_status="stopped",
                    headline_override="Модель сообщила о завершении, но итог не подтверждён",
                )

            tool_name = str(decision["tool"])
            tool_args = dict(decision["arguments"])
            if tool_name in {"pick", "grip"} and pick_attempts >= limits.max_pick_attempts:
                return _finish(False, "pick_budget_exhausted", f"Исчерпан лимит попыток захвата ({limits.max_pick_attempts}).")

            _phase("validating", actions_executed + 1, f"Проверка схемы {tool_name}")
            try:
                validate_tool_call(ToolCall(tool=tool_name, arguments=tool_args), allowed_map)
            except ToolValidationError as exc:
                recent_steps.append(
                    {
                        "step": actions_executed + 1,
                        "subtask_id": st_id,
                        "tool": tool_name,
                        "arguments": tool_args,
                        "success": False,
                        "error": f"{exc.code}: {exc}",
                    }
                )
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "step",
                        "step": actions_executed + 1,
                        "subtask_id": st_id,
                        "tool_call": {"tool": tool_name, "arguments": tool_args},
                        "status": "rejected",
                        "error": {"code": exc.code, "message": str(exc), "retryable": False},
                        "input_obs_seq": obs_seq,
                        "output_obs_seq": obs_seq,
                    }
                )
                actions_executed += 1
                continue

            step_num = actions_executed + 1
            in_obs_seq = obs_seq
            _phase("executing", step_num, f"Выполнение {tool_name} в MuJoCo ({st_id})", tool_call={"tool": tool_name, "arguments": tool_args})
            t_exec = time.monotonic()
            res = plugin.invoke_tool(tool_name, tool_args)
            exec_ms = round((time.monotonic() - t_exec) * 1000.0, 2)

            actions_executed += 1
            if tool_name in {"pick", "grip"}:
                pick_attempts += 1
            steps_taken.append(f"{step_num}:{tool_name}({res.status})")

            _phase("post_observe", step_num, "Обновление наблюдения после шага")
            fresh_step_obs = _refresh_obs()

            err_dict = res.error.to_dict() if res.error is not None else None
            recent_steps.append(
                {
                    "step": step_num,
                    "subtask_id": st_id,
                    "tool": tool_name,
                    "arguments": tool_args,
                    "success": res.success,
                    "status": res.status,
                    "output": res.output,
                    "error": err_dict,
                }
            )
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "step",
                    "step": step_num,
                    "subtask_id": st_id,
                    "input_obs_seq": in_obs_seq,
                    "output_obs_seq": obs_seq,
                    "tool_call": {"tool": tool_name, "arguments": tool_args},
                    "status": res.status,
                    "error": err_dict,
                    "planning_ms": meta["latency_ms"],
                    "execution_ms": exec_ms,
                    "observation": current_obs,
                }
            )

            # After any successful placement tool, independently verify the active subtask on fresh state.
            if res.success and tool_name in _PLACEMENT_TOOLS and fresh_step_obs is not None:
                _phase("post_verify", step_num, f"Независимая RGB-проверка подзадачи {st_id}")
                sub_ok, _, sub_info = _verify_open_tool_finish(
                    instruction=instruction,
                    plugin=plugin,
                    allowed_map=all_specs_map,
                    actions_executed=actions_executed,
                    fresh_obs=fresh_step_obs,
                    goal_override=st_goal,
                )
                if sub_ok:
                    subtask_statuses[st_idx] = "completed"
                    completed_subtasks.append(active_st)
                    subtask_done = True
                    if is_last_subtask:
                        if len(final_verify_goals) >= 2:
                            fin_ok, fin_reason, fin_info = _verify_open_tool_finish(
                                instruction=instruction,
                                plugin=plugin,
                                allowed_map=all_specs_map,
                                actions_executed=actions_executed,
                                fresh_obs=fresh_step_obs,
                                goals_override=final_verify_goals,
                            )
                        elif final_verify_goals == [st_goal]:
                            fin_ok, fin_reason, fin_info = True, "goal_satisfied", sub_info
                        else:
                            fin_ok, fin_reason, fin_info = _verify_open_tool_finish(
                                instruction=instruction,
                                plugin=plugin,
                                allowed_map=all_specs_map,
                                actions_executed=actions_executed,
                                fresh_obs=fresh_step_obs,
                                goals_override=final_verify_goals,
                            )
                        _emit(
                            {
                                "run_id": run_id,
                                "event_type": "verify_check",
                                "step": actions_executed,
                                "subtask_id": st_id,
                                "obs_seq": obs_seq,
                                "verify": fin_info,
                            }
                        )
                        if fin_ok:
                            _emit(
                                {
                                    "run_id": run_id,
                                    "event_type": "plan_updated",
                                    "step": actions_executed,
                                    "plan": _build_plan_payload("completed", "Все подзадачи подтверждены"),
                                }
                            )
                            return _finish(
                                True,
                                fin_reason,
                                f"Все подзадачи ({len(parsed_goals)}) независимо подтверждены: {fin_info.get('detail', 'ok')}.",
                                verify_payload=fin_info,
                            )
                        # Earlier subtask was disturbed during last subtask; stay in loop or let VLM react.
                        subtask_statuses[st_idx] = "running"
                        completed_subtasks.pop()
                        subtask_done = False
                    else:
                        _emit(
                            {
                                "run_id": run_id,
                                "event_type": "verify_check",
                                "step": actions_executed,
                                "subtask_id": st_id,
                                "obs_seq": obs_seq,
                                "verify": sub_info,
                            }
                        )
                        _emit(
                            {
                                "run_id": run_id,
                                "event_type": "plan_updated",
                                "step": actions_executed,
                                "plan": _build_plan_payload("active", f"{st_id} подтверждена; переход к следующей подзадаче"),
                            }
                        )
                        break

            if tool_name in {"pick", "grip"} and not res.success and pick_attempts >= limits.max_pick_attempts:
                return _finish(False, "pick_budget_exhausted", f"Исчерпан лимит попыток захвата ({limits.max_pick_attempts}).")

    return _finish(False, "stopped", "Цикл выполнения завершён без подтверждения всех подзадач.")
