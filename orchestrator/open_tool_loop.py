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
    "You are an autonomous VLM controller for the SO-101 tabletop robotic arm.\n"
    "You have direct access to the robot's declared tool catalog (`allowed_tools`).\n"
    "Return EXACTLY ONE JSON object per turn with NO extra text:\n"
    '1) {"type":"tool_call","tool":"<name>","arguments":{...},"rationale":"<short reason>"}\n'
    '2) {"type":"finish","success":true|false,"reason":"<snake_case>","summary":"<short explanation>"}\n'
    "Rules:\n"
    "- Use ONLY tools from `allowed_tools` and match each tool's JSON Schema strictly (types, enums, min/max bounds, no extra keys).\n"
    "- If `scene_state.calibrated` is false and `calibrate` is in `allowed_tools`, call `calibrate` first before any motion.\n"
    "- Inspect `scene_state`, `recent_steps`, and any attached camera image BEFORE deciding every step.\n"
    "- If a tool fails with a retryable or physical error (e.g. GRASP_FAILED), re-observe or adjust strategy (`pick`, `move_to`, `move_small`, `grip`, `set_gripper`, `release`) within remaining budgets.\n"
    "- If `pick`, `place`, or `calibrate` fails with `TARGET_UNREACHABLE` or `LOCALIZATION_FAILED` (the arm may be twisted in IK or blocking the ArUco board), call `home` FIRST to return to a clean posture before retrying; if `TARGET_UNREACHABLE` persists after `home`, stop honestly with `finish(success=false, reason=\"target_unreachable\")` instead of looping.\n"
    "- For table-zone transfers (`left`/`center`/`right`), prefer `place_left`, `place_center`, or `place_right` over arbitrary `place_in_sector` coordinates.\n"
    "- Return `finish` with `success: true` ONLY after the target action has actually succeeded and been verified (e.g. `place` / `verify_placement`); the orchestrator always runs an independent verification check on fresh state before accepting success. Otherwise return `finish` with `success: false` if infeasible."
)

GOAL_PARSE_SYSTEM_PROMPT = (
    "You are a strict goal parser for a tabletop SO-101 robot arm.\n"
    "Available cubes: red, green, blue, yellow.\n"
    "Available verifiable goals:\n"
    "- box: put a cube into the green box/bin/container\n"
    "- zone: move/place a cube into table zone left, center, or right\n"
    "- stack: place one cube (object_id) on top of another cube (support_id)\n"
    "- negated: instruction forbids or negates moving/touching cubes (e.g. 'do not touch', 'leave it alone')\n"
    "- other: free-form motion without one of the above goals (e.g. lift arm, rotate wrist, open gripper)\n"
    "Return EXACTLY ONE JSON object with NO extra text:\n"
    '{"kind":"box"|"zone"|"stack"|"negated"|"other","object_id":"red"|"green"|"blue"|"yellow"|null,"destination":"box"|"left"|"center"|"right"|null,"support_id":"red"|"green"|"blue"|"yellow"|null,"reason":"<short reason>"}'
)

_CUBE_IDS = frozenset({"red", "green", "blue", "yellow"})
_ZONE_IDS = frozenset({"left", "center", "right"})


def _parse_goal_json(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Goal parse output must be a JSON object")
    expected_keys = {"kind", "object_id", "destination", "support_id", "reason"}
    if set(raw.keys()) != expected_keys:
        raise ValueError(f"Goal parse keys must match {sorted(expected_keys)}, got {sorted(raw.keys())}")
    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in {"box", "zone", "stack", "negated", "other"}:
        raise ValueError(f"Unsupported goal kind: {kind!r}")
    obj = raw.get("object_id")
    dest = raw.get("destination")
    sup = raw.get("support_id")
    raw_reason = raw.get("reason")
    if not isinstance(raw_reason, str):
        raise ValueError(f"Invalid goal_parse.reason: expected str, got {type(raw_reason).__name__}")
    reason = raw_reason.strip()[:160]
    if obj is not None and (not isinstance(obj, str) or obj not in _CUBE_IDS):
        raise ValueError(f"Invalid goal_parse.object_id: {obj!r}")
    if dest is not None and (not isinstance(dest, str) or dest not in (_ZONE_IDS | {"box"})):
        raise ValueError(f"Invalid goal_parse.destination: {dest!r}")
    if sup is not None and (not isinstance(sup, str) or sup not in _CUBE_IDS):
        raise ValueError(f"Invalid goal_parse.support_id: {sup!r}")
    if kind == "box":
        if obj is None or dest != "box" or sup is not None:
            raise ValueError("goal_parse.kind='box' requires object_id, destination='box', and support_id=null")
    elif kind == "zone":
        if obj is None or dest not in _ZONE_IDS or sup is not None:
            raise ValueError("goal_parse.kind='zone' requires object_id, destination in left/center/right, and support_id=null")
    elif kind == "stack":
        if obj is None or sup is None or obj == sup or dest is not None:
            raise ValueError("goal_parse.kind='stack' requires distinct object_id/support_id and destination=null")
    elif kind in {"negated", "other"}:
        if obj is not None or dest is not None or sup is not None:
            raise ValueError(f"goal_parse.kind={kind!r} requires object_id/destination/support_id to be null")
    return {"kind": kind, "object_id": obj, "destination": dest, "support_id": sup, "reason": reason}

_BOX_COLOR_PHRASE_RE = re.compile(
    r"\b(?:зел[её]н[а-я]*|green)\s+(?:коробк[а-я]*|контейнер[а-я]*|корзин[а-я]*|ящик[а-я]*|box|bin|container)\b",
    flags=re.IGNORECASE,
)
_BOX_DEST_RE = re.compile(
    r"\b(?:коробк[а-я]*|контейнер[а-я]*|корзин[а-я]*|ящик[а-я]*|box|bin|container)\b",
    flags=re.IGNORECASE,
)
_COLOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("red", re.compile(r"\b(?:red|красн[а-я]*)\b", flags=re.IGNORECASE)),
    ("green", re.compile(r"\b(?:green|зел[её]н[а-я]*)\b", flags=re.IGNORECASE)),
    ("blue", re.compile(r"\b(?:blue|син[а-я]*|голуб[а-я]*)\b", flags=re.IGNORECASE)),
    ("yellow", re.compile(r"\b(?:yellow|ж[её]лт[а-я]*)\b", flags=re.IGNORECASE)),
)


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


_ZONE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("left", re.compile(r"\b(?:left|place_left|(?:в|на|с)?лев[а-я]*)\b", flags=re.IGNORECASE)),
    ("center", re.compile(r"\b(?:center|centre|place_center|центр[а-я]*|посередин[а-я]*|середин[а-я]*)\b", flags=re.IGNORECASE)),
    ("right", re.compile(r"\b(?:right|place_right|(?:в|на|с)?прав[а-я]*)\b", flags=re.IGNORECASE)),
)
_COLOR_TOKEN_RE = re.compile(
    r"\b(?:(?P<red>red|красн[а-я]*)|(?P<green>green|зел[её]н[а-я]*)|(?P<blue>blue|син[а-я]*|голуб[а-я]*)|(?P<yellow>yellow|ж[её]лт[а-я]*))\b",
    flags=re.IGNORECASE,
)
_STACK_PREP_RE = re.compile(
    r"\b(?:на|поверх|сверху(?:\s+на)?|on(?:\s+top\s+of)?|onto|over)\b",
    flags=re.IGNORECASE,
)


_SINGLE_VERB = r"(?:положи(?:те)?|перенеси(?:те)?|перениси(?:те)?|перемести(?:те)?|поставь(?:те)?|убери(?:те)?|уложи(?:те)?|put|place|move|transfer|stack)"
_COLOR_GROUP = r"(?:red|красн[а-я]*|green|зел[её]н[а-я]*|blue|син[а-я]*|голуб[а-я]*|yellow|ж[её]лт[а-я]*)"
_CUBE_NOUN = r"(?:\s+(?:кубик|куб|cube|block))?"
_ZONE_GROUP = r"(?:left|place_left|(?:в|на|с)?лев[а-я]*|center|centre|place_center|центр[а-я]*|посередин[а-я]*|середин[а-я]*|right|place_right|(?:в|на|с)?прав[а-я]*)"
_TRAILING_TOOL_HINT_RE = re.compile(r"\s*\(\s*(?:place_left|place_center|place_right|stack_cube)\s*\)\s*$", flags=re.IGNORECASE)

_BOX_FULLMATCH_RE = re.compile(
    rf"^{_SINGLE_VERB}\s+(?:the\s+)?(?P<obj>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    r"(?:в|во|in|into|to)\s+(?:the\s+)?(?:(?:зел[её]н[а-я]*|green)\s+)?"
    r"(?:коробк[а-я]*|контейнер[а-я]*|корзин[а-я]*|ящик[а-я]*|box|bin|container)$",
    flags=re.IGNORECASE,
)
_BOX_NOVERB_RE = re.compile(
    rf"^(?:{_SINGLE_VERB}\s+)?(?:the\s+)?(?P<obj>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    r"(?:в|во|in|into|to)\s+(?:the\s+)?(?:(?:зел[её]н[а-я]*|green)\s+)?"
    r"(?:коробк[а-я]*|контейнер[а-я]*|корзин[а-я]*|ящик[а-я]*|box|bin|container)$",
    flags=re.IGNORECASE,
)
_ZONE_FULLMATCH_RE = re.compile(
    rf"^{_SINGLE_VERB}\s+(?:the\s+)?(?P<obj>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    rf"(?:(?:в|во|на|по|to|in|into)\s+)?(?:the\s+)?(?P<zone>{_ZONE_GROUP})"
    r"(?:\s+(?:зон[а-я]*|сторон[а-я]*|област[а-я]*|zone|side|area))?$",
    flags=re.IGNORECASE,
)
_ZONE_NOVERB_RE = re.compile(
    rf"^(?:{_SINGLE_VERB}\s+)?(?:the\s+)?(?P<obj>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    rf"(?:(?:в|во|на|по|to|in|into)\s+)?(?:the\s+)?(?P<zone>{_ZONE_GROUP})"
    r"(?:\s+(?:зон[а-я]*|сторон[а-я]*|област[а-я]*|zone|side|area))?$",
    flags=re.IGNORECASE,
)
_STACK_FULLMATCH_RE = re.compile(
    rf"^{_SINGLE_VERB}\s+(?:the\s+)?(?P<upper>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    r"(?:на|поверх|сверху(?:\s+на)?|on(?:\s+top\s+of)?|onto|over)\s+"
    rf"(?:the\s+)?(?P<support>{_COLOR_GROUP}){_CUBE_NOUN}$",
    flags=re.IGNORECASE,
)
_STACK_NOVERB_RE = re.compile(
    rf"^(?:{_SINGLE_VERB}\s+)?(?:the\s+)?(?P<upper>{_COLOR_GROUP}){_CUBE_NOUN}\s+"
    r"(?:на|поверх|сверху(?:\s+на)?|on(?:\s+top\s+of)?|onto|over)\s+"
    rf"(?:the\s+)?(?P<support>{_COLOR_GROUP}){_CUBE_NOUN}$",
    flags=re.IGNORECASE,
)
_SEQUENCE_SPLIT_RE = re.compile(
    r"\s*(?:,\s*(?:а\s+потом|и\s+потом|а\s+затем|и\s+затем|потом|затем|после\s+этого|и|then|and\s+then|and)"
    r"|;\s*"
    r"|\b(?:а\s+потом|и\s+потом|а\s+затем|и\s+затем|после\s+этого|потом|затем|and\s+then|then|и|and)\b)\s*",
    flags=re.IGNORECASE,
)


def _canonical_color(token: str) -> str | None:
    for color, pat in _COLOR_PATTERNS:
        if pat.fullmatch(token.strip()):
            return color
    return None


def _canonical_zone(token: str) -> str | None:
    for zone, pat in _ZONE_PATTERNS:
        if pat.fullmatch(token.strip()):
            return zone
    return None


def has_negated_instruction(instruction: str) -> bool:
    """Return True when the instruction forbids/negates manipulation."""
    return bool(_NEGATION_RE.search(str(instruction or "").strip()))


def _extract_single_goal(clause: str, *, allow_omitted_verb: bool = False) -> tuple[str | None, str | None]:
    normalized = _TRAILING_TOOL_HINT_RE.sub("", str(clause or "").strip())
    normalized = re.sub(r"\s+", " ", normalized).strip().rstrip(".!")
    if not normalized or has_negated_instruction(normalized):
        return None, None

    box_re = _BOX_NOVERB_RE if allow_omitted_verb else _BOX_FULLMATCH_RE
    stack_re = _STACK_NOVERB_RE if allow_omitted_verb else _STACK_FULLMATCH_RE
    zone_re = _ZONE_NOVERB_RE if allow_omitted_verb else _ZONE_FULLMATCH_RE

    m_box = box_re.fullmatch(normalized)
    if m_box:
        obj = _canonical_color(m_box.group("obj"))
        return (obj, "box") if obj is not None else (None, None)

    m_stack = stack_re.fullmatch(normalized)
    if m_stack:
        upper = _canonical_color(m_stack.group("upper"))
        support = _canonical_color(m_stack.group("support"))
        if upper is not None and support is not None and upper != support:
            return upper, f"stack:{support}"
        return None, None

    m_zone = zone_re.fullmatch(normalized)
    if m_zone:
        obj = _canonical_color(m_zone.group("obj"))
        zone = _canonical_zone(m_zone.group("zone"))
        if obj is not None and zone is not None:
            return obj, zone
        return None, None

    return None, None


def extract_aruco_goal(instruction: str) -> tuple[str | None, str | None]:
    """Strictly fullmatch a single-clause positive box, zone, or stack instruction."""
    raw = str(instruction or "").strip()
    if not raw or has_negated_instruction(raw):
        return None, None
    return _extract_single_goal(raw, allow_omitted_verb=False)


def extract_aruco_goals(instruction: str) -> list[tuple[str, str]]:
    """Extract 1..4 strictly verifiable goals from single-clause or explicit sequential instructions."""
    raw = str(instruction or "").strip()
    if not raw or has_negated_instruction(raw):
        return []
    single = _extract_single_goal(raw, allow_omitted_verb=False)
    if single[0] is not None and single[1] is not None:
        return [(single[0], single[1])]

    clauses = [c.strip() for c in _SEQUENCE_SPLIT_RE.split(raw) if c and c.strip()]
    if len(clauses) < 2 or len(clauses) > 4:
        return []

    goals: list[tuple[str, str]] = []
    seen_objects: set[str] = set()
    box_count = 0
    for idx, clause in enumerate(clauses):
        obj, dest = _extract_single_goal(clause, allow_omitted_verb=(idx > 0))
        if obj is None or dest is None:
            return []
        if obj in seen_objects:
            return []
        seen_objects.add(obj)
        if dest == "box":
            box_count += 1
            if box_count > 1:
                return []
        goals.append((obj, dest))
    return goals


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
        else (goal_override if goal_override is not None else extract_aruco_goal(instruction))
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

    def parse_goal(
        self,
        *,
        instruction: str,
        remaining_timeout_s: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Parse arbitrary RU/EN user phrasing into a structured verifiable goal via text-only VLM call."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        if remaining_timeout_s <= 0:
            raise PlannerTransportError("timeout_exceeded", "episode deadline exceeded before goal_parse call")
        req_timeout = max(0.001, min(self.config.timeout_s, remaining_timeout_s))
        body = {
            "model": self.config.model,
            "temperature": 0.0,
            "max_tokens": 160,
            "messages": [
                {"role": "system", "content": GOAL_PARSE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({"instruction": instruction}, ensure_ascii=False)},
            ],
        }
        t0 = time.monotonic()
        entry: dict[str, Any] = {
            "role": "goal_parse",
            "model": self.config.model,
            "attempt": 1,
            "is_repair": False,
            "frame_attached": False,
            "status": "pending",
            "usage": None,
        }
        self.call_history.append(entry)
        try:
            raw = self._transport(url, body, self._headers(), req_timeout)
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "transport_error"
            entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            raise PlannerTransportError("vlm_transport_error", describe_transport_error(exc)) from exc

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        entry["latency_ms"] = latency_ms
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if isinstance(usage, dict):
            entry["usage"] = dict(usage)
        try:
            choices = raw.get("choices") if isinstance(raw, dict) else None
            first = choices[0] if isinstance(choices, list) and choices else None
            msg = first.get("message") if isinstance(first, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ValueError("goal_parse response content is empty")
            parsed = _parse_goal_json(_extract_json_object(content))
        except (ValueError, json.JSONDecodeError) as exc:
            entry["status"] = "invalid_output"
            raise ValueError(str(exc)) from exc

        entry["status"] = "ok"
        meta = {
            "model": self.config.model,
            "attempts_made": 1,
            "format_repairs": 0,
            "latency_ms": latency_ms,
            "usage": entry["usage"],
            "frame_attached": False,
        }
        return parsed, meta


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

    parsed_goals: list[tuple[str, str]] = extract_aruco_goals(instruction)
    if not parsed_goals and hasattr(client, "parse_goal"):
        rem_gp = limits.timeout_s - (time.monotonic() - start_mono)
        _phase("role_goal_parse", 0, "Разбор цели команды через VLM (goal_parse)")
        try:
            g_obj, g_meta = client.parse_goal(instruction=instruction, remaining_timeout_s=rem_gp)
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": 0,
                    "role": "goal_parse",
                    "model": g_meta["model"],
                    "latency_ms": g_meta["latency_ms"],
                    "attempts_made": g_meta["attempts_made"],
                    "format_repairs": g_meta["format_repairs"],
                    "frame_attached": False,
                    "frame_camera": None,
                    "usage": g_meta["usage"],
                    "input_summary": {"instruction": instruction, "regex_goals": []},
                    "output": g_obj,
                }
            )
            if g_obj["kind"] == "negated":
                return _finish(
                    False,
                    "negated_instruction",
                    f"VLM goal_parse определил запрет действия ({g_obj.get('reason') or 'negated'}); манипулятор остановлен до движения.",
                    verify_payload={
                        "status": "unsatisfied",
                        "goal_satisfied": False,
                        "source": "goal_parse",
                        "detail": "Команда содержит отрицание/запрет действия; движения не выполнялись.",
                    },
                    report_status="stopped",
                    headline_override="Команда отклонена до запуска (отрицание / запрет действия)",
                )
            if g_obj["kind"] in {"box", "zone", "stack", "other"}:
                if g_obj["kind"] == "other":
                    proposed_str = f"other ({g_obj.get('reason') or 'нестандартная/составная команда'})"
                else:
                    proposed_str = (
                        f"{g_obj['object_id']} → box"
                        if g_obj["kind"] == "box"
                        else f"{g_obj['object_id']} → {g_obj['destination']}"
                        if g_obj["kind"] == "zone"
                        else f"{g_obj['object_id']} на {g_obj['support_id']}"
                    )
                return _finish(
                    False,
                    "goal_confirmation_required",
                    f"Команда неоднозначна или составная ({proposed_str}). "
                    "Уточните односоставную команду с конкретным кубиком (красный/зелёный/синий/жёлтый) "
                    "и местом назначения (коробка, left/center/right или опорный кубик) до запуска.",
                    verify_payload={
                        "status": "unverified",
                        "goal_satisfied": False,
                        "source": "goal_parse",
                        "proposed_goal": g_obj,
                        "detail": f"Требуется подтверждение цели до движения ({proposed_str}).",
                    },
                    report_status="stopped",
                    headline_override="Требуется уточнение цели до запуска (движения не выполнялись)",
                )
        except PlannerTransportError as exc:
            reason_code = "timeout_exceeded" if exc.code == "timeout_exceeded" else "vlm_transport_error"
            detail = str(exc).strip()[:200]
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": 0,
                    "role": "goal_parse",
                    "status": "failed",
                    "reason": reason_code,
                    "model": client.config.model,
                    "error_code": exc.code,
                    "error_detail": detail,
                    "attempts_made": 1,
                    "format_repairs": 0,
                    "output": None,
                }
            )
            return _finish(False, reason_code, f"Сбой API/сети на разборе цели: {detail}")
        except Exception as exc:  # noqa: BLE001
            detail = str(exc).strip()[:180]
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": 0,
                    "role": "goal_parse",
                    "status": "failed",
                    "reason": "invalid_goal_parse",
                    "model": client.config.model,
                    "error_code": "invalid_goal_parse",
                    "error_detail": detail,
                    "attempts_made": 1,
                    "format_repairs": 0,
                    "output": None,
                }
            )
            return _finish(
                False,
                "invalid_goal_parse",
                f"Ошибка разбора цели команды (движения не выполнялись): {detail}",
                verify_payload={
                    "status": "unverified",
                    "goal_satisfied": False,
                    "source": "goal_parse",
                    "detail": detail,
                },
                report_status="stopped",
                headline_override="Ошибка разбора цели команды (движение остановлено)",
            )

    while True:
        remaining_s = limits.timeout_s - (time.monotonic() - start_mono)
        if remaining_s <= 0:
            return _finish(False, "timeout_exceeded")
        if actions_executed >= limits.max_actions:
            return _finish(False, "action_budget_exhausted", f"Исчерпан лимит шагов ({limits.max_actions}).")

        _phase("planning", actions_executed + 1, "Выбор следующего инструмента VLM")
        frame_url = _fetch_frame_url()
        payload = {
            "instruction": instruction,
            "obs_seq": obs_seq,
            "scene_state": current_obs,
            "recent_steps": recent_steps[-6:],
            "budgets": {
                "remaining_actions": limits.max_actions - actions_executed,
                "remaining_pick_attempts": max(0, limits.max_pick_attempts - pick_attempts),
            },
            "allowed_tools": [spec.to_dict() for spec in allowed_map.values()],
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
                    "status": "failed",
                    "reason": reason_code,
                    "model": client.config.model,
                    "error_code": exc.code,
                    "error_detail": detail,
                    "attempts_made": 1,
                    "format_repairs": 0,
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
                    "status": "failed",
                    "reason": "invalid_role_output",
                    "model": client.config.model,
                    "error_code": "invalid_vlm_output",
                    "error_detail": str(exc)[:180],
                    "attempts_made": 1,
                    "format_repairs": 0,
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
                "model": meta["model"],
                "latency_ms": meta["latency_ms"],
                "attempts_made": meta["attempts_made"],
                "format_repairs": meta["format_repairs"],
                "frame_attached": meta["frame_attached"],
                "frame_camera": client.config.frame_mode if meta["frame_attached"] else None,
                "usage": meta["usage"],
                "input_summary": {
                    "instruction": instruction,
                    "parsed_goals": [{"object": o, "destination": d} for o, d in parsed_goals],
                    "obs_seq": obs_seq,
                    "budgets": payload["budgets"],
                    "allowed_tools_count": len(allowed_map),
                    "recent_steps_count": len(payload["recent_steps"]),
                },
                "output": {"type": kind, **decision},
            }
        )

        if kind == "finish":
            model_summary = str(decision.get("summary") or "").strip()
            if not bool(decision["success"]):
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
            _phase("post_verify", actions_executed, "Независимая проверка результата на свежем состоянии")
            fresh_obs = _refresh_obs()
            verified_ok, ver_reason, ver_info = _verify_open_tool_finish(
                instruction=instruction,
                plugin=plugin,
                allowed_map=all_specs_map,
                actions_executed=actions_executed,
                fresh_obs=fresh_obs,
                goals_override=parsed_goals if parsed_goals else None,
            )
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "verify_check",
                    "step": actions_executed,
                    "obs_seq": obs_seq,
                    "verify": ver_info,
                }
            )
            if verified_ok:
                return _finish(
                    True,
                    ver_reason,
                    model_summary or f"Независимая проверка подтвердила: {ver_info.get('detail', 'ok')}.",
                    verify_payload=ver_info,
                )
            detail = str(ver_info.get("detail") or "Итог не подтверждён.")
            expl = f"Модель сообщила о завершении ({model_summary or decision['reason']}), но независимая проверка не подтвердила результат: {detail}"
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
        _phase("executing", step_num, f"Выполнение {tool_name} в MuJoCo", tool_call={"tool": tool_name, "arguments": tool_args})
        t_exec = time.monotonic()
        res = plugin.invoke_tool(tool_name, tool_args)
        exec_ms = round((time.monotonic() - t_exec) * 1000.0, 2)

        actions_executed += 1
        if tool_name in {"pick", "grip"}:
            pick_attempts += 1
        steps_taken.append(f"{step_num}:{tool_name}({res.status})")

        _phase("post_observe", step_num, "Обновление наблюдения после шага")
        _refresh_obs()

        err_dict = res.error.to_dict() if res.error is not None else None
        recent_steps.append(
            {
                "step": step_num,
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
        if tool_name in {"pick", "grip"} and not res.success and pick_attempts >= limits.max_pick_attempts:
            return _finish(False, "pick_budget_exhausted", f"Исчерпан лимит попыток захвата ({limits.max_pick_attempts}).")
