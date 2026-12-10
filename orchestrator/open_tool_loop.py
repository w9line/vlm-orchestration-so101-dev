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
from .roles.contracts import (
    MissionAssessment,
    RecoveryDecision,
    StepAssessment,
    SubtaskAssessment,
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
    "You are Role 1 (decompose) of the 6-role SO-101 tabletop robotic arm orchestrator.\n"
    "Your job is to decompose ANY Russian or English user instruction into an ordered list of verifiable tabletop subtasks.\n"
    "Available cubes on the table: red, green, blue, yellow. ONLY ONE tray/box exists on the scene: the GREEN box/container (`box`).\n"
    "Available verifiable subtask kinds:\n"
    '- "box": put a specific cube (`object_id`) into the GREEN box/bin/container (`destination="box"`, `support_id=null`).\n'
    '- "zone": move/place a specific cube (`object_id`) into a table zone (`destination="left"|"center"|"right"|"left_front"|"center_front"|"right_front"|"left_middle"|"center_middle"|"right_middle"|"left_back"|"center_back"|"right_back"`, `support_id=null`).\n'
    '  Depth orientation in the table view (robot base is at the BACK/FAR side, camera is at the FRONT/VIEWER edge):\n'
    '  * Use `"left"` / `"center"` / `"right"` for plain directions OR foreground/forward moves ("вперёд", "ближе к камере", "на передний край", "forward") because `center` (`v=0.90`) is the clear foreground row in front of the cubes.\n'
    '  * In `sector` naming, `*_back` (`left_back`, `center_back`, `right_back`) is the FOREGROUND edge closer to the camera, whereas `*_front` (`left_front`, `center_front`, `right_front`) is the BACK row right next to the robot base ("назад к роботу", "вглубь к базе"). NEVER map "вперёд" / "forward" to `*_front`!\n'
    '- "stack": place one specific cube (`object_id`) on top of another cube (`support_id`, `destination=null`).\n'
    "Rules:\n"
    '- If the instruction forbids or negates touching/moving cubes (e.g. "не трогай", "запрещаю", "оставь кубик в покое", "do not move", "leave every cube alone"), return status="negated" with subtasks=[].\n'
    '- If the instruction asks to put a cube into a NON-GREEN box/container (e.g. "в красную коробку", "в синий контейнер", "red box", "blue bin") or references a non-existent object color (e.g. purple/white cube) that does not match `visible_objects`, return status="unsupported" with subtasks=[].\n'
    '- If the instruction is ambiguous about which cube to move or where to put it (e.g. "положи кубик рядом с жёлтым кубиком" without specifying which cube), return status="ambiguous" with subtasks=[].\n'
    '- If the instruction requests an unsupported free-form motion without a box/zone/stack goal (e.g. "подними руку", "помаши"), return status="unsupported" with subtasks=[].\n'
    "- If the instruction contains 1 to 6 clear sequential tasks (connected by 'и', 'а потом', 'затем', commas, 'and', 'then', etc.), decompose ALL of them in exact user order into `subtasks` (s1, s2, ...) and return status=\"ok\".\n"
    "- NEVER drop later subtasks. NEVER substitute a different cube color than requested.\n"
    "Return EXACTLY ONE JSON object with NO extra text:\n"
    '{"status":"ok"|"negated"|"ambiguous"|"unsupported","subtasks":[{"subtask_id":"s1","kind":"box"|"zone"|"stack","object_id":"red"|"green"|"blue"|"yellow","destination":"box"|"left"|"center"|"right"|"left_front"|"center_front"|"right_front"|"left_middle"|"center_middle"|"right_middle"|"left_back"|"center_back"|"right_back"|null,"support_id":"red"|"green"|"blue"|"yellow"|null,"description":"<short description>"}],"reason":"<short explanation>"}'
)

ARUCO_TOOL_PLAN_PROMPT = (
    "You are Role 2 (tool_plan) of the 6-role SO-101 tabletop robotic arm orchestrator.\n"
    "Plan 1 to 4 sequential robot tool calls from `allowed_tools` to accomplish `active_subtask`.\n"
    "Return EXACTLY ONE JSON object with NO extra text:\n"
    '{"status":"ok"|"stop","subtask_id":"<id>","steps":[{"tool":"<name>","arguments":{...},"rationale":"<short reason>"}],"reason":"<snake_case>"}\n'
    "Rules:\n"
    "- Echo `subtask_id` from `active_subtask.subtask_id` EXACTLY.\n"
    "- Match each tool's JSON Schema strictly (argument names, enums, numeric bounds, no extra keys).\n"
    "- If `scene_state.calibrated` is false and `calibrate` is in `allowed_tools`, make `calibrate({})` your first step.\n"
    "- If empty-handed and calibrated, plan `pick` then placement; if already holding the target cube, plan placement directly.\n"
    "- For `zone` (`left`/`center`/`right`), prefer `place_left`, `place_center`, or `place_right` over arbitrary `place_in_sector`; for explicit 3x3 sector names (`left_front`, `left_middle`, `right_back`, etc.), call `place_in_sector(sector=...)`.\n"
    "- For `stack`, pick `object_id` then call `stack_cube(target_object_id=support_id)` or `place(target_id=support_id)`.\n"
    "- For `box`, pick `object_id` then call `place(target_id=\"box\")`.\n"
    "- If `replan_reason` mentions `TARGET_UNREACHABLE` or `LOCALIZATION_FAILED`, plan `home({})` FIRST before retrying.\n"
    "- NEVER call `home({})` while holding a cube (`scene_state.held_object_id != null`) after `ZONE_OCCUPIED` or `PLACEMENT_FAILED`; instead place at a clear sector matching `active_subtask` or call `release({})` cleanly over a free spot.\n"
    "- Return status='stop' with steps=[] ONLY if infeasible or out of remaining budgets."
)

ARUCO_STEP_VERIFY_PROMPT = (
    "You are Role 3 (step_verify) of the 6-role SO-101 orchestrator.\n"
    "Evaluate the executed tool call using `executed_call`, `plugin_result`, `state_before`, `state_after`, and any attached camera PNG.\n"
    "Return EXACTLY ONE JSON object with NO extra text and exact keys:\n"
    '{"status":"passed"|"failed"|"uncertain","reason_code":"<snake_case>","evidence":["..."],"state_matches_expected":true|false}\n'
    "Rules:\n"
    "- If `plugin_result.success` is false, you MUST return status='failed' and state_matches_expected=false.\n"
    "- IMPORTANT for `stack_cube` or `observe` on a stacked cube: `state_after.objects` projects front-camera detections onto the tabletop plane (`z=15mm`), so an upper cube resting at `z=45mm` ALWAYS shifts ~5-8cm in `-X` in `world_xy_m`/`region` relative to `support_id`! That projection offset is normal physics, NOT a conflict or `uncertain`. Also an intermediate `release_action_ok=false` contact warning inside `plugin_result` is normal if `plugin_result.output.placement_verified` is true and `state_after.gripper_released` is true — return `status='passed'`, `state_matches_expected=true`.\n"
    "- Use lowercase snake_case for `reason_code` (e.g. `step_ok`, `grasp_failed`, `target_unreachable`).\n"
    "- Provide 1 to 3 concise strings in `evidence` (<120 chars each; mention visual camera check if image attached)."
)

ARUCO_RECOVERY_PROMPT = (
    "You are Role 4 (recovery) of the 6-role SO-101 orchestrator.\n"
    "A robot step failed. Recommend bounded recovery from `error_code`, `retryable`, `failed_call`, `step_assessment`, `state_after`, `consecutive_same_errors`, and remaining budgets.\n"
    "Return EXACTLY ONE JSON object with NO extra text and exact keys:\n"
    '{"action":"retry_step"|"replan_subtask"|"escalate"|"stop","reason_code":"<snake_case>","suggested_tool_hint":null|"<tool_name>"}\n'
    "Rules:\n"
    "- For the FIRST `TARGET_UNREACHABLE` or `LOCALIZATION_FAILED`, choose `replan_subtask` with `suggested_tool_hint=\"home\"`.\n"
    "- If `error_code` is `TARGET_UNREACHABLE` or `LOCALIZATION_FAILED` and `consecutive_same_errors >= 2`, return `action=\"stop\"` (target is genuinely unreachable).\n"
    "- For `GRASP_FAILED`, `PLACEMENT_FAILED`, or `OBJECT_NOT_FOUND` while budgets remain, choose `replan_subtask` (with hint e.g. `pick`, `observe`, or `place`).\n"
    "- For `ZONE_OCCUPIED` (`retryable=false`), return `action=\"escalate\"` (do NOT suggest `home` while holding a cube!) unless a different clear sector (`suggested_tool_hint=\"place_center\"`) applies.\n"
    "- Never propose `retry_step` for placement when `state_after.held_object_id` is null (`replan_subtask` to `pick` instead).\n"
    "- Never claim or stop with `task_already_completed` / completion in Role 4; only independent physical verification confirms completion. If placement returned an error even though the cube looks close to target, return `action=\"replan_subtask\"` (with hint `observe` or `pick`).\n"
    "- If remaining pick/action budget is exhausted or failure is fatal, return `action=\"stop\"`."
)

ARUCO_SUBTASK_VERIFY_PROMPT = (
    "You are Role 6 (subtask_verify) of the 6-role SO-101 orchestrator.\n"
    "Assess whether `active_subtask` is physically complete using `independent_verify` and fresh `scene_state`.\n"
    "Return EXACTLY ONE JSON object with NO extra text and exact keys:\n"
    '{"decision":"complete"|"continue"|"escalate","reason_code":"<snake_case>","unmet_condition":null|"<short reason>"}\n'
    "Rules:\n"
    "- Return `decision=\"complete\"` ONLY when `independent_verify.goal_satisfied` is true and `scene_state.gripper_released` is true.\n"
    "- Otherwise return `decision=\"continue\"` (more tool steps / replan needed) if budget allows, or `escalate` if infeasible."
)

ARUCO_MISSION_VERIFY_PROMPT = (
    "You are Role 5 (mission_verify) of the 6-role SO-101 orchestrator.\n"
    "Perform the final outer-loop verification of the entire user `instruction` using `mission_verify_summary`, `confirmed_subtasks`, `pending_subtasks`, and `final_scene_state`.\n"
    "Return EXACTLY ONE JSON object with NO extra text and exact keys:\n"
    '{"decision":"complete"|"replan_task"|"stop","reason_code":"<snake_case>","summary":"<short explanation>"}\n'
    "Rules:\n"
    "- Return `decision=\"complete\"` ONLY when `mission_verify_summary.goal_satisfied` is true and `pending_subtasks` is empty.\n"
    "- If any subtask was disturbed or remains pending and `remaining_task_replans > 0`, return `replan_task`; otherwise return `stop`."
)

_CUBE_IDS = frozenset({"red", "green", "blue", "yellow"})
_ZONE_IDS = frozenset(
    {
        "left",
        "center",
        "right",
        "left_front",
        "center_front",
        "right_front",
        "left_middle",
        "center_middle",
        "right_middle",
        "left_back",
        "center_back",
        "right_back",
    }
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
                raise ValueError(f"subtasks[{idx}] kind='zone' requires destination in supported table zones and support_id=null")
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
        vp_props = allowed_map["verify_placement"].input_schema.get("properties")
        vp_args = {"object_id": expected_obj} if isinstance(vp_props, dict) and "object_id" in vp_props else {}
        ver_res = plugin.invoke_tool("verify_placement", vp_args)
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

    if expected_obj is not None and expected_dest in _ZONE_IDS and "verify_zone" in allowed_map:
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
    """Bounded execution limits for 6-role open-tool VLM runs."""

    max_actions: int = 16
    max_pick_attempts: int = 10
    max_format_repairs: int = 1
    max_tool_replans_per_subtask: int = 10
    max_task_replans: int = 2
    max_uncertain_rechecks: int = 1
    timeout_s: float = 600.0


def _parse_open_decision(raw: dict[str, Any]) -> dict[str, Any]:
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
        return {"type": "tool_call", "tool": tool.strip(), "arguments": dict(arguments), "rationale": rationale}
    if dtype == "finish":
        success = raw.get("success")
        if not isinstance(success, bool):
            raise ValueError("finish.success must be a boolean")
        reason = sanitize_code(str(raw.get("reason") or ("goal_satisfied" if success else "stopped")), "stopped")
        summary = str(raw.get("summary") or "").strip()[:240]
        return {"type": "finish", "success": success, "reason": reason, "summary": summary}
    raise ValueError("Decision.type must be 'tool_call' or 'finish'")


def _parse_aruco_tool_plan(
    raw: dict[str, Any], *, expected_subtask_id: str | None = None
) -> dict[str, Any]:
    """Strictly validate Role 2 (tool_plan) JSON output for ArUco tools."""
    if not isinstance(raw, dict):
        raise ValueError("tool_plan output must be a JSON object")
    expected_top = {"status", "subtask_id", "steps", "reason"}
    if set(raw.keys()) != expected_top:
        raise ValueError(f"tool_plan keys must match {sorted(expected_top)}, got {sorted(raw.keys())}")
    status = raw.get("status")
    if not isinstance(status, str) or status not in {"ok", "stop"}:
        raise ValueError(f"Unsupported tool_plan.status: {status!r}")
    subtask_id = raw.get("subtask_id")
    if not isinstance(subtask_id, str) or not subtask_id.strip():
        raise ValueError("tool_plan.subtask_id must be a nonempty string")
    if expected_subtask_id is not None and subtask_id.strip()[:64] != expected_subtask_id:
        raise ValueError(f"tool_plan.subtask_id must equal active_subtask.subtask_id ({expected_subtask_id!r}), got {subtask_id!r}")
    raw_reason = raw.get("reason")
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raise ValueError("tool_plan.reason must be a nonempty string")
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError("tool_plan.steps must be a list")
    if status == "stop" and len(raw_steps) != 0:
        raise ValueError("tool_plan.status='stop' requires steps=[]")
    if status == "ok" and not (1 <= len(raw_steps) <= 4):
        raise ValueError(f"tool_plan.status='ok' requires 1..4 steps, got {len(raw_steps)}")

    expected_step_keys = {"tool", "arguments", "rationale"}
    steps: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            raise ValueError(f"tool_plan.steps[{idx}] must be a JSON object")
        if set(item.keys()) != expected_step_keys:
            raise ValueError(
                f"tool_plan.steps[{idx}] keys must match {sorted(expected_step_keys)}, got {sorted(item.keys())}"
            )
        tool = item.get("tool")
        arguments = item.get("arguments")
        rationale = item.get("rationale")
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError(f"tool_plan.steps[{idx}].tool must be a nonempty string")
        if not isinstance(arguments, dict):
            raise ValueError(f"tool_plan.steps[{idx}].arguments must be a JSON object")
        if not isinstance(rationale, str):
            raise ValueError(f"tool_plan.steps[{idx}].rationale must be a string")
        steps.append(
            {
                "tool": tool.strip(),
                "arguments": dict(arguments),
                "rationale": rationale.strip()[:200],
            }
        )
    return {
        "status": status,
        "subtask_id": subtask_id.strip()[:64],
        "steps": steps,
        "reason": sanitize_code(raw_reason, "planned"),
    }


def _parse_step_verify_json(raw: dict[str, Any]) -> dict[str, Any]:
    return StepAssessment.from_dict(raw).to_dict()


def _parse_recovery_json(raw: dict[str, Any]) -> dict[str, Any]:
    return RecoveryDecision.from_dict(raw).to_dict()


def _parse_subtask_verify_json(raw: dict[str, Any]) -> dict[str, Any]:
    return SubtaskAssessment.from_dict(raw).to_dict()


def _parse_mission_verify_json(raw: dict[str, Any]) -> dict[str, Any]:
    return MissionAssessment.from_dict(raw).to_dict()


DEFAULT_ARUCO_ROLE_MODELS: dict[str, str] = {
    "decompose": "deepseek/deepseek-v4.1-flash",
    "tool_plan": "openai/gpt-5.6-luna",
    "step_verify": "anthropic/claude-haiku-5.5",
    "recovery": "deepseek/deepseek-v4.1-flash",
    "subtask_verify": "deepseek/deepseek-v4.1-flash",
    "mission_verify": "deepseek/deepseek-v4.1-flash",
}


class OpenToolVLMClient:
    """Stateless single-turn OpenAI-compatible VLM client supporting all 6 orchestrator roles."""

    def __init__(
        self,
        config: VLMConfig,
        *,
        transport: TransportFn | None = None,
        role_models: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or _default_http_post
        self.call_history: list[dict[str, Any]] = []
        self.role_models: dict[str, str] = {
            str(k): str(v).strip()
            for k, v in (role_models or {}).items()
            if isinstance(k, str) and isinstance(v, str) and str(v).strip()
        }

    def model_for(self, role: str) -> str:
        """Resolve per-role model override or default configured model."""
        return self.role_models.get(role) or self.config.model

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.auth_mode == "bearer" and self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def decide_role(
        self,
        *,
        role: str,
        system_prompt: str,
        payload: dict[str, Any],
        validator: Callable[[dict[str, Any]], dict[str, Any]],
        frame_data_url: str | None = None,
        remaining_timeout_s: float,
        max_format_repairs: int = 1,
        max_tokens: int = 450,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one stateless single-turn JSON role call with repair retries and optional image."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        model_name = self.model_for(role)
        allowed_attempts = 1 + max(0, int(max_format_repairs))
        repair_err: str | None = None
        total_latency_ms = 0.0
        merged_usage: dict[str, Any] | None = None
        last_exc: Exception | None = None
        raw_responses: list[str] = []
        start_mono = time.monotonic()

        for attempt in range(allowed_attempts):
            rem = remaining_timeout_s - (time.monotonic() - start_mono)
            if rem <= 0.5:
                raise PlannerTransportError("timeout_exceeded", f"episode deadline exceeded before {role} call")
            req_timeout = max(0.5, min(self.config.timeout_s, rem))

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
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": self.config.temperature,
                "max_tokens": max(max_tokens, int(self.config.max_tokens)),
            }

            entry: dict[str, Any] = {
                "role": role,
                "model": model_name,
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
                    raise ValueError(f"{role} VLM response missing choices[0]")
                msg = choices[0].get("message")
                if not isinstance(msg, dict):
                    raise ValueError(f"{role} VLM response missing choice.message")
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"{role} VLM response content is empty (output ONLY the final JSON object without verbose reasoning)"
                    )
                entry["raw_output"] = content
                raw_responses.append(content)
                parsed_obj = _extract_json_object(content)
                validated = validator(parsed_obj)
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                entry["status"] = "invalid_output"
                if attempt + 1 < allowed_attempts:
                    repair_err = str(exc)
                    continue
                raise ValueError(str(exc)) from exc

            entry["status"] = "ok"
            meta = {
                "model": model_name,
                "attempts_made": attempt + 1,
                "format_repairs": attempt,
                "latency_ms": round(total_latency_ms, 2),
                "usage": merged_usage,
                "frame_attached": frame_data_url is not None,
                "raw_output": content,
                "raw_responses": raw_responses,
            }
            return validated, meta

        raise ValueError(str(last_exc or f"invalid_{role}_output"))

    def decide(
        self,
        *,
        payload: dict[str, Any],
        frame_data_url: str | None,
        remaining_timeout_s: float,
        max_format_repairs: int = 1,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Legacy single-step helper kept compatible for direct callers."""
        parsed, meta = self.decide_role(
            role="open_vlm",
            system_prompt=OPEN_TOOL_SYSTEM_PROMPT,
            payload=payload,
            validator=_parse_open_decision,
            frame_data_url=frame_data_url,
            remaining_timeout_s=remaining_timeout_s,
            max_format_repairs=max_format_repairs,
            max_tokens=320,
        )
        dtype = parsed["type"]
        data = {k: v for k, v in parsed.items() if k != "type"}
        return dtype, data, meta

    def decompose_task(
        self,
        *,
        instruction: str,
        scene_state: dict[str, Any] | None,
        remaining_timeout_s: float,
        max_format_repairs: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Role 1 (decompose): decompose arbitrary RU/EN instruction into ordered subtasks via VLM."""
        visible_objects = [
            {"id": o.get("id"), "kind": o.get("kind")}
            for o in (scene_state.get("objects", []) if isinstance(scene_state, dict) else [])
            if isinstance(o, dict)
        ]
        return self.decide_role(
            role="decompose",
            system_prompt=TASK_DECOMPOSE_SYSTEM_PROMPT,
            payload={"instruction": instruction, "visible_objects": visible_objects},
            validator=_parse_decompose_json,
            frame_data_url=None,
            remaining_timeout_s=remaining_timeout_s,
            max_format_repairs=max_format_repairs,
            max_tokens=450,
        )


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

    def _call_role(
        role_name: str,
        *,
        system_prompt: str,
        payload: dict[str, Any],
        validator: Callable[[dict[str, Any]], dict[str, Any]],
        input_summary: dict[str, Any],
        subtask_id: str | None = None,
        attach_frame: bool = False,
        max_tokens: int = 450,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, str]:
        frame_url = _fetch_frame_url() if attach_frame else None
        frame_cam = client.config.frame_mode if frame_url is not None else None
        remaining_s = limits.timeout_s - (time.monotonic() - start_mono)
        model_for_role = client.model_for(role_name) if hasattr(client, "model_for") else client.config.model
        role_input_full = {
            "system_prompt": system_prompt,
            "payload": payload,
            "frame_attached": frame_url is not None,
            "frame_camera": frame_cam,
        }
        _phase(
            f"role_{role_name}",
            actions_executed,
            f"Вызов роли VLM ({role_name})",
            role=role_name,
            model=model_for_role,
            subtask_id=subtask_id,
            role_input=role_input_full,
            input_summary=input_summary,
        )
        hist_before = len(client.call_history) if hasattr(client, "call_history") else 0
        try:
            out_obj, meta = client.decide_role(
                role=role_name,
                system_prompt=system_prompt,
                payload=payload,
                validator=validator,
                frame_data_url=frame_url,
                remaining_timeout_s=remaining_s,
                max_format_repairs=limits.max_format_repairs,
                max_tokens=max_tokens,
            )
        except PlannerTransportError as exc:
            reason_code = "timeout_exceeded" if exc.code == "timeout_exceeded" else "vlm_transport_error"
            detail = str(exc).strip()[:200]
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": actions_executed,
                    "role": role_name,
                    "subtask_id": subtask_id,
                    "status": "failed",
                    "reason": reason_code,
                    "model": model_for_role,
                    "error_code": exc.code,
                    "error_detail": detail,
                    "attempts_made": 1,
                    "format_repairs": 0,
                    "frame_attached": frame_url is not None,
                    "frame_camera": frame_cam,
                    "input_summary": input_summary,
                    "role_input": role_input_full,
                    "raw_output": None,
                    "output": None,
                }
            )
            return None, None, reason_code, detail
        except Exception as exc:  # noqa: BLE001
            detail = str(exc).strip()[:180]
            err_reason = "invalid_goal_parse" if role_name == "decompose" else "invalid_role_output"
            new_hist = client.call_history[hist_before:] if hasattr(client, "call_history") else []
            last_raw = next((h.get("raw_output") for h in reversed(new_hist) if isinstance(h, dict) and h.get("raw_output")), None)
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "role_decision",
                    "step": actions_executed,
                    "role": role_name,
                    "subtask_id": subtask_id,
                    "status": "failed",
                    "reason": err_reason,
                    "model": model_for_role,
                    "error_code": err_reason,
                    "error_detail": detail,
                    "attempts_made": max(1, len(new_hist)),
                    "format_repairs": max(0, len(new_hist) - 1),
                    "frame_attached": frame_url is not None,
                    "frame_camera": frame_cam,
                    "input_summary": input_summary,
                    "role_input": role_input_full,
                    "raw_output": last_raw,
                    "output": None,
                }
            )
            return None, None, err_reason, detail

        _emit(
            {
                "run_id": run_id,
                "event_type": "role_decision",
                "step": actions_executed,
                "role": role_name,
                "subtask_id": subtask_id,
                "model": meta["model"],
                "latency_ms": meta["latency_ms"],
                "attempts_made": meta["attempts_made"],
                "format_repairs": meta["format_repairs"],
                "frame_attached": meta["frame_attached"],
                "frame_camera": frame_cam,
                "usage": meta["usage"],
                "input_summary": input_summary,
                "role_input": role_input_full,
                "raw_output": meta.get("raw_output"),
                "output": out_obj,
            }
        )
        return out_obj, meta, None, ""

    # Role 1 (decompose): VLM decomposes ANY RU/EN instruction into ordered verifiable subtasks.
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
    dec_obj, _, dec_err, dec_detail = _call_role(
        "decompose",
        system_prompt=TASK_DECOMPOSE_SYSTEM_PROMPT,
        payload={"instruction": instruction, "visible_objects": visible_objects_summary},
        validator=_parse_decompose_json,
        input_summary=decompose_input_summary,
        attach_frame=False,
        max_tokens=2048,
    )
    if dec_err is not None or dec_obj is None:
        if dec_err in {"timeout_exceeded", "vlm_transport_error"}:
            return _finish(False, dec_err, f"Сбой API/сети на Role 1 (decompose): {dec_detail}")
        return _finish(
            False,
            "invalid_goal_parse",
            f"Ошибка декомпозиции команды (Role 1 decompose, движения не выполнялись): {dec_detail}",
            verify_payload={
                "status": "unverified",
                "goal_satisfied": False,
                "source": "decompose",
                "detail": dec_detail,
            },
            report_status="stopped",
            headline_override="Ошибка декомпозиции команды (движение остановлено)",
        )

    if dec_obj["status"] == "negated":
        return _finish(
            False,
            "negated_instruction",
            f"Role 1 (decompose) определила запрет действия ({dec_obj.get('reason') or 'negated'}); манипулятор остановлен до движения.",
            verify_payload={
                "status": "unsatisfied",
                "goal_satisfied": False,
                "source": "decompose",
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
            f"Role 1 (decompose) запросила уточнение ({dec_obj['status']}: {reason_txt}). Движения не выполнялись.",
            verify_payload={
                "status": "unverified",
                "goal_satisfied": False,
                "source": "decompose",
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
            "obs_seq": obs_seq,
            "plan": _build_plan_payload("active", f"{len(subtasks)} подзадач(и) от Role 1 (decompose)"),
        }
    )

    _PLACEMENT_TOOLS = frozenset({"place", "place_left", "place_center", "place_right", "stack_cube"})
    completed_subtasks: list[dict[str, Any]] = []
    recovery_events_log: list[str] = []
    tool_replans_by_subtask: dict[str, int] = {}
    uncertain_rechecks_used = 0
    task_replans_used = 0
    allowed_tools_payload = [spec.to_dict() for spec in allowed_map.values()]

    def _run_inner_subtask(st_idx: int) -> tuple[str, str, str, dict[str, Any] | None]:
        nonlocal actions_executed, pick_attempts, uncertain_rechecks_used
        active_st = subtasks[st_idx]
        st_id = str(active_st["subtask_id"])
        st_goal = parsed_goals[st_idx]
        subtask_statuses[st_idx] = "running"
        _emit(
            {
                "run_id": run_id,
                "event_type": "plan_updated",
                "step": actions_executed,
                "obs_seq": obs_seq,
                "plan": _build_plan_payload("active", f"Выполнение {st_id}: {st_goal[0]} → {st_goal[1]}"),
            }
        )

        tool_queue: list[dict[str, Any]] = []
        replan_reason: str | None = None
        last_plan_meta: dict[str, Any] = {"latency_ms": 0.0}
        last_non_home_err: str | None = None
        consecutive_same_errors: int = 0

        while True:
            if limits.timeout_s - (time.monotonic() - start_mono) <= 0:
                return "stop", "timeout_exceeded", "Превышен общий лимит времени эпизода.", None
            if actions_executed >= limits.max_actions:
                return "stop", "action_budget_exhausted", f"Исчерпан лимит шагов ({limits.max_actions}).", None

            if not tool_queue:
                if replan_reason is not None:
                    used_tp = tool_replans_by_subtask.get(st_id, 0)
                    if used_tp >= limits.max_tool_replans_per_subtask:
                        return "stop", "tool_replan_budget_exhausted", f"Исчерпан лимит перепланирований для {st_id}.", None
                    tool_replans_by_subtask[st_id] = used_tp + 1

                _phase("planning", actions_executed + 1, f"Role 2 (tool_plan) для {st_id}")
                remaining_subtasks = subtasks[st_idx + 1 :]
                tp_payload = {
                    "instruction": instruction,
                    "active_subtask": active_st,
                    "completed_subtasks": completed_subtasks,
                    "remaining_subtasks": remaining_subtasks,
                    "obs_seq": obs_seq,
                    "replan_reason": replan_reason,
                    "scene_state": current_obs,
                    "recent_steps": recent_steps[-6:],
                    "budgets": {
                        "remaining_actions": limits.max_actions - actions_executed,
                        "remaining_pick_attempts": max(0, limits.max_pick_attempts - pick_attempts),
                    },
                    "allowed_tools": allowed_tools_payload,
                }
                tp_summary = {
                    "active_subtask": active_st,
                    "obs_seq": obs_seq,
                    "replan_reason": replan_reason,
                    "budgets": tp_payload["budgets"],
                    "allowed_tools_count": len(allowed_tools_payload),
                }
                tp_obj, tp_meta, tp_err, tp_detail = _call_role(
                    "tool_plan",
                    system_prompt=ARUCO_TOOL_PLAN_PROMPT,
                    payload=tp_payload,
                    validator=lambda raw, _st=st_id: _parse_aruco_tool_plan(raw, expected_subtask_id=_st),
                    input_summary=tp_summary,
                    subtask_id=st_id,
                    attach_frame=True,
                    max_tokens=2048,
                )
                if tp_err is not None or tp_obj is None:
                    return "stop", tp_err or "invalid_role_output", f"Ошибка Role 2 (tool_plan): {tp_detail}", None
                assert tp_meta is not None
                last_plan_meta = tp_meta
                if tp_obj["subtask_id"] != st_id:
                    return "stop", "stale_tool_plan", f"Role 2 (tool_plan) вернула subtask_id={tp_obj['subtask_id']} вместо {st_id}.", None
                if tp_obj["status"] == "stop":
                    stop_reason = sanitize_code(tp_obj["reason"], "planner_stopped")
                    if "already_completed" in stop_reason or "already_done" in stop_reason or "already_satisfied" in stop_reason:
                        sub_ok_now, _, sub_info_now = _verify_open_tool_finish(
                            instruction=instruction,
                            plugin=plugin,
                            allowed_map=all_specs_map,
                            actions_executed=actions_executed,
                            fresh_obs=_refresh_obs(),
                            goal_override=st_goal,
                        )
                        if sub_ok_now:
                            subtask_statuses[st_idx] = "completed"
                            if active_st not in completed_subtasks:
                                completed_subtasks.append(active_st)
                            return "complete", "subtask_verified", "", sub_info_now
                        if tool_replans_by_subtask.get(st_id, 0) < limits.max_tool_replans_per_subtask:
                            replan_reason = (
                                f"independent_verify_not_satisfied: {sub_info_now.get('detail')}; "
                                "do not stop with already_completed — physically verify or re-place."
                            )
                            continue
                        if actions_executed == 0:
                            return "stop", "unverified_finish", f"Role 2 (tool_plan) остановила {st_id} ({tp_obj['reason']}) при 0 действиях.", sub_info_now
                    return "stop", stop_reason, f"Role 2 (tool_plan) остановила {st_id}: {tp_obj['reason']}", None
                tool_queue = list(tp_obj["steps"])
                replan_reason = None

            planned = tool_queue.pop(0)
            tool_name = str(planned["tool"])
            tool_args = dict(planned["arguments"])
            if tool_name in {"pick", "grip"} and pick_attempts >= limits.max_pick_attempts:
                return "stop", "pick_budget_exhausted", f"Исчерпан лимит попыток захвата ({limits.max_pick_attempts}).", None

            _phase("validating", actions_executed + 1, f"Проверка схемы {tool_name}")
            try:
                validate_tool_call(ToolCall(tool=tool_name, arguments=tool_args), allowed_map)
            except ToolValidationError as exc:
                tool_queue.clear()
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
                replan_reason = f"invalid_arguments: {exc.code}"
                continue

            step_num = actions_executed + 1
            in_obs_seq = obs_seq
            pre_obs = current_obs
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
                    "planning_ms": last_plan_meta.get("latency_ms", 0.0),
                    "execution_ms": exec_ms,
                    "observation": current_obs,
                }
            )

            if tool_name in {"pick", "grip"} and not res.success and pick_attempts >= limits.max_pick_attempts:
                return "stop", "pick_budget_exhausted", f"Исчерпан лимит попыток захвата ({limits.max_pick_attempts}).", None

            # Role 3 (step_verify): Post-action visual & telemetry verification.
            sv_payload = {
                "active_subtask": active_st,
                "executed_call": {"tool": tool_name, "arguments": tool_args, "rationale": planned.get("rationale", "")},
                "plugin_result": {"success": res.success, "status": res.status, "output": res.output, "error": err_dict},
                "state_before": pre_obs,
                "state_after": current_obs,
            }
            sv_summary = {
                "step": step_num,
                "tool": tool_name,
                "arguments": tool_args,
                "plugin_success": res.success,
                "input_obs_seq": in_obs_seq,
                "output_obs_seq": obs_seq,
            }
            sv_obj, _, sv_err, sv_detail = _call_role(
                "step_verify",
                system_prompt=ARUCO_STEP_VERIFY_PROMPT,
                payload=sv_payload,
                validator=_parse_step_verify_json,
                input_summary=sv_summary,
                subtask_id=st_id,
                attach_frame=True,
                max_tokens=2048,
            )
            if sv_err is not None or sv_obj is None:
                return "stop", sv_err or "invalid_role_output", f"Ошибка Role 3 (step_verify): {sv_detail}", None

            if not res.success:
                effective_step_status = "failed"
            elif sv_obj["status"] == "uncertain":
                placement_ok_verified = (
                    tool_name in _PLACEMENT_TOOLS
                    and isinstance(res.output, dict)
                    and res.output.get("placement_verified") is True
                    and isinstance(current_obs, dict)
                    and current_obs.get("gripper_released") is True
                )
                if placement_ok_verified:
                    effective_step_status = "passed"
                elif uncertain_rechecks_used >= limits.max_uncertain_rechecks:
                    effective_step_status = "failed"
                else:
                    uncertain_rechecks_used += 1
                    fresh_step_obs = _refresh_obs()
                    sv_payload["state_after"] = current_obs
                    sv2_obj, _, sv2_err, sv2_detail = _call_role(
                        "step_verify",
                        system_prompt=ARUCO_STEP_VERIFY_PROMPT,
                        payload=sv_payload,
                        validator=_parse_step_verify_json,
                        input_summary={**sv_summary, "recheck": True, "obs_seq": obs_seq},
                        subtask_id=st_id,
                        attach_frame=True,
                        max_tokens=2048,
                    )
                    if sv2_err is not None or sv2_obj is None:
                        return "stop", sv2_err or "invalid_role_output", f"Ошибка повторной Role 3 (step_verify): {sv2_detail}", None
                    sv_obj = sv2_obj
                    effective_step_status = "passed" if sv2_obj["status"] == "passed" else "failed"
            else:
                effective_step_status = sv_obj["status"]

            # Role 4 (recovery): Bounded failure recovery advisor when step failed.
            if effective_step_status == "failed":
                tool_queue.clear()
                err_code = (err_dict or {}).get("code") or sanitize_code(sv_obj.get("reason_code"), "step_failed")
                consecutive_same_errors = (
                    consecutive_same_errors + 1 if err_code == last_non_home_err else 1
                )
                last_non_home_err = err_code
                retryable = bool((err_dict or {}).get("retryable", False))
                rec_payload = {
                    "active_subtask": active_st,
                    "obs_seq": obs_seq,
                    "error_code": err_code,
                    "consecutive_same_errors": consecutive_same_errors,
                    "retryable": retryable,
                    "failed_call": {"tool": tool_name, "arguments": tool_args},
                    "step_assessment": sv_obj,
                    "state_after": current_obs,
                    "remaining_actions": max(0, limits.max_actions - actions_executed),
                    "remaining_pick_attempts": max(0, limits.max_pick_attempts - pick_attempts),
                }
                rec_summary = {
                    "step": step_num,
                    "failed_tool": tool_name,
                    "error_code": err_code,
                    "consecutive_same_errors": consecutive_same_errors,
                    "retryable": retryable,
                    "remaining_actions": rec_payload["remaining_actions"],
                    "remaining_pick_attempts": rec_payload["remaining_pick_attempts"],
                }
                _phase("analyzing", step_num, f"Role 4 (recovery) после сбоя {err_code}")
                rec_obj, _, rec_err, rec_detail = _call_role(
                    "recovery",
                    system_prompt=ARUCO_RECOVERY_PROMPT,
                    payload=rec_payload,
                    validator=_parse_recovery_json,
                    input_summary=rec_summary,
                    subtask_id=st_id,
                    attach_frame=False,
                    max_tokens=2048,
                )
                if rec_err is not None or rec_obj is None:
                    return "stop", rec_err or "invalid_role_output", f"Ошибка Role 4 (recovery): {rec_detail}", None
                recovery_events_log.append(f"{step_num}:{err_code}->{rec_obj['action']}({rec_obj.get('suggested_tool_hint')})")
                claims_done = ("already" in rec_obj["reason_code"]) or ("complet" in rec_obj["reason_code"])
                if tool_name in _PLACEMENT_TOOLS and (rec_obj["action"] == "stop" or claims_done):
                    _phase("post_verify", step_num, f"Независимая проверка {st_id} перед решением Role 4 (recovery)")
                    sub_ok_rec, _, sub_info_rec = _verify_open_tool_finish(
                        instruction=instruction,
                        plugin=plugin,
                        allowed_map=all_specs_map,
                        actions_executed=actions_executed,
                        fresh_obs=fresh_step_obs,
                        goal_override=st_goal,
                    )
                    if sub_ok_rec:
                        _emit(
                            {
                                "run_id": run_id,
                                "event_type": "verify_check",
                                "step": actions_executed,
                                "subtask_id": st_id,
                                "obs_seq": obs_seq,
                                "verify": sub_info_rec,
                            }
                        )
                        tool_queue.clear()
                        subtask_statuses[st_idx] = "completed"
                        if active_st not in completed_subtasks:
                            completed_subtasks.append(active_st)
                        return "complete", "subtask_verified", "", sub_info_rec
                    if claims_done:
                        replan_reason = f"{err_code}: physical_verify_not_satisfied_after_{tool_name}"
                        continue
                if rec_obj["action"] == "stop":
                    return "stop", sanitize_code(rec_obj["reason_code"], "recovery_stopped"), f"Role 4 (recovery) остановила выполнение ({rec_obj['reason_code']}).", None
                if rec_obj["action"] == "escalate":
                    return "escalate", sanitize_code(rec_obj["reason_code"], "subtask_escalated"), f"Role 4 эскалировала подзадачу {st_id}.", None
                if (
                    (err_code in {"TARGET_UNREACHABLE", "LOCALIZATION_FAILED"} and consecutive_same_errors >= 3)
                    or (err_code == "ZONE_OCCUPIED" and consecutive_same_errors >= 2)
                ):
                    return "stop", sanitize_code(err_code, "repeated_unreachable"), f"Повторяющийся физический сбой {err_code} ({consecutive_same_errors} раза подряд).", None
                hint = f" hint={rec_obj['suggested_tool_hint']}" if rec_obj.get("suggested_tool_hint") else ""
                replan_reason = f"{err_code}: {rec_obj['reason_code']}{hint}"
                continue
            elif tool_name != "home":
                last_non_home_err = None
                consecutive_same_errors = 0

            # Role 6 (subtask_verify): Verify subtask completion after placement or queue end.
            if not tool_queue or tool_name in _PLACEMENT_TOOLS:
                _phase("post_verify", step_num, f"Независимая RGB-проверка {st_id} + Role 6 (subtask_verify)")
                sub_ok, _, sub_info = _verify_open_tool_finish(
                    instruction=instruction,
                    plugin=plugin,
                    allowed_map=all_specs_map,
                    actions_executed=actions_executed,
                    fresh_obs=fresh_step_obs,
                    goal_override=st_goal,
                )
                sv6_payload = {
                    "active_subtask": active_st,
                    "obs_seq": obs_seq,
                    "independent_verify": sub_info,
                    "scene_state": current_obs,
                    "remaining_actions": max(0, limits.max_actions - actions_executed),
                }
                sv6_summary = {
                    "subtask_id": st_id,
                    "obs_seq": obs_seq,
                    "independent_goal_satisfied": bool(sub_info.get("goal_satisfied")),
                    "source": sub_info.get("source"),
                    "remaining_actions": sv6_payload["remaining_actions"],
                }
                sv6_obj, _, sv6_err, sv6_detail = _call_role(
                    "subtask_verify",
                    system_prompt=ARUCO_SUBTASK_VERIFY_PROMPT,
                    payload=sv6_payload,
                    validator=_parse_subtask_verify_json,
                    input_summary=sv6_summary,
                    subtask_id=st_id,
                    attach_frame=False,
                    max_tokens=2048,
                )
                if sv6_err is not None or sv6_obj is None:
                    return "stop", sv6_err or "invalid_role_output", f"Ошибка Role 6 (subtask_verify): {sv6_detail}", sub_info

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
                if sub_ok:
                    tool_queue.clear()
                    subtask_statuses[st_idx] = "completed"
                    if active_st not in completed_subtasks:
                        completed_subtasks.append(active_st)
                    return "complete", "subtask_verified", "", sub_info

                # Controller gate: never accept Role 6 complete unless physical RGB verify passed!
                if sv6_obj["decision"] == "complete":
                    subtask_statuses[st_idx] = "failed"
                    return (
                        "stop",
                        "unverified_finish",
                        f"Role 6 (subtask_verify) сообщила complete для {st_id}, но независимая проверка не подтвердила: {sub_info.get('detail')}",
                        sub_info,
                    )
                if sv6_obj["decision"] == "escalate":
                    return "escalate", sanitize_code(sv6_obj["reason_code"], "subtask_escalated"), str(sv6_obj.get("unmet_condition") or ""), sub_info
                tool_queue.clear()
                replan_reason = sv6_obj.get("unmet_condition") or sv6_obj["reason_code"]

    # Outer loop: run pending subtasks + outer physical verify + Role 5 (mission_verify) with bounded replan.
    pending_indices = list(range(len(subtasks)))
    while True:
        escalated_reason: str | None = None
        while pending_indices:
            idx_cur = pending_indices[0]
            st_status, st_reason, st_msg, st_verify = _run_inner_subtask(idx_cur)
            if st_status == "stop":
                subtask_statuses[idx_cur] = "failed"
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "plan_updated",
                        "step": actions_executed,
                        "obs_seq": obs_seq,
                        "plan": _build_plan_payload("aborted", st_msg or f"Остановлено ({st_reason})"),
                    }
                )
                return _finish(
                    False,
                    st_reason,
                    st_msg,
                    verify_payload=st_verify,
                    report_status="stopped" if st_reason == "unverified_finish" else None,
                    headline_override=(
                        "Модель сообщила о завершении, но итог не подтверждён"
                        if st_reason == "unverified_finish"
                        else None
                    ),
                )
            if st_status == "escalate":
                escalated_reason = st_reason
                break
            pending_indices.pop(0)
            if pending_indices:
                _emit(
                    {
                        "run_id": run_id,
                        "event_type": "plan_updated",
                        "step": actions_executed,
                        "obs_seq": obs_seq,
                        "plan": _build_plan_payload("active", f"{subtasks[idx_cur]['subtask_id']} подтверждена; переход к следующей подзадаче"),
                    }
                )

        # Outer fresh observe + full independent mission verify across all final goals.
        _phase("post_verify", actions_executed, "Внешняя проверка миссии + Role 5 (mission_verify)")
        fresh_outer_obs = _refresh_obs()
        mission_ok, mission_ver_reason, mission_ver_info = _verify_open_tool_finish(
            instruction=instruction,
            plugin=plugin,
            allowed_map=all_specs_map,
            actions_executed=actions_executed,
            fresh_obs=fresh_outer_obs,
            goals_override=final_verify_goals,
        )
        _emit(
            {
                "run_id": run_id,
                "event_type": "verify_check",
                "step": actions_executed,
                "obs_seq": obs_seq,
                "verify": mission_ver_info,
            }
        )

        unsatisfied_indices: list[int] = []
        if not mission_ok:
            if len(final_verify_goals) >= 2 and isinstance(mission_ver_info.get("subtask_verifications"), list):
                obj_to_indices: dict[str, list[int]] = {}
                for idx_i, (obj_g, _) in enumerate(parsed_goals):
                    obj_to_indices.setdefault(obj_g, []).append(idx_i)
                for (obj_f, _), sub_v in zip(final_verify_goals, mission_ver_info["subtask_verifications"]):
                    if not sub_v.get("goal_satisfied"):
                        unsatisfied_indices.extend(obj_to_indices.get(obj_f, []))
            if not unsatisfied_indices:
                unsatisfied_indices = [i for i, st_s in enumerate(subtask_statuses) if st_s != "completed"] or list(range(len(subtasks)))

        confirmed_ids = [subtasks[i]["subtask_id"] for i in range(len(subtasks)) if i not in unsatisfied_indices]
        pending_ids = [subtasks[i]["subtask_id"] for i in unsatisfied_indices]

        mv_payload = {
            "instruction": instruction,
            "obs_seq": obs_seq,
            "confirmed_subtasks": confirmed_ids,
            "pending_subtasks": pending_ids,
            "final_scene_state": current_obs,
            "mission_verify_summary": mission_ver_info,
            "remaining_actions": max(0, limits.max_actions - actions_executed),
            "remaining_task_replans": max(0, limits.max_task_replans - task_replans_used),
            "escalation_reason": escalated_reason,
        }
        mv_summary = {
            "obs_seq": obs_seq,
            "confirmed_subtasks": confirmed_ids,
            "pending_subtasks": pending_ids,
            "mission_goal_satisfied": mission_ok,
            "remaining_actions": mv_payload["remaining_actions"],
            "remaining_task_replans": mv_payload["remaining_task_replans"],
            "escalation_reason": escalated_reason,
        }
        mv_obj, _, mv_err, mv_detail = _call_role(
            "mission_verify",
            system_prompt=ARUCO_MISSION_VERIFY_PROMPT,
            payload=mv_payload,
            validator=_parse_mission_verify_json,
            input_summary=mv_summary,
            attach_frame=False,
            max_tokens=2048,
        )
        if mv_err is not None or mv_obj is None:
            return _finish(False, mv_err or "invalid_role_output", f"Ошибка Role 5 (mission_verify): {mv_detail}", verify_payload=mission_ver_info)

        if mission_ok:
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "plan_updated",
                    "step": actions_executed,
                    "obs_seq": obs_seq,
                    "plan": _build_plan_payload("completed", "Все подзадачи независимо подтверждены"),
                }
            )
            return _finish(
                True,
                "goal_satisfied",
                mv_obj.get("summary") or f"Все подзадачи ({len(parsed_goals)}) независимо подтверждены.",
                verify_payload=mission_ver_info,
            )

        # Controller gate: never accept Role 5 complete unless independent mission verify passed!
        if mv_obj["decision"] == "complete":
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "plan_updated",
                    "step": actions_executed,
                    "obs_seq": obs_seq,
                    "plan": _build_plan_payload("aborted", "Независимая проверка не подтвердила завершение"),
                }
            )
            return _finish(
                False,
                "unverified_finish",
                f"Role 5 (mission_verify) сообщила о завершении, но независимая проверка не подтвердила итог: {mission_ver_info.get('detail')}",
                verify_payload=mission_ver_info,
                report_status="stopped",
                headline_override="Модель сообщила о завершении, но итог не подтверждён",
            )

        if (
            mv_obj["decision"] == "replan_task"
            and unsatisfied_indices
            and escalated_reason is None
            and task_replans_used < limits.max_task_replans
            and actions_executed < limits.max_actions
        ):
            task_replans_used += 1
            plan_version += 1
            for u_i in unsatisfied_indices:
                subtask_statuses[u_i] = "pending"
            pending_indices = sorted(set(unsatisfied_indices))
            completed_subtasks[:] = [
                subtasks[i] for i in range(len(subtasks)) if subtask_statuses[i] == "completed"
            ]
            _emit(
                {
                    "run_id": run_id,
                    "event_type": "plan_updated",
                    "step": actions_executed,
                    "obs_seq": obs_seq,
                    "plan": _build_plan_payload("replanned", f"Внешнее перепланирование #{task_replans_used}: {pending_ids}"),
                }
            )
            continue

        _emit(
            {
                "run_id": run_id,
                "event_type": "plan_updated",
                "step": actions_executed,
                "obs_seq": obs_seq,
                "plan": _build_plan_payload("aborted", mv_obj.get("summary") or mv_obj["reason_code"]),
            }
        )
        return _finish(
            False,
            sanitize_code(mv_obj["reason_code"], "unverified_finish"),
            mv_obj.get("summary") or str(mission_ver_info.get("detail") or "Задача не подтверждена."),
            verify_payload=mission_ver_info,
            report_status="stopped",
        )
