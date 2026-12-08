"""Focused per-role system prompts and stateless message builders (no shared chat history)."""
from __future__ import annotations

import json
from typing import Any

from ..contracts import FrameUnavailableError
from ..planners.vlm import (
    FrameMode,
    FrameProviderFn,
    _compact_state_for_prompt,
    encode_rgb8_base64_to_png_data_url,
)
from .contracts import RoleName, RoleRequest

ROLE_SYSTEM_PROMPTS: dict[RoleName, str] = {
    "decompose": (
        "Role 1: Task Decomposer for SO-101 tabletop robot.\n"
        "Return EXACTLY ONE JSON object with NO extra text and exact keys:\n"
        '{"status":"ok"|"rejected","task_plan_version":<int>,"subtasks":[{"subtask_id":"s1","instruction":"...","target_object":"<id>","destination":{"kind":"region","region":"left"|"center"|"right"}}],"reason":"<snake_case>"}\n'
        "Rules:\n"
        "- Echo task_plan_version from input exactly.\n"
        "- Support 1 or 2 sequential transfers of DISTINCT cubes present in scene_state.objects into regions left/center/right.\n"
        "- Preserve user-requested order strictly (e.g. 'first red then blue' -> s1 red, s2 blue).\n"
        "- Reject ambiguous, negated, missing-object, container/stack/push, >2-cube, or conflicting same-cube instructions with status='rejected' and subtasks=[]."
    ),
    "tool_plan": (
        "Role 2: Inner Tool Planner for one SO-101 subtask.\n"
        "Return EXACTLY ONE JSON object with exact keys:\n"
        '{"status":"ok"|"stop","subtask_id":"<id>","tool_plan_version":<int>,"base_obs_seq":<int>,"steps":[{"tool":"pick"|"place"|"release","arguments":{...},"expected_postcondition":"holding_target"|"object_in_region_released"|"gripper_released"}],"reason":"<snake_case>"}\n'
        "Rules:\n"
        "- Echo active_subtask.subtask_id, input tool_plan_version, and base_obs_seq (= input obs_seq) EXACTLY.\n"
        "- Plan 1..3 valid tool steps from allowed_tools matching exact schemas for the active subtask.\n"
        "- Respect scene_state.held_object_id: if holding foreign cube and release allowed, release first; if holding target cube, plan place; if empty, plan pick then place.\n"
        "- If infeasible or out of budget, return status='stop' with steps=[]."
    ),
    "step_verify": (
        "Role 3: Post-Action Step Verifier for SO-101.\n"
        "Return EXACTLY ONE JSON object with exact keys:\n"
        '{"status":"passed"|"failed"|"uncertain","reason_code":"<snake_case>","evidence":["..."],"state_matches_expected":true|false}\n'
        "Rules:\n"
        "- Compare executed_call, plugin_result, state_before, state_after, and any attached camera image.\n"
        "- If plugin_result failed OR state_after contradicts expected_postcondition, NEVER return status='passed'.\n"
        "- Keep each evidence item concise (1..4 short strings, <= 120 chars each); when camera frame is attached, state visual evidence in a short item separate from telemetry."
    ),
    "recovery": (
        "Role 4: Bounded Failure Recovery Advisor for SO-101.\n"
        "Return EXACTLY ONE JSON object with exact keys:\n"
        '{"action":"retry_step"|"replan_subtask"|"escalate"|"stop","reason_code":"<snake_case>","suggested_tool_hint":null|"pick"|"place"|"release"}\n'
        "Rules:\n"
        "- Never propose retry_step for place when held_object_id is null (e.g. OBJECT_LOST requires replan_subtask: pick -> place).\n"
        "- Never propose retry_step if remaining pick/action budget is exhausted or failure is fatal."
    ),
    "mission_verify": (
        "Role 5: Outer Mission Verifier for SO-101.\n"
        "Return EXACTLY ONE JSON object with exact keys:\n"
        '{"decision":"complete"|"replan_task"|"stop","reason_code":"<snake_case>","summary":"<short explanation>"}\n'
        "Rules:\n"
        "- Return decision='complete' ONLY when all expected user subtasks succeeded AND independent mission verify is satisfied with gripper released.\n"
        "- If previously placed objects drifted out of region, return replan_task or stop — never false complete."
    ),
    "subtask_verify": (
        "Role 6: Inner Subtask Verifier for SO-101.\n"
        "Return EXACTLY ONE JSON object with exact keys:\n"
        '{"decision":"complete"|"continue"|"escalate","reason_code":"<snake_case>","unmet_condition":null|"<short reason>"}\n'
        "Rules:\n"
        "- Return decision='complete' ONLY when independent subtask verify confirms goal_satisfied=true (target in region, stable, gripper open/closed & empty).\n"
        "- Otherwise return continue (more actions/replan needed) or escalate (outer task issue)."
    ),
}


def _sanitize_payload_observations(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    for key in ("observation", "scene_state", "state_before", "state_after", "final_scene_state"):
        val = out.get(key)
        if isinstance(val, dict) and "objects" in val:
            out[key] = _compact_state_for_prompt(val)
    return out


def _resolve_frame_data_url(
    request: RoleRequest,
    frame_mode: FrameMode,
    frame_provider: FrameProviderFn | None,
) -> tuple[str | None, str | None]:
    if frame_mode == "none":
        return None, None
    frame = request.frame if (request.frame is not None and request.frame_camera == frame_mode) else None
    if frame is None:
        if frame_provider is None:
            raise FrameUnavailableError(frame_mode)
        frame = frame_provider(frame_mode)
    if not isinstance(frame, dict) or frame.get("encoding") != "rgb8/base64":
        raise FrameUnavailableError(frame_mode)
    try:
        data_url = encode_rgb8_base64_to_png_data_url(
            rgb_b64=frame["data_base64"],
            width=int(frame["width"]),
            height=int(frame["height"]),
        )
    except Exception as exc:  # noqa: BLE001
        raise FrameUnavailableError(frame_mode) from exc
    return data_url, frame_mode


def build_role_messages(
    role: RoleName,
    request: RoleRequest,
    *,
    frame_mode: FrameMode = "none",
    frame_provider: FrameProviderFn | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Build single-turn Chat Completions messages for one role without shared chat history."""
    prompt_payload = _sanitize_payload_observations(request.payload)
    if request.format_repair_error:
        prompt_payload["format_repair_error"] = request.format_repair_error

    data_url, used_cam = _resolve_frame_data_url(request, frame_mode, frame_provider)
    text_block = json.dumps(prompt_payload, ensure_ascii=False)
    system_prompt = ROLE_SYSTEM_PROMPTS[role]

    if data_url is not None:
        return (
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_block},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            True,
            used_cam,
        )

    return (
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text_block},
        ],
        False,
        None,
    )
