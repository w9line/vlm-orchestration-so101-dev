# Статус проекта (`docs/STATUS.md`)

Последнее обновление: 2026-12-07 · ветка `feat/oracle-agent-loop`

## Подтверждённые этапы
- [x] **Этап 1 — Контракты и каркас цикла (`5ab3cfb`):** определены порты (`RobotPlugin`, `Planner`), `Goal`, `Decision`, `RunLimits`, `RunResult`, строгий валидатор схем до dispatch, детерминированный цикл `orchestrator/loop.py`, `DeterministicPlanner`, `MockOraclePlugin`, CLI и быстрые unit-тесты без MuJoCo/сети.
- [x] **Этап 2 — Первый сквозной прогон в MuJoCo (`3fbaa10`):** подключён `so101-oracle-backend@234b1404f5febf08d888aa3992957b3b0c68f4e1` через `plugins/oracle.py`, выполнен перенос `red_cube_01` в `left` на `seed=0` (`initial verify: false` -> `pick` -> `place` -> `final verify: true`, `gripper_released: true`), журнал сохранён в `artifacts/traces/seed0_nominal_transfer.jsonl`.
- [x] **Этап 3 — Ограниченное восстановление (`4f61ff3`):** добавлен режим `injected_adapter_fault` (`SyntheticFirstGraspFaultPlugin`, `--backend oracle-fault`), регрессии в `tests/test_recovery.py` и MuJoCo-прогон восстановления на `seed=0` (`artifacts/traces/seed0_injected_fault_recovery.jsonl`).
- [x] **Этап 4 — VLM-планировщик (`google/gemini-3.1-flash-lite` через RouterAI):**
  - Основной профиль VLM переключён с DeepSeek Flash на **RouterAI** (`https://routerai.ru/api/v1`, ID `google/gemini-3.1-flash-lite`, ключ через локальный `MTR_API_KEY`); резервный профиль `qwen4-35b-a3b-uncensored` и `DeterministicPlanner` (для офлайн-тестов и сравнения) сохранены.
  - Закрыты все 6 замечаний ревью Codex (4 × P1, 2 × P2) и разведение `gripper="unknown"` vs `gripper_released`; проверено **28/28** быстрых unit-тестов (`-m "not mujoco"`) и **30/30** полных тестов (с MuJoCo).
  - **Живой VLM-прогон (`google/gemini-3.1-flash-lite`, RouterAI, `frame_mode=front`, `seed=0`):**
    - `GET /models`: `1422 ms`, `target_model_listed: true` (622 модели).
    - **Слепая визуальная проверка (2 кадра MuJoCo без текстовой телеметрии):** `2/2` (`passed: true`): до захвата → `pick(red_cube_01)` (`11.30 s`), в удержании → `place(left)` (`2.70 s`).
    - **Сквозное восстановление (`injected_adapter_fault`):** `pick (GRASP_FAILED)` → свежее `observe` → `pick (completed)` → `place (completed)` → `final_verify: satisfied, gripper_released: true, goal_satisfied: true`.
    - **Задержка и стоимость recovery-эпизода:** `9.77 s` (весь smoke: `26.89 s`), 3 запроса, `6248` токенов (`6180` prompt + `68` completion), `reported_cost: 0.178521 ₽`.
    - *(Ранее Codex на `2ffb40b` также подтвердил `3/3` кадров и `verify=true` за `36.5 s`, ~`0.13 ₽`.)*
- [ ] **Этап 5 — Сравнительный бенчмарк (10 seed, цель ≥8/10):** ожидает согласования протокола сбоя, списка seed и лимитов с Владом и Ваней.

## Незакрытые зависимости
1. **Протокол сбоя для защиты (Влад / Ваня):** согласовать способ воспроизводимого первого отказа на 10 парах прогонов, список seed и финальный лимит попыток (синтетический `injected_adapter_fault` маркируется отдельно от естественного физического сбоя).
2. **Естественный сбой `seed=0`:** запросить точный исторический trace из `PROGRESS.md` бэкенда для сверки на ревизии `234b140`.
3. **VLM API:** подтвердить рабочий endpoint (API организаторов или запасной `qwen4-35b-a3b-uncensored`).
4. **Физический стенд SO-101:** отдельная задача после подтверждения стенда и интерфейса.
