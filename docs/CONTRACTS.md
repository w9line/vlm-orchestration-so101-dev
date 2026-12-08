# Контракты оркестратора и плагинов (`docs/CONTRACTS.md`)

Версия контракта оркестратора: `0.3`
Зафиксированная ревизия симулятора (`so101-oracle-backend`): `234b1404f5febf08d888aa3992957b3b0c68f4e1`

## 1. Порты (`orchestrator/contracts.py`)

### `RobotPlugin`
Сменный исполнитель (заглушка `MockOraclePlugin`, симулятор `OraclePluginAdapter`, будущая физическая рука SO-101):
- `list_tools() -> list[ToolSpec]` — динамический реестр инструментов и их JSON-схем (`ToolCatalog.from_plugin`).
- `invoke_tool(name: str, arguments: dict) -> ToolResult` — вызов одного инструмента.
- `close() -> None` — освобождение ресурсов/сеанса.

> `reset` и инъекция сбоев **не входят** в `list_tools()` и недоступны планировщику. Ими управляет только драйвер эксперимента.

### `Planner`
Сменный модуль принятия решений (`DeterministicPlanner`, `VLMPlanner`):
- `mode: str` (`"deterministic"` | `"vlm"`)
- `choose(context: StepContext) -> Decision`
- `StepContext` содержит: `instruction`, `goal`, `allowed_tools`, `observation`, `obs_seq`, `plan` (`ExecutionPlan`), `last_step`, `failure_analysis` (`FailureAnalysis`), `budgets`, `format_repair_error`.

## 2. Форма решений (`Decision`)
Планировщик возвращает ровно одно действие либо явную остановку:
```json
{"type": "tool_call", "tool": "pick", "arguments": {"target": "red_cube_01"}}
```
```json
{"type": "tool_call", "tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}}
```
```json
{"type": "tool_call", "tool": "release", "arguments": {}}
```
```json
{"type": "stop", "reason": "ambiguous_goal"}
```

## 3. Динамический каталог, `GoalResolver` и пред-проверки перед dispatch
- **Привязка цели к сцене (`orchestrator/goal_resolver.py`):** CLI и `vlm_smoke` сначала вызывают `observe()`, а затем `resolve_goal_from_observation(instruction, obs)` — цвет/падеж/ID сверяются с реальными объектами в сцене. Несколько кандидатов одного цвета дают `ambiguous_goal`, отсутствующий предмет — `target_not_found`, неподдерживаемая операция (стек, контейнер, push) — `unsupported_goal` без единого движения.
- **Разрешённые движущие инструменты:** `pick`, `place`, `release` (если плагин рекламирует `release` в `list_tools()`).
- **`observe`, `verify`, `get_frame`** вызываются **самим оркестратором**, а не планировщиком.
- До вызова `plugin.invoke_tool` оркестратор проверяет:
  1. **Строгий формат `Decision`:** точный набор ключей, JSON-объект `arguments`, `snake_case` для `stop.reason`.
  2. **JSON-Schema валидация (`ToolCatalog.validate_motion_call`):** неизвестные инструменты, лишние поля (`additionalProperties: false`) и неверные типы блокируются до dispatch.
  3. **Инварианты состояния сцены (`_validate_state_preconditions`):** обязательное наличие `gripper`, `held_object_id`, `objects`, непустого `target_object`/`destination` в `Goal`; запрет `pick` при занятом захвате или неверном ID; запрет `place` при пустом захвате/чужом предмете/неверной зоне; запрет `release` при пустом захвате; повторная проверка дедлайна `timeout_s` непосредственно перед движением.

## 4. Политика сбоев и авто-освобождения захвата (`orchestrator/failure_analysis.py`)
- **Чужой предмет в захвате:** если на старте или после сбоя рука удерживает нецелевой предмет и в `ToolCatalog` присутствует `release`, оркестратор/планировщик автоматически строят план `release → pick(target) → place(destination)` и продолжают выполнение в пределах бюджета. Если `release` не рекламируется плагином — безопасная остановка (`gripper_occupied_other_object`).
- **Исправимые сбои:**
  - `OBJECT_LOST` (включая `retryable=False`, который возвращает `so101-oracle-backend@234b140`) классифицируется как `recoverable` (`replan_pick_then_place`), если остались бюджет действий (`>=2`) и попытки `pick` (`>=1`).
  - `GRASP_FAILED` (при `retryable=True` и доступной попытке `pick`) → свежее `observe` → перепланирование `re_observe_and_retry_pick`.
  - `PLACEMENT_FAILED`, `UNSTABLE_PLACEMENT`, `RELEASE_FAILED`, `TARGET_UNREACHABLE` при `retryable=True` → перепланирование по свежему `observe`.
- **Неисправимые сбои и отказы проверки:** `retryable=False` на прочих кодах (`non_retryable_action_error`), отказ `verify` (`verify_failed`), недоступное `observe`/`verify` (`backend_unavailable`), исключение при вызове без подтверждённого результата после `observe+verify` (`action_execution_error`).

## 5. Критерий успеха (`verify`) и семантика захвата
Цель считается достигнутой **только** если одновременно выполнены 4 условия:
1. Внешний вызов `verify` завершился успешно (`ToolResult.success == True`).
2. Внутренний предикат истинен (`ToolResult.output["success"] is True`).
3. Статус предиката равен `"satisfied"` (`"unknown"` сохраняется в журнале и **никогда** не засчитывается).
4. **Подтверждённое освобождение захвата:** в свежем `observe` явно присутствуют `gripper` и `held_object_id`, причём `held_object_id is None` и `gripper in {"open", "closed"}`. *(На старте после `reset()` `so101-oracle-backend@234b140` допускается первый `pick` при `gripper="unknown"` и явном `held_object_id=None`, но `unknown` никогда не считается освобождением.)*

## 6. Бюджеты, журнал JSONL и `FinalReport`
- Дефолтные лимиты (`RunLimits`): `max_actions = 6`, `max_pick_attempts = 2`, `timeout_s = 120.0`, `max_format_repairs = 1`.
- Каждый шаг в JSONL фиксирует `input_obs_seq`, `input_sim_time_s`, `output_obs_seq`, `plan_version`, `tool_call`, `status`, `error`, `failure_analysis`, `observation`, `verify` — строго по белому списку полей (без сырых `str(exc)`, `ErrorInfo.message`, base64-кадров и секретов).
- Итоговое событие и `RunResult.final_report` содержат структурированный отчёт (`FinalReport`: `status`, `headline`, `explanation`, `steps_taken`, `recovery_events`, `final_reason`).

## 7. VLM-планировщик (`orchestrator/planners/vlm.py`)
- **Основной профиль VLM (`routerai` / `mtr`):** `google/gemini-3.1-flash-lite` через RouterAI (`https://routerai.ru/api/v1`), ключ в локальной переменной `MTR_API_KEY` (или `ROUTERAI_API_KEY`). Переопределение `--vlm-base-url` на другой хост не наследует ключ RouterAI (требуется явный `api_key` / `--vlm-api-key-env` либо `auth_mode="none"` / `--vlm-no-auth`), а `api_key` скрыт из `repr(VLMConfig)`.
- **Резервный профиль (`local_qwen`):** `qwen4-35b-a3b-uncensored` на `http://127.0.0.1:8080/v1`.
- Передаёт `goal_instruction`, `goal_predicate`, `obs_seq`, `scene_state`, `active_plan`, `last_step`, `failure_analysis`, `budgets`, `allowed_tools` и (при `frame_mode="front"|"wrist"`) PNG-кадр в виде `data:image/png;base64,...`.

## 8. Локальный тестовый стенд (`demo/server.py`, `demo/index.html`)
- Сервер слушает **строго loopback** (`127.0.0.1`, по умолчанию порт `8765`); один worker владеет активным сеансом MuJoCo под блокировкой. API-ключи (`MTR_API_KEY` / `ROUTERAI_API_KEY`) остаются на сервере и не отдаются в браузер.
- `GET /api/health` — статус готовности (`ok`, `busy`, `active_run_id`, `backend_sha`, `vlm_key_configured`).
- `GET /api/preview?seed=0&backend=oracle|mock&camera=front|wrist` и `GET /api/preview_state` — начальный рендер сцены и `observe()` до старта эпизода (`409` при занятом симуляторе).
- `POST /api/runs` — запускает эпизод (`instruction`, `planner_mode`, `fault_mode`: `none | grasp_failed | object_lost`, обратная совместимость `inject_grasp_failure: bool`, `playback_speed`: `0.0..10.0`, где `1.0` = реальное время `30 Гц` физики MuJoCo и `~10 FPS` видео с камер, `0` = мгновенно, `seed`, `frame_mode`, `backend`); возвращает `202` + `run_id` или **`409 Conflict`** при занятом симуляторе.
- `GET /api/runs/{run_id}/events` — SSE (`text/event-stream`) с живыми событиями (`phase` через `on_phase`, `live_frame` во время движения в MuJoCo, `goal_resolved`, `tool_catalog`, `initial_check`, `plan_created`, `plan_updated`, `step`, `final`) через необязательные `on_event` / `on_phase` в `orchestrator.loop.run(...)`.
- `GET /api/runs/{run_id}/frame/{front|wrist}?seq=N` — PNG-кадр шага `seq` (или последний доступный кадр).
- Искусственные сбои (`grasp_failed`, `object_lost`) явно маркируются на UI и в событиях как `injected_adapter_fault` (`synthetic_fault=true`).

### Границы входов и запуск локального стенда

- Список движений из настроек может только сузить системный список pick, place, release. Административный reset недоступен планировщику.
- Ответ observe с полем objects другого типа отклоняется. Если после выполненного движения observe или verify недоступны, выполненное действие остаётся в итоговом отчёте. Дедлайн проверяется и после исключения в попытке исправления формата.
- JSONL и событийный поток редактируют строки, похожие на ключи или ссылки с закодированным кадром. Неконечные числа в публичных событиях записываются как null. Кодировщик PNG проверяет положительные размеры и строгий base64.
- demo.server на старте подхватывает из корневого .env только настройки моделей. Переменные консоли имеют приоритет, в том числе при использовании другого алиаса ключа. На Windows порт loopback эксклюзивен. Ошибка старта эпизода отображается в степпере и таймлайне.

## 9. Шесть ролей VLM (`orchestrator/roles/`, план `v1.1` + 4 уточнения, Этап 1)
- **Единый ролевой интерфейс (`orchestrator/roles/`):** `RoleDecider.decide(role, RoleRequest) -> RoleResult` для ролей `decompose`, `tool_plan`, `step_verify`, `recovery`, `mission_verify`, `subtask_verify`.
- **Маршрутизация (`RoleRoutingConfig`, `VLMRoleClient`):** по умолчанию все 6 ролей направлены на `google/gemini-3.1-flash-lite` через RouterAI; `step_verify` имеет `frame_mode="front"` (получая оба компактных снимка `state_before` / `input_obs_seq` и `state_after` / `obs_seq` + PNG-кадр), остальные 5 — `"none"`, с независимой подменой модели/кадра по роли через JSON-конфиг или `SO101_ROLE_<ROLE>_*`. Базовые профили `routerai` и `mtr` изолированы по пространствам имён и запрещают смешивание `MTR_BASE_URL` с `ROUTERAI_API_KEY` (и наоборот). При смене хоста в переопределении требуется отдельный ключ (`api_key_env` / `SO101_ROLE_<ROLE>_API_KEY`) либо явный `auth_mode="none"` (ключ RouterAI не наследуется и скрыт из `repr(RoleRoute)`). Бюджет ролевых вызовов списывается **до** каждого HTTP-запроса (включая ремонт JSON); повреждённые ответы вроде `{"choices":[null]}` обрабатываются через контролируемый `RoleValidationError`. Офлайн-бейзлайн — `DeterministicRoleDecider`.
- **Общее ядро движения и вложенные циклы (`orchestrator/_step_executor.py`, `orchestrator/workflow.py`):** оба режима (`single` и `roles`) исполняют движения через единый `execute_motion_step(...)`. Внешний цикл (`resolve_mission_from_observation` + `Role 1/5`) и внутренний цикл (`Role 2/3/4/6`) подключаются флагом `--orchestrator-mode roles` (по умолчанию `single`).
- **Дополнение к плану `v1.1` (четыре обязательных инварианта перед Этапом 2 — подключением движения):**
  1. **Порядок как часть команды:** при `1–2` последовательных переносах разных кубиков сравнивается строго **упорядоченная** последовательность `(target_object, region)` на старте и при переплане оставшихся шагов; переставленный `TaskPlan` отклоняется до любого `pick`/`place`/`release` (начальное `observe` допустимо).
  2. **Точная пост-проверка после `place`:** `region` и `stable` проверяются по `target_object` активной подзадачи; с учётом контракта `so101-oracle-backend` (`gripper_empty` требует `gripper == "open"`), закрытый пустой захват сам по себе не засчитывает завершение без истинного предиката подзадачи.
  3. **Неосвобождение выполненной подзадачи и `OBJECT_LOST`:** старая отметка готовности не защищает от дрейфа, если второй перенос сдвинул первый кубик — общий `verify` обязан блокировать ложный успех с возвратом задетого кубика в очередь (в пределах бюджета) либо остановкой; для `OBJECT_LOST` при пустом захвате `retry_step` для `place` запрещён, допустим только новый `pick → place` по свежему `obs_seq` в пределах бюджета.
  4. **Независимая жёсткая остановка:** при фатальном `FailureAnalyzer`, исчерпании бюджета или отсутствии достоверного наблюдения контроллер завершает эпизод сам, не делая лишних запросов к ролям 3/4. При неизвестном исходе вызова успех допустим только после свежих `observe` и общего `verify` всей актуальной цели.
