# Контракты оркестратора и плагинов (`docs/CONTRACTS.md`)

Версия контракта оркестратора: `0.2`
Зафиксированная ревизия симулятора (`so101-oracle-backend`): `234b1404f5febf08d888aa3992957b3b0c68f4e1`

## 1. Порты (`orchestrator/contracts.py`)

### `RobotPlugin`
Сменный исполнитель (заглушка `MockOraclePlugin`, симулятор `OraclePluginAdapter`, будущая физическая рука SO-101):
- `list_tools() -> list[ToolSpec]` — динамический реестр инструментов и их JSON-схем.
- `invoke_tool(name: str, arguments: dict) -> ToolResult` — вызов одного инструмента.
- `close() -> None` — освобождение ресурсов/сеанса.

> `reset` и инъекция сбоев **не входят** в `list_tools()` и недоступны планировщику. Ими управляет только драйвер эксперимента.

### `Planner`
Сменный модуль принятия решений (`DeterministicPlanner`, будущий `VLMPlanner`):
- `mode: str` (`"deterministic"` | `"vlm"`)
- `choose(context: StepContext) -> Decision`

## 2. Форма решений (`Decision`)
Планировщик возвращает ровно одно действие либо явную остановку:
```json
{"type": "tool_call", "tool": "pick", "arguments": {"target": "red_cube_01"}}
```
```json
{"type": "tool_call", "tool": "place", "arguments": {"destination": {"kind": "region", "region": "left"}}}
```
```json
{"type": "stop", "reason": "ambiguous_goal"}
```

## 3. Разрешённые инструменты и пред-проверки перед dispatch
- Планировщик получает только движущие команды из динамического реестра: `pick`, `place`.
- `observe`, `verify` и `get_frame` вызываются **самим оркестратором**, а не планировщиком.
- До вызова `plugin.invoke_tool` оркестратор проверяет три слоя защиты:
  1. **Строгий формат `Decision`:** точный набор ключей (`type`, `tool`, `arguments` как JSON-объект для `tool_call`; `type`, `reason` в `snake_case` для `stop`).
  2. **JSON-Schema валидация:** неизвестные инструменты, лишние поля (`additionalProperties: false`) и неверные типы блокируются до dispatch.
  3. **Инварианты состояния сцены (`_validate_state_preconditions`):** обязательное наличие `gripper`, `held_object_id`, `objects`; запрет `pick` при занятом захвате или постороннем/отсутствующем ID; запрет `place` при пустом захвате, с посторонним предметом или неверным назначением; повторная проверка дедлайна `timeout_s` непосредственно перед движением.

## 4. Критерий успеха (`verify`) и семантика захвата
Цель считается достигнутой **только** если одновременно выполнены 4 условия:
1. Внешний вызов `verify` завершился успешно (`ToolResult.success == True`). При отказе `verify` движение останавливается (`reason="verify_failed"`).
2. Внутренний предикат истинен (`ToolResult.output["success"] is True`).
3. Статус предиката равен `"satisfied"` (статус `"unknown"` сохраняется в журнале и **никогда** не засчитывается).
4. **Подтверждённое освобождение захвата:** в свежем `observe` явно присутствуют поля `gripper` и `held_object_id`, причём `held_object_id is None` и `gripper in {"open", "closed"}`. *(Разделение для `so101-oracle-backend@234b140`, согласовать с Владом: на старте после `reset()` допускается первый `pick` при `gripper="unknown"` и явном `held_object_id=None`, но `gripper="unknown"` никогда не засчитывается как `gripper_released=true`.)*

Пример составного предиката переноса:
```json
{
  "all": [
    {"predicate": "in_region", "object": "red_cube_01", "region": "left"},
    {"predicate": "gripper_empty"},
    {"predicate": "stable", "object": "red_cube_01"}
  ]
}
```

## 5. Бюджеты, сбои и журнал JSONL
- Дефолтные лимиты smoke (`RunLimits`): `max_actions = 6`, `max_pick_attempts = 2`, `timeout_s = 120.0`, `max_format_repairs = 1`.
- Успех на последнем разрешённом действии засчитывается.
- Физический или синтетический сбой (`GRASP_FAILED`, `OBJECT_LOST`) расходует попытку; оркестратор обязан получить свежее `observe` и передать его планировщику. Если свежее `observe` недоступно — завершение с причиной `backend_unavailable`.
- Запланированная остановка планировщика (`ambiguous_goal`, `target_not_found`, `gripper_occupied_other_object`) и исчерпание бюджета (`action_budget_exhausted`, `pick_budget_exhausted`) фиксируются разными причинами.
- Источник сбоя явно маркируется в поле `fault_source` (например, `"injected_adapter_fault"` для синтетического отказа интерфейса).
- **Безопасность журнала (белый список полей):** в JSONL пишутся только валидированные коды, команды, статусы, тайминги, `fault_source` и компактное наблюдение. Сырые `str(exc)`, `ErrorInfo.message`, произвольные `ErrorInfo.details`, полные отклонённые решения, base64-кадры и секреты никогда не сериализуются.
- **Разделение причин остановки:** `goal_satisfied`, `verify_failed`, `non_retryable_action_error`, `action_execution_error`, `invalid_state_precondition`, `unknown_tool`, `invalid_arguments`, `action_budget_exhausted`, `pick_budget_exhausted`, `timeout_exceeded`, `backend_unavailable`, `frame_unavailable`, `vlm_transport_error`, а также `snake_case` причины запланированной остановки планировщика.

## 6. VLM-планировщик (`orchestrator/planners/vlm.py`)
- OpenAI-совместимый последовательный клиент Chat Completions без внешних HTTP/imaging зависимостей (встроенный stdlib-кодер `rgb8/base64` → PNG `data:image/png;base64,...`).
- **Основной профиль VLM (`routerai` / `mtr`):** модель `google/gemini-3.1-flash-lite` через RouterAI (`https://routerai.ru/api/v1`), ключ задаётся локально через `MTR_API_KEY` (или `ROUTERAI_API_KEY`, см. `.env.example`).
- **Резервный профиль (`local_qwen`):** модель `qwen4-35b-a3b-uncensored` на `http://127.0.0.1:8080/v1` (через SSH-туннель).
- Режимы наблюдений: `frame_mode="none"` (компактный oracle state) и `frame_mode="front" | "wrist"` (state + свежий PNG-кадр).
- Цель (`goal_instruction`, `goal_predicate`) и состояние сцены (`scene_state`, `last_step`, `budgets`) передаются отдельными полями; при ошибке формата/аргументов цикл даёт ровно 1 попытку `format_repair` без вызова плагина.
