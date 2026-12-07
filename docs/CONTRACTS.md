# Контракты оркестратора и плагинов (`docs/CONTRACTS.md`)

Версия контракта оркестратора: `0.1`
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

## 3. Разрешённые инструменты MVP
- Планировщик получает только движущие команды из динамического реестра: `pick`, `place`.
- `observe`, `verify` и (в будущем) `get_frame` вызываются **самим оркестратором**, а не планировщиком.
- Неизвестные инструменты, лишние поля (`additionalProperties: false`) и неверные типы блокируются валидатором **до вызова `plugin.invoke_tool`**.

## 4. Критерий успеха (`verify`)
Цель считается достигнутой **только** если одновременно выполнены 4 условия:
1. Внешний вызов `verify` завершился успешно (`ToolResult.success == True`).
2. Внутренний предикат истинен (`ToolResult.output["success"] is True`).
3. Статус предиката равен `"satisfied"` (статус `"unknown"` сохраняется в журнале и **никогда** не засчитывается).
4. По свежему `observe` захват освобождён (`held_object_id is None` и `gripper != "holding"`). *(Примечание по `so101-oracle-backend@234b140`: при `10 < open_pct < 60` без удерживаемого объекта симулятор возвращает `gripper="unknown"`, что является стартовым полуоткрытым состоянием губок, а не ошибкой сенсора; фактическое удержание всегда определяется через `held_object_id` и `gripper == "holding"`.)*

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
- **Безопасность журнала:** в JSONL пишутся только структурированные метаданные, команды, статусы, коды ошибок, тайминги и компактное наблюдение (без base64-кадров и секретов).
