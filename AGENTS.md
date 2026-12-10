# AGENTS.md — Командная карта для AI-агентов (Импульс ИИ 5.0 · Яндекс)

Этот файл читают AI-агенты всех четырёх участников команды (Antigravity, Codex, Cursor, Claude и др.), чтобы работать параллельно без конфликтов в Git и не ломать чужие модули.

## Репозиторий и окружение
- **Тестовый репозиторий (активная разработка цикла):** `w9line/vlm-orchestration-so101-dev`
- **Зависимость симулятора (read-only pin):** `w9line/so101-oracle-backend` @ `234b1404f5febf08d888aa3992957b3b0c68f4e1`
- **Python:** `>=3.12` (проверено на `Python 3.12.10`).
- **Windows / LF-правило:** при клонировании `so101-oracle-backend` и этого репо на Windows обязательно использовать LF (`git clone -c core.autocrlf=false ...`). В этом репозитории `.gitattributes` фиксирует LF для всех исходников и XML. CRLF ломает длину XML-ассетов симулятора!

## Архитектура оркестратора (`orchestrator/`, контракт `v0.3`)
- `orchestrator/contracts.py` — типы `Goal`, `PlanStep`, `ExecutionPlan`, `FailureAnalysis`, `FinalReport`, `StepContext` (`obs_seq`, `plan`, `failure_analysis`), `RunLimits`, `RunResult`, строгий `Decision.from_dict`.
- `orchestrator/tool_catalog.py` — динамическое чтение `plugin.list_tools()` (`observation` / `motion` / `verification`) и пред-валидация JSON Schema.
- `orchestrator/goal_resolver.py` — привязка фразы пользователя к реальным объектам из `observe()` (все 4 цвета/падежи, точный ID, отлов дубликатов `ambiguous_goal`, отсутствующих `target_not_found` и неподдерживаемых `unsupported_goal` без движения).
- `orchestrator/failure_analysis.py` — классификация сбоев (`GRASP_FAILED`, `OBJECT_LOST` независимо от флага `retryable` в бэкенде, `GRIPPER_OCCUPIED` с авто-`release`), перепланирование (`build_plan`) и структурированный отчёт (`FinalReport`).
- `orchestrator/loop.py` и `orchestrator/_step_executor.py` — общий защищённый исполнитель движения и контур `single` по схеме Miro (`tool_catalog` → `observe` → `goal_check` → `verify` → `plan` → цикл шагов с проверкой схемы, инвариантов сцены и дедлайна → свежее `observe` + `verify` → `FailureAnalyzer`/переплан → `FinalReport`) с хуками `on_event` и `on_phase`.
- `orchestrator/planners/` — `DeterministicPlanner` (офлайн/бейзлайн) и `VLMPlanner` (`google/gemini-3.1-flash-lite` через RouterAI + резерв `local_qwen`).
- `orchestrator/roles/` — контракты 6 ролей VLM (`TaskPlan`, `ToolPlan`, `StepAssessment`, `RecoveryDecision`, `MissionAssessment`, `SubtaskAssessment`), по-ролевая маршрутизация со строгой привязкой ключа к хосту и списанием бюджета до HTTP-запроса (`RoleRoutingConfig`, `VLMRoleClient`) и офлайн `DeterministicRoleDecider`.
- `orchestrator/workflow.py` — двухконтурный оркестратор для режима `--orchestrator-mode roles` (внешний цикл подзадач `resolve_mission_from_observation` с проверкой порядка и дрейфа выполненных подзадач + внутренний цикл `ToolPlan`/`step_verify`/`recovery`/`subtask_verify` поверх общего `_step_executor.py`).
- `benchmarks/compare.py` — сравнительный runner на сопоставимых сценах (`fixed`, `deterministic`, `deterministic_roles`, `vlm_single`, `vlm_roles`) с едиными лимитами, инъекцией сбоя и сохранением JSONL/summary.
- `demo/` — локальный тестовый стенд (`127.0.0.1:8765`, один worker MuJoCo, живые камеры `Front`/`Wrist`, SSE-поток событий, таймлайн восстановления и `FinalReport`).

## Разнесение зон ответственности (4 участника)

| Участник | Зона ответственности | Владеемые пути | Не трогать без согласования |
| --- | --- | --- | --- |
| **Артём** (Antigravity + Codex) | Агентный цикл, общее ядро шага, каталог тулов, GoalResolver, FailureAnalyzer, CLI, VLM-планировщик, 6-ролевой workflow, локальный стенд | `orchestrator/`, `orchestrator/roles/`, `demo/`, `tests/test_contracts_and_loop.py`, `tests/test_demo_server.py`, `tests/test_recovery.py`, `tests/test_review_regressions.py`, `tests/test_roles_contracts_and_routing.py`, `tests/test_workflow_six_roles.py`, `tests/test_stage*.py`, `tests/test_vlm_planner.py` | `benchmarks/scenarios/`, `benchmarks/reports/` |
| **Влад** | Адаптер симулятора, протокол сбоев, снимки, возможности бэкенда | `plugins/oracle.py`, `tests/test_oracle_integration.py` | `orchestrator/loop.py`, `orchestrator/contracts.py` |
| **Ваня** | Постановка целей, сопоставимые сценарии, согласование метрики с Miro | `benchmarks/scenarios/`, раздел метрик в `docs/STATUS.md` | `orchestrator/`, `plugins/` |
| **Миша** | Независимые прогоны, отчёты, материалы для защиты | `benchmarks/reports/`, сценарии демо | `orchestrator/`, `plugins/` |

> **Правило общих файлов:** `AGENTS.md`, `docs/CONTRACTS.md`, `docs/STATUS.md` обновляются одним участником на этап в рамках согласованного коммита.

## Правила Git и коммитов
- Перед работой проверяйте `git remote -v` и текущую ветку. Не пушить напрямую в `main` без согласования; рабочая ветка цикла: `feat/oracle-agent-loop`.
- Формат коммитов: **Conventional Commits** (`feat(orchestrator): ...`, `test(...): ...`, `docs(...): ...`).
- Никогда не коммитить секреты (`.env`, API-ключи, токены), веса моделей и тяжёлые артефакты (>50 МБ).
- Изображения (base64/RGB) и секреты **не пишутся** в JSONL-журналы трасс.

## Быстрые команды проверки
```powershell
# 1. Быстрые unit-тесты (без MuJoCo, API и сети) — 185 тестов
.\.venv\Scripts\pytest.exe -v -m "not mujoco"

# 2. Полный набор тестов (включая 10 реальных MuJoCo-сценариев @ 234b140) — 195 тестов
.\.venv\Scripts\pytest.exe -v

# 2b. CLI (режим roles): два последовательных переноса на seed=0 в MuJoCo
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left, then move yellow_cube_01 to right" --backend oracle --seed 0 --orchestrator-mode roles --planner deterministic --trace-out artifacts/traces/roles_seed0_ordered_two_cubes.jsonl

# 2a. Стенд автоматически читает локальный .env. Переменные консоли приоритетны.
# Локальный тестовый стенд (окно симулятора Front/Wrist + окно ввода на 127.0.0.1:8765)
.\.venv\Scripts\python.exe -m demo.server --host 127.0.0.1 --port 8765 --backend oracle

# Стресс-набор оркестратора (100 сценариев)
.\.venv\Scripts\pytest.exe -v tests/test_adversarial_100.py

# 3. CLI: штатный перенос на seed=0 в MuJoCo с записью журнала
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle --seed 0 --trace-out artifacts/traces/seed0_nominal_transfer.jsonl

# 4. CLI: отказ первого захвата (GRASP_FAILED, injected_adapter_fault)
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle-fault --seed 0 --trace-out artifacts/traces/seed0_injected_fault_recovery.jsonl

# 5. CLI: потеря при переносе (OBJECT_LOST, injected_adapter_fault)
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle-object-lost --seed 0 --trace-out artifacts/traces/seed0_injected_object_lost_recovery.jsonl

# 6. Live VLM smoke (RouterAI Gemini 3.1 Flash-Lite при локальном MTR_API_KEY)
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile routerai --frame-mode front --fault-mode grasp_failed --seed 0
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile routerai --frame-mode front --fault-mode object_lost --seed 0 --skip-visual-probe
```
