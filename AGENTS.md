# AGENTS.md — Командная карта для AI-агентов (Импульс ИИ 5.0 · Яндекс)

Этот файл читают AI-агенты всех четырёх участников команды (Antigravity, Codex, Cursor, Claude и др.), чтобы работать параллельно без конфликтов в Git и не ломать чужие модули.

## Репозиторий и окружение
- **Тестовый репозиторий (активная разработка цикла):** `w9line/vlm-orchestration-so101-dev`
- **Зависимость симулятора (read-only pin):** `w9line/so101-oracle-backend` @ `234b1404f5febf08d888aa3992957b3b0c68f4e1`
- **Python:** `>=3.12` (проверено на `Python 3.12.10`).
- **Windows / LF-правило:** при клонировании `so101-oracle-backend` и этого репо на Windows обязательно использовать LF (`git clone -c core.autocrlf=false ...`). В этом репозитории `.gitattributes` фиксирует LF для всех исходников и XML. CRLF ломает длину XML-ассетов симулятора!

## Разнесение зон ответственности (4 участника)

| Участник | Зона ответственности | Владеемые пути | Не трогать без согласования |
| --- | --- | --- | --- |
| **Артём** (Antigravity + Codex) | Агентный цикл, контракты, валидация, CLI, VLM-планировщик | `orchestrator/contracts.py`, `orchestrator/loop.py`, `orchestrator/cli.py`, `orchestrator/planners/`, `tests/test_contracts_and_loop.py`, `tests/test_recovery.py` | `benchmarks/scenarios/`, `benchmarks/reports/` |
| **Влад** | Адаптер симулятора, протокол сбоев, снимки, возможности бэкенда | `plugins/oracle.py`, `tests/test_oracle_integration.py` | `orchestrator/loop.py`, `orchestrator/contracts.py` |
| **Ваня** | Постановка целей, сопоставимые сценарии, согласование метрики с Miro | `benchmarks/scenarios/`, раздел метрик в `docs/STATUS.md` | `orchestrator/`, `plugins/` |
| **Миша** | Независимые прогоны, отчёты, материалы для защиты | `benchmarks/reports/`, сценарии демо | `orchestrator/`, `plugins/` |

> **Правило общих файлов:** `AGENTS.md`, `docs/CONTRACTS.md`, `docs/STATUS.md` обновляются одним участником на этап в рамках согласованного коммита.

## Правила Git и коммитов
- Перед работой проверяйте `git remote -v` и текущую ветку. Не пушить напрямую в `main` без согласования; рабочая ветка цикла: `feat/oracle-agent-loop`.
- Формат коммитов: **Conventional Commits** (`feat(contracts): ...`, `feat(orchestrator): ...`, `test(...): ...`, `docs(...): ...`).
- Никогда не коммитить секреты (`.env`, API-ключи, токены), веса моделей и тяжёлые артефакты (>50 МБ).
- Изображения (base64/RGB) и секреты **не пишутся** в JSONL-журналы трасс.

## Быстрые команды проверки
```powershell
# 1. Быстрые unit-тесты (без MuJoCo, API и сети)
.\.venv\Scripts\pytest.exe -v -m "not mujoco"

# 2. Полный набор тестов (включая реальный MuJoCo @ 234b140)
.\.venv\Scripts\pytest.exe -v

# 3. CLI: штатный перенос на seed=0 в MuJoCo с записью журнала
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle --seed 0 --trace-out artifacts/traces/seed0_nominal_transfer.jsonl

# 4. CLI: отказ первого захвата (injected_adapter_fault) и ограниченное восстановление
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle-fault --seed 0 --trace-out artifacts/traces/seed0_injected_fault_recovery.jsonl

# 5. Live VLM smoke (RouterAI Gemini 3.1 Flash-Lite при локальном MTR_API_KEY или резервный Qwen на 127.0.0.1:8080)
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile mtr --frame-mode front --seed 0
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile local_qwen --frame-mode front --seed 0
```
