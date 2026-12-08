# Статус проекта (`docs/STATUS.md`)

Последнее обновление: 2026-12-08 · ветка `feat/oracle-agent-loop`

## Подтверждённые этапы
- [x] **Этап 1 — Базовые контракты и каркас (`5ab3cfb` → `635860e`):** определены порты (`RobotPlugin`, `Planner`), строгий `Decision.from_dict`, `ToolCatalog`, `GoalResolver` (привязка к живому `observe()` с отловом дубликатов цветов/падежей/неподдерживаемых целей) и контракты плана/сбоя `v0.3`.
- [x] **Этап 2 — MuJoCo-адаптер и полный цикл по схеме Miro (`3fbaa10` → `22cb904`):** подключён `so101-oracle-backend@234b1404f5febf08d888aa3992957b3b0c68f4e1`, добавлены `FailureAnalyzer` (включая перепланирование `OBJECT_LOST` несмотря на `retryable=False` в бэкенде), явный `ExecutionPlan`, авто-`release` чужого объекта в захвате, `obs_seq` в трассах и `FinalReport`.
- [x] **Этап 3 — Обновлённый VLM-планировщик (`afd7ef7` → `5881f6c`):** `VLMPlanner` (`google/gemini-3.1-flash-lite` через RouterAI + резерв `local_qwen`) получает динамический каталог тулов (включая `release`), `active_plan`, `obs_seq`, `failure_analysis` и свежий PNG с камеры; `vlm_smoke.py` формирует список объектов сцены динамически.
- [x] **Этап 4 — Расширенная проверка поведения, сбоев и реального MuJoCo (`4daeabe`):**
  - **61/61 тест пройден (`pytest -v`, 5.68 s):** `53/53` быстрых офлайн-тестов (`-m "not mujoco"`) + `8/8` интеграционных тестов в реальном MuJoCo (включая регрессии P1/P2 и аудит-фиксы: корректный сдвиг плана без ложных `plan_updated`, чистый regex `FinalReport`, границы слов и конфликтующие цвета в `GoalResolver`, запись трассы при отказе в CLI и разведение бюджетных причин):
    - разные цели на одной сцене `seed=0`: `red_cube_01 → left` и `yellow_cube_01 → right` (`goal_satisfied: true`);
    - разные seed: `seed=2` (`green_cube_01 → right`), `seed=3` (`red_cube_01 → left`), `seed=4` (`blue_cube_01 → right`);
    - **естественное восстановление в MuJoCo без инъекции:** `seed=4` (`yellow_cube_01 → left`, естественный `GRASP_FAILED` на 1-м захвате → повторный `pick` → `place` → `verify=true`, `fault_source=None`);
    - синтетический `GRASP_FAILED` на `seed=0` (`artifacts/traces/seed0_injected_fault_recovery.jsonl`);
    - синтетический физический `OBJECT_LOST` (через `release` на 1-м `place`, `retryable=False` от бэкенда) на `seed=0` (`artifacts/traces/seed0_injected_object_lost_recovery.jsonl`);
    - авто-`release` чужого предмета (`yellow_cube_01`) → `pick(red_cube_01)` → `place(left)` → `verify=true` в реальном MuJoCo на `seed=0`.
- [x] **Живые проверки VLM (`google/gemini-3.1-flash-lite` через RouterAI, `frame_mode=front`, `seed=0`):**
  - **Слепая проверка зрения (2 кадра MuJoCo без телеметрии):** `2/2` (`pick` до захвата → `place` в удержании).
  - **Сквозное восстановление `GRASP_FAILED`:** `pick(failed)` → `pick(completed)` → `place(completed)` → `goal_satisfied: true` (`9.77 s` / `43.33 s`, ~`0.08–0.18 ₽`).
  - **Сквозное восстановление `OBJECT_LOST`:** `pick(ok)` → `place(OBJECT_LOST)` → перепланирование `pick(ok)` → `place(ok)` → `goal_satisfied: true` (`4` запроса, `9579` токенов, `0.2716 ₽`).
  - **Другая цель на том же `seed=0` (`Move yellow cube to right`):** `pick(yellow_cube_01)` → `place(right)` → `goal_satisfied: true` (`15.08 s`, `2` запроса, `4650` токенов, `0.1320 ₽`).
- [x] **Локальный тестовый стенд (`demo/server.py`, `demo/index.html`):**
  - **67/67 тестов пройдены (`pytest -v --ignore=tests/test_adversarial_100.py`):** добавлено 6 тестов `tests/test_demo_server.py` (строгий `127.0.0.1`, сокрытие `MTR_API_KEY`, SSE-поток восстановления, PNG-кадры `front`/`wrist`, `409 Conflict`, отказ без движения и реальный прогон MuJoCo с потоком `live_frame` + `phase`).
  - **Сквозная проверка в браузере в реальном времени (`http://127.0.0.1:8765`, `seed=0`, `playback_speed=1.0×`, `Deterministic` + искусственный `GRASP_FAILED`):** обе камеры `CAM · FRONT` и `CAM · WRIST` транслировали движение руки (`178` сохранённых пар кадров за `22.1 s` при `sim_time_s = 17.23 s`), живой степпер показал фазы `analyzing` → `executing` → `Завершено`, видеоплеер повтора и скраббер кадров работают без ошибок JS.
- [ ] **Этап 5 — Сравнительный бенчмарк (10 seed, цель ≥8/10):** ожидает согласования протокола сбоя и 10 seed с Владом и Ваней.
- [x] **Архитектура 6 ролей VLM — Этап 1 (`orchestrator/roles/`):** добавлены строгие контракты всех 6 ролей, по-ролевая маршрутизация на `google/gemini-3.1-flash-lite` (RouterAI) с `frame_mode="front"` для `step_verify`, `VLMRoleClient`, `DeterministicRoleDecider` и офлайн-тесты форматов (`tests/test_roles_contracts_and_routing.py`).
- [x] **Архитектура 6 ролей VLM — Этап 2 (`orchestrator/_step_executor.py`, `orchestrator/workflow.py`, `orchestrator/cli.py`):**
  - Закрыты 3 замечания ревью: привязка API-ключа к хосту и скрытие из `repr(RoleRoute)`, списание бюджета ролей **до** каждого HTTP-запроса и безопасная обработка `{"choices":[null]}` (`16` тестов в `tests/test_roles_contracts_and_routing.py`).
  - Общее ядро шага вынесено в `orchestrator/_step_executor.py`; регрессии `single` пройдены без потерь (`185` тестов).
  - Подключён режим `--orchestrator-mode roles` (`orchestrator/workflow.py` + `tests/test_workflow_six_roles.py`, всего **`195/195` тестов**): подтверждены штатный перенос (без вызова `recovery`), два упорядоченных переноса в MuJoCo (`red_cube_01 -> left`, затем `yellow_cube_01 -> right`), восстановление `GRASP_FAILED` на `seed=0`, отказ переставленного `TaskPlan` до движения, блокировка дрейфа первого кубика после второго переноса и повтор `OBJECT_LOST` через `pick -> place`, а также жёсткая остановка без лишних вызовов ролей 3/4.
  - Трассы MuJoCo (`roles`, deterministic): `artifacts/traces/roles_seed0_nominal.jsonl`, `artifacts/traces/roles_seed0_ordered_two_cubes.jsonl`, `artifacts/traces/roles_seed0_grasp_recovery.jsonl`.
- [x] **Живой прогон 6 ролей на `google/gemini-3.1-flash-lite` (RouterAI, `seed=0`, `step_verify` с `frame_mode="front"`):**
  - Предварительно закрыты защита от смешивания `MTR_*`/`ROUTERAI_*` (в `RoleRoutingConfig` и `VLMConfig`) и передача `state_before` + `input_obs_seq` в `step_verify`; полный прогон: **`196/196` тестов за `27.24 s`**.
  - **Штатный перенос (`live_vlm_roles_seed0_nominal.jsonl`):** `goal_satisfied=True`, `6` HTTP-запросов (`0` repair, `recovery` не вызывалась), `step_verify` с PNG `front` (`2/2`), `22.83 s`, `6792` токенов, `0.2345 ₽`.
  - **Два упорядоченных кубика (`live_vlm_roles_seed0_ordered_two_cubes.jsonl`):** `red_cube_01 -> left`, затем `yellow_cube_01 -> right`, `goal_satisfied=True`, `10` HTTP-запросов (`0` repair), `step_verify` с PNG `front` (`4/4`), `62.88 s`, `12586` токенов, `0.4081 ₽`.
  - **Восстановление `GRASP_FAILED` (`live_vlm_roles_seed0_grasp_recovery.jsonl`):** `goal_satisfied=True`, `9` HTTP-запросов (`0` repair, `step_verify(failed)` → `recovery` → `tool_plan v2` на `obs_seq=2` → `pick` → `place`), `step_verify` с PNG `front` (`3/3`), `22.25 s`, `10586` токенов, `0.3404 ₽`.
- [x] **Фикс `single` + инфраструктура сравнения `benchmarks/compare.py`:**
  - Закрыто наследование ключа RouterAI при смене хоста через `--vlm-base-url` / `VLMConfig.from_env` (`auth_mode="none"` / `--vlm-no-auth` / `--vlm-api-key-env`), ключ скрыт из `repr(VLMConfig)`.
  - Добавлен сопоставимый runner `benchmarks/compare.py` (`fixed`, `deterministic`, `deterministic_roles`, `vlm_single`, `vlm_roles`) с построчной записью JSONL после каждого эпизода, единым до-HTTP подсчётом `http_requests`, разделением `cost_known` / `cost_rub=None` и точным разделением инъекционного и естественного сбоя (`faults_triggered` по метке `synthetic_interface_fault` + `passed_after_target_fault` + `natural_fault_episodes`); на `seed=0` (`grasp_failed`, offline MuJoCo): `fixed` `0/1` (`passed_after_target_fault=0`), `deterministic` `1/1` (`passed_after_target_fault=1`), `deterministic_roles` `1/1` (`passed_after_target_fault=1`, `artifacts/benchmarks/seed0_grasp_failed_compare.jsonl`).
  - Предложенный протокол серии на 10 seed (`≥8/10`) для согласования с Ваней и Владом: перенос `red_cube_01 -> left`, синтетический `GRASP_FAILED` на первом `pick`, единые лимиты (`max_actions=8`, `max_pick_attempts=2`, `timeout_s=120.0`), фиксация 10 `seed`, правил учёта сетевых сбоев и `faults_triggered` по режимам `fixed`, `deterministic`, `vlm_single`, `vlm_roles`. Платная серия до согласования не запускалась.

## Известные ограничения
1. **Проходимость разных кубиков в `so101-oracle-backend@234b140`:** в ходе проверки `seeds 0..4` подтверждено, что `blue_cube_01` на `seeds 0..3` даёт `TARGET_UNREACHABLE`/`GRASP_FAILED`, а `green_cube_01` на `seed=0` даёт `GRASP_FAILED` + `OBJECT_LOST` на `place` (исчерпывая `max_pick_attempts=2`). Эти ограничения физики бэкенда фиксируются честно и не маскируются оркестратором.
2. **Объём следующей итерации:** одиночные переносы кубиков в регионы (`left`/`center`/`right`) полностью отлажены; контейнер (`green_container_01`) и многообъектная сортировка вынесены в расширение при необходимости.
3. **Физический стенд SO-101 и бенчмарк 8/10:** требуют отдельного адаптера стенда и согласованного командой протокола сбоев.

## Проверка на 8 декабря 2026 года

- Стресс-набор: 100/100. На исходной ревизии провалились 13 сценариев. Исправлены 12 дефектов/краевых случаев в распознавании отрицания, каталоге, дедлайне, observe, отчёте о выполненном действии, PNG и сериализации. В одном тесте уточнено ожидаемое target_not_found для отсутствующего предмета по контракту v0.3.
- Локальный стенд автоматически читает настройки моделей из .env. На Windows второй сервер на одном порту завершается с пояснением. При отказе запуска эпизода интерфейс показывает причину. Добавлены два теста стенда. Итого 169 тестов, из них 9 с MuJoCo.
