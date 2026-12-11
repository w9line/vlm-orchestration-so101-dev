# Перенос VLM-оркестратора на физическую руку SO-101

Этот документ переносит контекст из симуляторной ветки [`artem/aruco-live-bench`](https://github.com/w9line/vlm-orchestration-so101-dev/tree/artem/aruco-live-bench) (зафиксирована на коммите `54b0f8f`) для разработки реального аппаратного плагина в отдельной ветке `artem/real-so101`.

## 1. Архитектура и точка разделения
6-ролевой VLM-оркестратор и веб-стенд **переписывать не нужно** — они работают поверх интерфейса `RobotPlugin` (`orchestrator/contracts.py`):
- **Оставляем без изменений логики:**
  - `orchestrator/contracts.py` — контракт `RobotPlugin`, `ToolSpec`, `ToolResult`, `ErrorInfo`, схемы валидации.
  - `orchestrator/open_tool_loop.py` — 6-ролевой цикл (`decompose`, `tool_plan`, `step_verify`, `recovery`, `subtask_verify`, `mission_verify`) и модели по умолчанию `DEFAULT_ARUCO_ROLE_MODELS` (`deepseek/deepseek-v4.1-flash`, `openai/gpt-5.6-luna`, `anthropic/claude-haiku-5.5`).
  - `plugins/aruco_tools.py` — эталонный адаптер симулятора `ArucoToolsPluginAdapter` (ориентир по именам и контрактам инструментов).
- **Что создаём / расширяем:**
  - Новый аппаратный адаптер `plugins/real_so101.py` (`RealSO101PluginAdapter`) с теми же инструментами и строгими лимитами безопасности.
  - Подключение нового `backend` в `demo/server.py` (рядом с `aruco` и `oracle`), чтобы управлять реальной рукой и видеть живые кадры двух камер прямо в веб-стенде (`http://127.0.0.1:8765`).

## 2. Подтверждённое железо и окружение (Windows)
- **Целевая ОС:** Windows (`C:\Users\Artem\.gemini\antigravity\scratch\vlm-orchestration-so101-dev`).
- **Плата управления:** `Bus Servo Driver Board` по USB (без ESP32; работает как USB-UART мост -> виртуальный COM-порт Windows для шины Feetech STS3215 на `1 Mbps`) + внешнее питание 7.4V/12V под сервы. На момент старта к ПК физически ещё не подключена.
- **Сервы:** 6× Feetech STS3215 (по словам пользователя, ID моторов уже предварительно пронумерованы — проверяется на Этапе 1 с `Torque_Enable = 0`).
- **Камеры (2 стационарные USB-камеры):**
  1. `overhead` — закреплена сверху, смотрит вертикально вниз (точные `(X, Y)` кубиков, коробки и свободных зон).
  2. `side` — стоит на столе сбоку (высота `Z`, контроль захвата, стенок коробки и стопок `stack`, наглядный кадр для VLM).
- **Состояние `.venv` на старте ветки:**
  - Установлены: `cv2`, `numpy`, `mujoco`.
  - Отсутствуют: `pyserial`, `feetech-servo-sdk`, `placo`, `lerobot`.

## 3. Обязательные правила безопасности и скиллы (Robotics plugin)
Перед любым кодом управления физической рукой загрузить и соблюдать:
- Скиллы установленного плагина Robotics: `so101-bringup`, `workspace-calibration`, `rgb-object-localization`, `pick-and-place`, `motion-planning`, `visual-servoing`.
- Правила `physical_robot_safety.md` и `so101-bringup`:
  1. **Скорость:** старт `<= 0.50 rad/s`, жёсткий потолок `<= 1.00 rad/s`; плавная косинусная интерполяция, никаких резких скачков.
  2. **Безопасная парковка:** перед `Torque_Enable = 0` или выходом (`finally`, `SIGINT`/`SIGTERM`) рука должна отойти от препятствий и плавно вернуться в `rest_pose` через промежуточную `pre-park` позу (чтобы избежать самоколлизии).
  3. **Разделение VLM-сети и шины моторов:** HTTP-запросы к RouterAI занимают 2–20 с — нельзя блокировать поток/таймауты удержания моторов или оставлять захват жёстко упёртым на десятки секунд во избежание перегрева/отвала STS3215.
  4. **Камеры на USB 2.0:** использовать `MJPG` и сбрасывать буферные кадры OpenCV после движения руки перед детекцией.

## 4. План работ по этапам
- **Этап 0 (без подключённого робота):** поставить в `.venv` `pyserial`, `feetech-servo-sdk`, `placo` (+ `so101_new_calib.urdf`), написать каркас `plugins/real_so101.py` (`--dry-run`, лимиты, `pre-park`, `finally`-парковка), юнит-тесты и переключатель backend в `demo/server.py`.
- **Этап 1 (подключить USB + питание, `Torque OFF`):** найти COM-порт, прочитать все 6 STS3215 и EEPROM-калибровку без включения момента (`calibrate.py --check`), при необходимости откалибровать пределы, провести безопасный тест `wave.py`.
- **Этап 2 (2 USB-камеры и калибровка стола):** найти индексы `overhead` и `side`, включить `MJPG`, откалибровать плоскость стола (`overhead`), высоту `z_table` / коробки / кубиков и цветовые пороги RGB-детектора под реальное освещение.
- **Этап 3 (живые инструменты и 6-ролевой прогон):** подключить `observe`, `get_frame`, `home`, `move_to`, `pick` (с контролем `Present_Load`), `place` / `place_left|center|right` / `stack_cube` и `verify_*`, затем прогнать первые реальные команды через веб-стенд.

## 5. Точки отката
- Рабочая версия симулятора (`vlm-orchestration-so101-dev`): ветка `artem/aruco-live-bench` (`54b0f8f`).
- Оригинальный baseline до ArUco-переезда: `archive/oracle-baseline-98f23cd`.
- Локальный клон симулятора с правками (`so101_ArUco-tools`): ветка `local/combined-aruco-v2` (`12af7f6`), экспорт патча лежит в `patches/so101_aruco_fixes_12af7f6.patch`.
