# vlm-orchestration-so101-dev

VLM-ready bounded agent loop and swappable plugin adapters for the SO-101 manipulation case (**Импульс ИИ 5.0 · команда «Яндекс»**, contract `v0.3`).

## Features
- **Full Miro-aligned agent loop (`orchestrator/loop.py`):**
  `ToolCatalog` (`list_tools`) → `observe` → `GoalResolver` → `verify` → `ExecutionPlan` → step loop (`choose` → schema + state precondition + deadline validation → `pick`/`place`/`release` → fresh `observe` + independent `verify` → `FailureAnalyzer` & replan) → `FinalReport`.
- **Observation-grounded `GoalResolver` (`orchestrator/goal_resolver.py`):** resolves EN/RU color, case, or explicit object ID against live `observe()` objects; rejects duplicate-color ambiguity (`ambiguous_goal`), missing objects (`target_not_found`), and unsupported actions (`unsupported_goal`) with zero motion.
- **Failure analysis & replanning (`orchestrator/failure_analysis.py`):** recovers cleanly from `GRASP_FAILED`, `OBJECT_LOST` (even when backend emits `retryable=False`), state drift between steps, and automatically inserts `release` when holding a foreign object.
- **Swappable plugins (`plugins/`):**
  - `MockOraclePlugin` (`plugins/mock.py`) — dependency-free stub for fast offline tests.
  - `OraclePluginAdapter` (`plugins/oracle.py`) — MuJoCo simulator adapter pinned to `so101-oracle-backend@234b1404f5febf08d888aa3992957b3b0c68f4e1`.
  - `SyntheticFirstGraspFaultPlugin` & `SyntheticFirstPlaceObjectLostPlugin` (`injected_adapter_fault`) — synthetic fault wrappers for reproducible recovery tests.
- **Swappable planners (`orchestrator/planners/`):**
  - `DeterministicPlanner` — rule-based baseline operating on the exact same `StepContext` (`obs_seq`, `plan`, `failure_analysis`).
  - `VLMPlanner` — sequential OpenAI-compatible Chat Completions client defaulting to **Gemini 3.1 Flash-Lite** (`google/gemini-3.1-flash-lite`) via **RouterAI** (`https://routerai.ru/api/v1`, key in local `MTR_API_KEY`), with local fallback `qwen4-35b-a3b-uncensored` (`http://127.0.0.1:8080/v1`) and stdlib `rgb8/base64 → PNG` frame encoding.
- **Local simulator test bench (`demo/`):** single-worker `127.0.0.1:8765` HTTP/SSE panel displaying live **Front** & **Wrist** MuJoCo camera streams, scene object state, command input & quick presets, `Deterministic` / `VLM` planner toggle, explicit synthetic fault switches (`grasp_failed`, `object_lost`), live `ExecutionPlan` & `FailureAnalysis` timeline, frame history scrubbing, and `FinalReport`.
- **Team-ready AI docs:** [AGENTS.md](AGENTS.md), [docs/CONTRACTS.md](docs/CONTRACTS.md), [docs/STATUS.md](docs/STATUS.md).

## Tech Stack
- Python `>=3.12` (verified on `3.12.10` / Windows)
- `pytest` (fast offline unit suite: **160/160 passed**)
- `so101-oracle-backend` @ `234b140` + `mujoco 4.1.0` (full suite including 8 MuJoCo scenarios: **66/66 passed**)

## Getting Started (Windows PowerShell)

> **Important (Windows LF rule):** always clone with `core.autocrlf=false` so MuJoCo XML asset byte lengths stay intact.

```powershell
git clone -c core.autocrlf=false https://github.com/w9line/vlm-orchestration-so101-dev.git
cd vlm-orchestration-so101-dev
git checkout feat/oracle-agent-loop

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip pytest
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

### Fast offline tests (no MuJoCo, API, or network)
```powershell
.\.venv\Scripts\pytest.exe -v -m "not mujoco"
```

### MuJoCo integration tests & seed-0 CLI traces
Install the pinned simulator backend from an LF checkout:
```powershell
git clone -c core.autocrlf=false https://github.com/w9line/so101-oracle-backend.git ..\so101-oracle-backend
git -C ..\so101-oracle-backend checkout 234b1404f5febf08d888aa3992957b3b0c68f4e1
.\.venv\Scripts\python.exe -m pip install ..\so101-oracle-backend
```

Run the full test suite and CLI scenarios:
```powershell
.\.venv\Scripts\pytest.exe -v

# 1. Nominal transfer (red_cube_01 -> left, seed=0)
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle --seed 0 --trace-out artifacts/traces/seed0_nominal_transfer.jsonl

# 2. Synthetic first GRASP_FAILED (injected_adapter_fault) + bounded recovery
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle-fault --seed 0 --trace-out artifacts/traces/seed0_injected_fault_recovery.jsonl

# 3. Synthetic first OBJECT_LOST (injected_adapter_fault) + replanning
.\.venv\Scripts\python.exe -m orchestrator.cli --instruction "Move red_cube_01 to left" --backend oracle-object-lost --seed 0 --trace-out artifacts/traces/seed0_injected_object_lost_recovery.jsonl

# 4. Local Simulator Test Bench UI (http://127.0.0.1:8765)
.\.venv\Scripts\python.exe -m demo.server --host 127.0.0.1 --port 8765 --backend oracle
```

## Configuration (Live VLM)
Copy .env.example to .env in the repository root and fill MTR_API_KEY or ROUTERAI_API_KEY. The demo server reads .env at startup and keeps values already set in the shell. Restart the server after changing the file. On Windows only one server can bind to the same loopback port. If 8765 is already in use, stop the old server or choose another --port and open the matching URL. Run the independent 100-case regression suite with `.\.venv\Scripts\pytest.exe -v tests/test_adversarial_100.py`.

The CLI smoke runner reads exported environment variables:

```powershell
# RouterAI (Gemini 3.1 Flash-Lite — primary VLM planner)
$env:MTR_BASE_URL = "https://routerai.ru/api/v1"
$env:MTR_MODEL    = "google/gemini-3.1-flash-lite"
$env:MTR_API_KEY  = "<your-local-routerai-api-key>"

.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile routerai --frame-mode front --fault-mode grasp_failed --seed 0
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile routerai --frame-mode front --fault-mode object_lost --seed 0 --skip-visual-probe

# Local fallback (Qwen4-35B-A3B via SSH tunnel on 127.0.0.1:8080)
.\.venv\Scripts\python.exe -m orchestrator.vlm_smoke --profile local_qwen --frame-mode front --seed 0
```

## Repository Map & Team Ownership
See [AGENTS.md](AGENTS.md) for path ownership across all 4 team members, [docs/CONTRACTS.md](docs/CONTRACTS.md) for plugin/planner contracts, and [docs/STATUS.md](docs/STATUS.md) for current milestone status and open items.
