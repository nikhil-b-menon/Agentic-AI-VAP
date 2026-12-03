# Capstone 1 — Autonomous IoT Fleet Fault & Thermal Derating Agent

An error-recovering ReAct agent for industrial MOSFET / 24V motor-node fleets. It validates edge telemetry, quarantines corrupt `NaN`/malformed rows, retrieves hardware limits from ChromaDB, computes Pareto maintenance severity & thermal derating, and accelerates across sessions via episodic AAR memory.

## Architecture

```mermaid
flowchart LR
    T["Edge Telemetry (data/fleet_telemetry.json)"] --> Tools["7 Sandboxed Tools (tools.py)"]
    Tools -->|"Safe Path & NaN Guards"| Q["Quarantine Log (out/quarantined_nodes.json)"]
    Tools <-->|"Domain Specs & AAR Memory"| DB["ChromaDB (capstone_memory/)"]
    Tools -->|"Pareto Scoring & Derating"| Agent["Bounded ReAct Loop (agent.py)"]
    Agent -->|"ASCII Chart + Safe Load %"| Report["Pareto Audit Report (out/iot_report.md)"]
```

## Before vs. After Benchmark

| Metric | Starter Baseline | Upgraded Capstone 1 |
| --- | --- | --- |
| Registered Tools (`TOOL_REGISTRY`) | 4 tools (`list_dir`, `read_telemetry`, `query_specs`, `write_report`) | **7 tools** (+ `estimate_maintenance_priority`, `rank_faults_pareto`, `calculate_thermal_derating`) |
| Automated Pytest Coverage | 2 tests | **8 tests** (all 5 fault classes, scoring, derating, quarantine log, Groq 400/429 retry) |
| Agent Steps (Cold -> Warm Recall) | 5 cold steps -> 3 warm steps | **6 cold steps -> 4 warm steps (`recalled: 1`)** with full Pareto + derating output |
| Corrupt Telemetry Handling | In-memory quarantine list only | Quarantined + exported audit log (`out/quarantined_nodes.json`) |
| Fault Reporting | Flat node ID list | ASCII Pareto bar chart + ranked Markdown table with `Safe Load %` |

## Quick-Start Commands

```powershell
uv run python capstone_1_iot/ingest.py
uv run python capstone_1_iot/agent.py --mock-llm
uv run python capstone_1_iot/agent.py
uv run pytest capstone_1_iot/test_tools.py -v
```

## Pareto Fault Ranking Preview

```text
NODE-02  | ████████   75 (CRITICAL)
NODE-12  | ████████   75 (CRITICAL)
NODE-07  | ████       40 (HIGH)
NODE-06  | ████       35 (HIGH)
NODE-04  | ██         25 (MEDIUM)
NODE-08  | ██         25 (MEDIUM)
NODE-11  | ██         20 (MEDIUM)
```

- **Top Critical Nodes (`75 / 100`)**: `NODE-02` (`94.8°C`, `50.4%` safe load — `SHUTDOWN_REQUIRED`) and `NODE-12` (`91.2°C`, `57.6%` safe load — `SHUTDOWN_REQUIRED`).
- **Quarantined Rows**: `NODE-10` (`vds_peak_v: "NaN"`) and row `10` (missing `node_id`) are safely isolated in `out/quarantined_nodes.json`.
