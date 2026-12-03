"""Capstone 1 (IoT Fleet): ReAct loop that finds and reports hardware faults."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY, calculate_thermal_derating
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY, calculate_thermal_derating

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_telemetry|query_specs|write_report|estimate_maintenance_priority|rank_faults_pareto|calculate_thermal_derating|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_telemetry(filepath), query_specs(query_text), write_report(filepath, content), "
                    "estimate_maintenance_priority(node_id, vds_peak_v, temp_c, bus_v), rank_faults_pareto(filepath), calculate_thermal_derating(temp_c), FINAL_ANSWER(). "
                    "Always call rank_faults_pareto(filepath) (which uses estimate_maintenance_priority) after locating telemetry, and compute Safe Load % via calculate_thermal_derating(temp_c). "
                    "In 'out/iot_report.md', include: (1) an ASCII Pareto severity bar chart using '█' blocks, "
                    "(2) a Markdown fault table with Node ID, Severity Score, Priority, Safe Load %, and Recommendations, and "
                    "(3) a line noting corrupt rows were exported to 'out/quarantined_nodes.json'. "
                    "Use relative workspace paths (e.g. 'data', 'out/iot_report.md')."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": trace[-5:]})},
        ],
        "temperature": 0.1,
        "max_tokens": 650,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = None
    last_status: int | None = None
    max_attempts = 3
    for attempt in range(max_attempts):
        req_body = dict(payload)
        if attempt >= 1 and last_status == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 700
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=req_body,
                timeout=30,
            )
            status_code = getattr(resp, "status_code", 200)
            if status_code in (400, 429):
                raise requests.HTTPError(f"{status_code} error from Groq API", response=resp)
            resp.raise_for_status()
            break
        except requests.HTTPError as exc:
            err_resp = exc.response if exc.response is not None else resp
            status_code = getattr(err_resp, "status_code", None)
            last_status = status_code
            if status_code not in (400, 429) or attempt == max_attempts - 1:
                raise
            headers = getattr(err_resp, "headers", {}) or {}
            backoff = 0.5 * (2 ** attempt)
            wait_s = min(float(headers["Retry-After"]), 25.0) if (status_code == 429 and "Retry-After" in headers) else backoff
            time.sleep(wait_s)
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], telemetry_rel: str, workdir: Path | None = None) -> dict:
    warm = any("fleet_telemetry" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read data telemetry directly.", "tool": "read_telemetry", "args": {"filepath": telemetry_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Try default telemetry filename.", "tool": "read_telemetry", "args": {"filepath": "missing_fleet.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by listing data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = telemetry_rel if (telemetry_rel != "data/fleet_telemetry.json") else f"data/{entries[0]}" if entries else telemetry_rel
            return {"thought": f"Inspect discovered file {target}.", "tool": "read_telemetry", "args": {"filepath": target}}

    # Query domain spec, rank faults via rank_faults_pareto, and write Markdown table report
    telemetry_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "read_telemetry" and r["observation"].get("ok")), {})
    resolved_filepath = telemetry_step.get("filepath", telemetry_rel)
    records = telemetry_step.get("records", [])
    quarantined = telemetry_step.get("quarantined", [])

    if not any(r["tool"] == "query_specs" for r in trace):
        return {"thought": "Check IRF540N Vds & thermal limits from Chroma specs.", "tool": "query_specs", "args": {"query_text": "MOSFET max Vds and enclosure temperature"}}

    if not any(r["tool"] == "rank_faults_pareto" and r["observation"].get("ok") for r in trace):
        return {
            "thought": f"Rank faulty nodes by Pareto severity score using rank_faults_pareto on {resolved_filepath}.",
            "tool": "rank_faults_pareto",
            "args": {"filepath": resolved_filepath},
        }

    pareto_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "rank_faults_pareto" and r["observation"].get("ok")), {})
    ranked_faults = pareto_step.get("ranked_faults", [])
    quarantined_count = pareto_step.get("quarantined_count", len(quarantined))
    quarantine_log = pareto_step.get("quarantine_log", "out/quarantined_nodes.json")
    active_workdir = workdir or Path(__file__).resolve().parent

    bar_lines = []
    for fault in ranked_faults:
        score = int(fault.get("severity_score", 0))
        blocks = max(1, round(score / 10))
        bar_lines.append(f"{fault['node_id']:<8} | {'█' * blocks:<10} {score:>3} ({fault['priority']})")
    if not bar_lines:
        bar_lines.append("No faulty nodes detected.")

    table_rows = [
        "| Node ID | Severity Score | Priority | Safe Load % | Recommendations |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for fault in ranked_faults:
        derating = calculate_thermal_derating(active_workdir, fault.get("temp_c", 0.0))
        safe_load = f"{derating['safe_load_pct']:.1f}% ({derating['status']})" if derating.get("ok") else "N/A"
        recs = "; ".join(fault.get("recommendations", [])) or "None"
        table_rows.append(
            f"| {fault['node_id']} | {fault['severity_score']} | {fault['priority']} | {safe_load} | {recs} |"
        )
    if not ranked_faults:
        table_rows.append("| None | 0 | LOW | 100.0% (NOMINAL) | No faults detected |")

    report = (
        "# IoT Fleet Fault Diagnosis Report\n\n"
        f"- **Valid Nodes Analyzed**: {len(records)}\n"
        f"- **Faulty Nodes Ranked**: {len(ranked_faults)}\n"
        f"- **Quarantined Corrupt Rows**: {quarantined_count}\n"
        f"- **Quarantine Audit Log**: Corrupt rows exported to `{quarantine_log}`\n\n"
        "## Pareto Severity Bar Chart\n\n"
        "```text\n"
        + "\n".join(bar_lines)
        + "\n```\n\n"
        "## Pareto Maintenance Priority & Thermal Derating Table\n\n"
        + "\n".join(table_rows)
        + "\n"
    )
    return {"thought": "Generate final IoT diagnostic Markdown report with ASCII Pareto chart and Safe Load %.", "tool": "write_report", "args": {"filepath": "out/iot_report.md", "content": report}}


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    telemetry_rel: str = "data/fleet_telemetry.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, telemetry_rel, workdir=workdir) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision["tool"]
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{telemetry_rel}' directly in data/ before checking IRF540N thermal/Vds thresholds."
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Diagnose IoT fleet overvoltage and thermal anomalies.")
    ap.add_argument("--telemetry", default="data/fleet_telemetry.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, telemetry_rel=args.telemetry, mock_llm=args.mock_llm), indent=2))
