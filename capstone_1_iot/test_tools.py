"""Capstone 1 (IoT Fleet): Test missing file recovery, quarantine, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock
import requests
from capstone_1_iot.agent import _llm_decide, run_agent
from capstone_1_iot.tools import (
    TOOL_REGISTRY,
    calculate_thermal_derating,
    estimate_maintenance_priority,
    list_dir,
    rank_faults_pareto,
    read_telemetry,
    write_report,
)


def test_iot_tools_handle_missing_and_corrupt(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "bad.json").write_text('[{"node_id": "N1", "bus_v": "NaN", "vds_peak_v": 50, "temp_c": 40}]', encoding="utf-8")
    miss = read_telemetry(tmp_path, "nope.json")
    assert miss["ok"] is False and miss["hints"] == ["data/bad.json"]

    res = read_telemetry(tmp_path, "data/bad.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1 and len(res["records"]) == 0
    assert list_dir(tmp_path, "data")["ok"] is True


def test_iot_agent_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Diagnose IoT fleet overvoltage and thermal anomalies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert any(row["tool"] == "rank_faults_pareto" and row["observation"].get("ok") for row in trace1)
    report_path = tmp_path / "out" / "iot_report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "| Node ID | Severity Score | Priority | Safe Load % | Recommendations |" in report_text
    assert "| NODE-02 | 75 | CRITICAL |" in report_text
    assert "| NODE-12 | 75 | CRITICAL |" in report_text
    assert "█" in report_text
    assert "out/quarantined_nodes.json" in report_text
    assert (tmp_path / "out" / "quarantined_nodes.json").is_file()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]


def test_tool_registry_contains_six_tools():
    assert len(TOOL_REGISTRY) >= 6
    assert "estimate_maintenance_priority" in TOOL_REGISTRY
    assert "rank_faults_pareto" in TOOL_REGISTRY


def test_estimate_maintenance_priority_scoring_and_validation(tmp_path: Path):
    crit = estimate_maintenance_priority(tmp_path, "NODE-02", vds_peak_v=108.5, temp_c=94.8, bus_v=24.4)
    assert crit["ok"] is True
    assert crit["severity_score"] == 75
    assert crit["priority"] == "CRITICAL"
    assert "Check TVS clamp diode" in crit["recommendations"]
    assert "Inspect heatsink/bearings" in crit["recommendations"]

    capped = estimate_maintenance_priority(tmp_path, "NODE-MAX", vds_peak_v=120.0, temp_c=99.0, bus_v=12.0)
    assert capped["ok"] is True
    assert capped["severity_score"] == 100
    assert capped["priority"] == "CRITICAL"

    low = estimate_maintenance_priority(tmp_path, "NODE-OK", vds_peak_v=48.0, temp_c=46.2, bus_v=24.1)
    assert low["ok"] is True and low["severity_score"] == 0 and low["priority"] == "LOW"

    nan_res = estimate_maintenance_priority(tmp_path, "NODE-BAD", vds_peak_v="NaN", temp_c=50.0, bus_v=24.0)
    assert nan_res["ok"] is False and nan_res["error"] == "ValueError"

    none_res = estimate_maintenance_priority(tmp_path, "NODE-NONE", vds_peak_v=50.0, temp_c=None, bus_v=24.0)
    assert none_res["ok"] is False and none_res["error"] == "ValueError"

    bad_id = estimate_maintenance_priority(tmp_path, "", vds_peak_v=50.0, temp_c=50.0, bus_v=24.0)
    assert bad_id["ok"] is False and bad_id["error"] == "ValueError"


def test_rank_faults_pareto_ranking_quarantine_and_failures(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")

    res = rank_faults_pareto(tmp_path)
    assert res["ok"] is True
    assert res["fault_count"] == 7
    assert res["quarantined_count"] == 2
    top_two = {r["node_id"] for r in res["ranked_faults"][:2]}
    assert top_two == {"NODE-02", "NODE-12"}
    scores = [r["severity_score"] for r in res["ranked_faults"]]
    assert scores == sorted(scores, reverse=True)
    assert any(q.get("node_id") == "NODE-10" for q in res["quarantined_rows"])
    assert any(q.get("node_id") is None for q in res["quarantined_rows"])

    trav = rank_faults_pareto(tmp_path, "../../.env")
    assert trav["ok"] is False and trav["error"] == "PermissionError"

    missing = rank_faults_pareto(tmp_path, "data/missing.json")
    assert missing["ok"] is False and missing["error"] == "FileNotFoundError"
    assert "data/fleet_telemetry.json" in missing["detail"]

    (tmp_path / "data" / "malformed.json").write_text("{bad json", encoding="utf-8")
    bad_json = rank_faults_pareto(tmp_path, "data/malformed.json")
    assert bad_json["ok"] is False and bad_json["error"] == "JSONDecodeError"

    (tmp_path / "data" / "obj.json").write_text('{"node_id": "N1"}', encoding="utf-8")
    non_list = rank_faults_pareto(tmp_path, "data/obj.json")
    assert non_list["ok"] is False and non_list["error"] == "ValueError"


def test_all_file_tools_hardened_against_traversal_and_corrupt_inputs(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    for tool_res in (
        list_dir(tmp_path, "../../.env"),
        read_telemetry(tmp_path, "../../.env"),
        write_report(tmp_path, "../../.env", "leak"),
        rank_faults_pareto(tmp_path, "../../.env"),
    ):
        assert tool_res["ok"] is False and tool_res["error"] == "PermissionError"

    missing = read_telemetry(tmp_path, "data/missing.json")
    assert missing["ok"] is False and missing["error"] == "FileNotFoundError"
    assert "data/fleet_telemetry.json" in missing["detail"]

    (data_dir / "bad_json.json").write_text("{not: valid", encoding="utf-8")
    malformed = read_telemetry(tmp_path, "data/bad_json.json")
    assert malformed["ok"] is False and malformed["error"] == "JSONDecodeError"

    (data_dir / "mixed.json").write_text(
        json.dumps([
            {"node_id": "N-NAN", "bus_v": "NaN", "vds_peak_v": 50, "temp_c": 40},
            {"node_id": "N-NONE", "bus_v": None, "vds_peak_v": 50, "temp_c": 40},
            {"node_id": "N-STR", "bus_v": "bad", "vds_peak_v": 50, "temp_c": 40},
            {"bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 40.0},
            {"node_id": "N-OK", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 40.0},
        ]),
        encoding="utf-8",
    )
    tel = read_telemetry(tmp_path, "data/mixed.json")
    assert tel["ok"] is True
    assert len(tel["records"]) == 1 and tel["records"][0]["node_id"] == "N-OK"
    assert len(tel["quarantined"]) == 4


def test_groq_api_400_and_429_retry_with_exponential_backoff(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    sleep_calls: list[float] = []
    monkeypatch.setattr("capstone_1_iot.agent.time.sleep", lambda s: sleep_calls.append(s))

    r429 = MagicMock(status_code=429, headers={})
    r400 = MagicMock(status_code=400, headers={})
    r200 = MagicMock(status_code=200, headers={})
    r200.json.return_value = {"choices": [{"message": {"content": '{"thought": "ok", "tool": "FINAL_ANSWER", "args": {}}'}}]}

    post_mock = MagicMock(side_effect=[r429, r400, r200])
    monkeypatch.setattr("capstone_1_iot.agent.requests.post", post_mock)

    action = _llm_decide("Audit fleet", [], [])
    assert action["tool"] == "FINAL_ANSWER"
    assert post_mock.call_count == 3
    assert sleep_calls == [0.5, 1.0]

    # Verify exhausted retries on persistent 429 raise HTTPError after 3 attempts
    sleep_calls.clear()
    fail_post = MagicMock(side_effect=[r429, r429, r429])
    monkeypatch.setattr("capstone_1_iot.agent.requests.post", fail_post)
    try:
        _llm_decide("Audit fleet", [], [])
        assert False, "Expected HTTPError after 3 failed attempts"
    except requests.HTTPError:
        pass
    assert fail_post.call_count == 3
    assert sleep_calls == [0.5, 1.0]


def test_calculate_thermal_derating_and_quarantine_audit_log(tmp_path: Path):
    assert len(TOOL_REGISTRY) >= 7
    assert "calculate_thermal_derating" in TOOL_REGISTRY

    nom = calculate_thermal_derating(tmp_path, 70.0)
    assert nom["ok"] is True and nom["safe_load_pct"] == 100.0 and nom["status"] == "NOMINAL"

    der = calculate_thermal_derating(tmp_path, 80.0)
    assert der["ok"] is True and der["safe_load_pct"] == 80.0 and der["status"] == "DERATED"

    shut = calculate_thermal_derating(tmp_path, 90.0)
    assert shut["ok"] is True and shut["safe_load_pct"] == 60.0 and shut["status"] == "SHUTDOWN_REQUIRED"

    for bad_temp in ("NaN", None, float("inf"), "hot"):
        err = calculate_thermal_derating(tmp_path, bad_temp)
        assert err["ok"] is False and err["error"] == "ValueError"

    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    pareto = rank_faults_pareto(tmp_path)
    assert pareto["ok"] is True
    assert pareto["quarantine_log"] == "out/quarantined_nodes.json"
    q_file = tmp_path / "out" / "quarantined_nodes.json"
    assert q_file.is_file()
    q_data = json.loads(q_file.read_text(encoding="utf-8"))
    assert len(q_data) == 2
