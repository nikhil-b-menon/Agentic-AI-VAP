"""Capstone 1 (IoT Fleet): Four sandboxed tools that move corrupt rows to quarantine."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _resolve_safe(workdir: Path, rel_path: str) -> Path:
    """Resolve a relative path inside workdir, blocking path traversal."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty string.")
    root = workdir.resolve()
    target = (workdir / rel_path).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"Path '{rel_path}' escapes workspace.")
    return target


def _missing_file_response(workdir: Path, filepath: str) -> dict:
    """Build a structured FileNotFoundError response with valid data/ hints."""
    data_dir = workdir / "data"
    hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
    if not hints:
        hints = ["data/fleet_telemetry.json"]
    return {
        "ok": False,
        "error": "FileNotFoundError",
        "detail": f"Missing '{filepath}'. Try one of: {', '.join(hints)} (e.g. 'data/fleet_telemetry.json').",
        "hints": hints,
    }


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = _resolve_safe(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_telemetry(workdir: Path, filepath: str) -> dict:
    try:
        target = _resolve_safe(workdir, filepath)
        if not target.is_file():
            return _missing_file_response(workdir, filepath)
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "ValueError", "detail": "Expected JSON list of telemetry records."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not isinstance(row.get("node_id"), str) or not row.get("node_id", "").strip():
                quarantined.append({
                    "index": idx,
                    "node_id": row.get("node_id") if isinstance(row, dict) else None,
                    "reason": "missing_or_invalid_node_id",
                })
                continue
            try:
                _parse_finite_float(row.get("bus_v"), "bus_v")
                _parse_finite_float(row.get("vds_peak_v"), "vds_peak_v")
                _parse_finite_float(row.get("temp_c"), "temp_c")
            except ValueError as exc:
                quarantined.append({"index": idx, "node_id": row.get("node_id"), "reason": str(exc)})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_specs(workdir: Path, query_text: str) -> dict:
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": True, "hits": []}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("iot_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {"ok": True, "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])]}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        if not isinstance(content, str):
            raise ValueError("Report 'content' must be a string.")
        target = _resolve_safe(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _parse_finite_float(value: object, field_name: str) -> float:
    """Validate and convert a telemetry reading to a finite float."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid or missing numeric field '{field_name}': {value!r}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"Empty numeric field '{field_name}'")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric field '{field_name}': {value!r}") from exc
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"Non-finite value for '{field_name}': {value!r}")
    return num


def estimate_maintenance_priority(
    workdir: Path,
    node_id: str,
    vds_peak_v: float,
    temp_c: float,
    bus_v: float,
) -> dict:
    """Compute severity score, priority band, and maintenance actions for an IoT node."""
    try:
        _ = workdir  # Unused; kept for uniform TOOL_REGISTRY(workdir, **args) dispatch.
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError(f"Missing or invalid 'node_id': {node_id!r}")

        vds = _parse_finite_float(vds_peak_v, "vds_peak_v")
        temp = _parse_finite_float(temp_c, "temp_c")
        bus = _parse_finite_float(bus_v, "bus_v")

        rules = [
            (vds > 100.0, 40, "Check TVS clamp diode"),
            (temp > 85.0, 35, "Inspect heatsink/bearings"),
            (bus < 18.0, 25, "Check 24V power rail brownout"),
            (bus > 28.0, 20, "Inspect 24V regulator overvoltage"),
        ]

        score = 0
        recommendations: list[str] = []
        for triggered, weight, action in rules:
            if triggered:
                score += weight
                recommendations.append(action)

        score = min(score, 100)
        if score >= 70:
            priority = "CRITICAL"
        elif score >= 35:
            priority = "HIGH"
        elif score > 0:
            priority = "MEDIUM"
        else:
            priority = "LOW"

        return {
            "ok": True,
            "node_id": node_id,
            "severity_score": score,
            "priority": priority,
            "recommendations": recommendations,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def rank_faults_pareto(workdir: Path, filepath: str = "data/fleet_telemetry.json") -> dict:
    """Read fleet telemetry, score valid nodes, rank faults descending, and quarantine corrupt rows."""
    try:
        target = _resolve_safe(workdir, filepath)
        if not target.is_file():
            return _missing_file_response(workdir, filepath)

        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "ValueError", "detail": "Expected JSON list of telemetry records."}

        ranked_faults: list[dict] = []
        quarantined_rows: list[dict] = []

        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not isinstance(row.get("node_id"), str) or not row.get("node_id", "").strip():
                quarantined_rows.append({
                    "index": idx,
                    "node_id": row.get("node_id") if isinstance(row, dict) else None,
                    "reason": "missing_or_invalid_node_id",
                })
                continue

            res = estimate_maintenance_priority(
                workdir,
                node_id=row["node_id"],
                vds_peak_v=row.get("vds_peak_v"),
                temp_c=row.get("temp_c"),
                bus_v=row.get("bus_v"),
            )
            if not res.get("ok"):
                quarantined_rows.append({
                    "index": idx,
                    "node_id": row.get("node_id"),
                    "reason": res.get("detail", "corrupt_row"),
                })
                continue

            if res["severity_score"] > 0:
                ranked_faults.append({
                    "node_id": res["node_id"],
                    "severity_score": res["severity_score"],
                    "priority": res["priority"],
                    "recommendations": res["recommendations"],
                    "vds_peak_v": float(row["vds_peak_v"]),
                    "temp_c": float(row["temp_c"]),
                    "bus_v": float(row["bus_v"]),
                    "status": row.get("status", "unknown"),
                })

        ranked_faults.sort(key=lambda r: (-r["severity_score"], r["node_id"]))
        quarantine_rel = "out/quarantined_nodes.json"
        quarantine_target = _resolve_safe(workdir, quarantine_rel)
        quarantine_target.parent.mkdir(parents=True, exist_ok=True)
        quarantine_target.write_text(json.dumps(quarantined_rows, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "fault_count": len(ranked_faults),
            "ranked_faults": ranked_faults,
            "quarantined_count": len(quarantined_rows),
            "quarantined_rows": quarantined_rows,
            "quarantine_log": quarantine_rel,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def calculate_thermal_derating(workdir: Path, temp_c: float) -> dict:
    """Compute safe continuous load percentage and thermal status from ambient/node temperature."""
    try:
        _ = workdir  # Unused; kept for uniform TOOL_REGISTRY(workdir, **args) dispatch.
        temp = _parse_finite_float(temp_c, "temp_c")
        if temp <= 70.0:
            safe_load_pct = 100.0
            status = "NOMINAL"
        else:
            safe_load_pct = round(max(0.0, 100.0 - 2.0 * (temp - 70.0)), 2)
            status = "DERATED" if temp <= 85.0 else "SHUTDOWN_REQUIRED"

        return {
            "ok": True,
            "temp_c": temp,
            "safe_load_pct": safe_load_pct,
            "status": status,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_telemetry": read_telemetry,
    "query_specs": query_specs,
    "write_report": write_report,
    "estimate_maintenance_priority": estimate_maintenance_priority,
    "rank_faults_pareto": rank_faults_pareto,
    "calculate_thermal_derating": calculate_thermal_derating,
}
