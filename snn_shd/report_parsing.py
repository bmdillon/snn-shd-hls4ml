from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_csynth_xml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    root = ET.parse(path).getroot()

    def text_at(name):
        node = root.find(f".//{name}")
        return node.text.strip() if node is not None and node.text is not None else None

    def num(v):
        if v is None:
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v

    return {
        "resources": {
            "lut": num(text_at("LUT")),
            "ff": num(text_at("FF")),
            "bram": num(text_at("BRAM_18K")),
            "dsp": num(text_at("DSP")),
        },
        "timing": {
            "target_clock_period_ns": num(text_at("TargetClockPeriod")),
            "estimated_clock_period_ns": num(text_at("EstimatedClockPeriod")),
        },
        "latency": {
            "latency_cycles_min": num(text_at("Best-caseLatency")),
            "latency_cycles_max": num(text_at("Worst-caseLatency")),
            "latency_cycles_avg": num(text_at("Average-caseLatency")),
            "initiation_interval": num(text_at("Interval-min")),
        },
    }


def find_csynth_xml(hls_dir: str | Path) -> Path | None:
    hls_dir = Path(hls_dir)
    preferred = [
        hls_dir / "test_prj" / "solution1" / "syn" / "report" / "test_csynth.xml",
        hls_dir / "test_prj" / "solution1" / "syn" / "report" / "csynth.xml",
    ]
    for path in preferred:
        if path.exists():
            return path
    matches = sorted(hls_dir.glob("**/*_csynth.xml"))
    top_level = [p for p in matches if p.name.startswith("test_csynth")]
    if top_level:
        return top_level[0]
    return matches[0] if matches else None


def find_csynth_rpt(hls_dir: str | Path) -> Path | None:
    hls_dir = Path(hls_dir)
    preferred = [
        hls_dir / "test_prj" / "solution1" / "syn" / "report" / "test_csynth.rpt",
        hls_dir / "test_prj" / "solution1" / "syn" / "report" / "csynth.rpt",
    ]
    for path in preferred:
        if path.exists():
            return path
    matches = sorted(hls_dir.glob("**/*_csynth.rpt"))
    top_level = [p for p in matches if p.name.startswith("test_csynth")]
    if top_level:
        return top_level[0]
    return matches[0] if matches else None


def parse_vivado_synth_rpt(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")

    def row_value(name: str):
        pattern = rf"\|\s*{re.escape(name)}\s*\|\s*([0-9]+)\s*\|\s*[0-9]+\s*\|\s*[0-9]+\s*\|\s*([0-9]+)\s*\|\s*([0-9.]+)\s*\|"
        match = re.search(pattern, text)
        if not match:
            return None
        return {
            "used": int(match.group(1)),
            "available": int(match.group(2)),
            "util_percent": float(match.group(3)),
        }

    lut = row_value("CLB LUTs\\*") or row_value("CLB LUTs*")
    ff = row_value("CLB Registers")
    bram = row_value("Block RAM Tile")
    dsp = row_value("DSPs")
    iob = row_value("Bonded IOB")
    out = {
        "report_path": str(path),
        "lut": lut["used"] if lut else None,
        "ff": ff["used"] if ff else None,
        "bram": bram["used"] if bram else None,
        "dsp": dsp["used"] if dsp else None,
        "lut_percent": lut["util_percent"] if lut else None,
        "ff_percent": ff["util_percent"] if ff else None,
        "bram_percent": bram["util_percent"] if bram else None,
        "dsp_percent": dsp["util_percent"] if dsp else None,
        "iob": iob["used"] if iob else None,
        "iob_percent": iob["util_percent"] if iob else None,
    }
    return out


def add_full_window_latency(parsed: dict, timesteps: int, fallback_clock_period_ns: float | None = None) -> dict:
    latency = parsed.setdefault("latency", {})
    timing = parsed.setdefault("timing", {})
    per_min = latency.get("latency_cycles_min")
    per_max = latency.get("latency_cycles_max")
    clock = timing.get("estimated_clock_period_ns") or fallback_clock_period_ns or timing.get("target_clock_period_ns")
    latency["window_size_timesteps"] = int(timesteps)
    if per_min is not None:
        latency["full_window_latency_cycles_min"] = int(per_min) * int(timesteps)
    if per_max is not None:
        latency["full_window_latency_cycles_max"] = int(per_max) * int(timesteps)
    if clock and per_min is not None:
        latency["full_window_latency_us_min"] = float(per_min) * int(timesteps) * float(clock) / 1000.0
    if clock and per_max is not None:
        latency["full_window_latency_us_max"] = float(per_max) * int(timesteps) * float(clock) / 1000.0
    return parsed


def parse_hls_reports(hls_dir: str | Path, timesteps: int, fallback_clock_period_ns: float | None = None) -> dict:
    hls_dir = Path(hls_dir)
    csynth_xml = find_csynth_xml(hls_dir)
    parsed = parse_csynth_xml(csynth_xml) if csynth_xml else {}
    if parsed:
        parsed = add_full_window_latency(parsed, timesteps, fallback_clock_period_ns)
    vivado = parse_vivado_synth_rpt(hls_dir / "vivado_synth.rpt")
    return {
        "hls_estimate": {
            **parsed,
            "report_path": str(csynth_xml) if csynth_xml else None,
        },
        "vivado_synthesis": vivado,
        "paper_metrics": {
            "resources": vivado or parsed.get("resources", {}),
            "timing": parsed.get("timing", {}),
            "latency": parsed.get("latency", {"window_size_timesteps": int(timesteps)}),
            "resource_source": "vivado_synthesis" if vivado else "hls_estimate",
            "timing_latency_source": "hls_estimate" if parsed else None,
        },
    }
