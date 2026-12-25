#!/usr/bin/env python3
"""Two-stage publisher and offline verifier for fgf 4.5.1 benchmarks.

    # Stage 1 (ingest raw fgf-direct/1 logs -> sanitized committed audit JSON + docs + SVGs):
    python3 benches/publish.py --ingest --records PATH [--output ROOT]

    # Stage 2 (offline render or byte-for-byte verification from committed audit JSON alone):
    python3 benches/publish.py [--verify] [--output ROOT]

No private `bench-records/`, network, Git history, or Cargo toolchain is needed
for rendering or ``--verify``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import html
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
GIB = 1024 * 1024 * 1024
CAMPAIGN_VERSION = "4.5.1"
LIBRARY_SHA = "a95f10fe089d2ed89e4009f4fb481372b3a82d64"

MANAGED_PAGES = (
    "BENCHMARKS.md",
    "benchmarks/binary.md",
    "benchmarks/prime.md",
    "benchmarks/multi-row.md",
    "benchmarks/transforms.md",
    "benchmarks/bits.md",
    "benchmarks/scalar-and-setup.md",
    "benchmarks/tiers.md",
    "benchmarks/competitors.md",
)

MANAGED_CHARTS = (
    "benchmarks/charts/binary-mul-add.svg",
    "benchmarks/charts/gf8-short-rows.svg",
    "benchmarks/charts/prime-mul-add.svg",
    "benchmarks/charts/matrix-8x8.svg",
    "benchmarks/charts/dot-product.svg",
    "benchmarks/charts/bits-xor.svg",
    "benchmarks/charts/tiers.svg",
    "benchmarks/charts/competitors-gf8.svg",
    "benchmarks/charts/competitors-gf16.svg",
    "benchmarks/charts/competitors-prime.svg",
)

AUDIT_FILES = (
    "benchmarks/audit/fields.json",
    "benchmarks/audit/hosts.json",
    "benchmarks/audit/campaign-4.5.1.json",
    "benchmarks/audit/inventories-4.5.1.json",
    "benchmarks/audit/operations-4.5.1.json",
    "benchmarks/audit/surfaces-4.5.1.json",
    "benchmarks/audit/tiers-4.5.1.json",
    "benchmarks/audit/competitors-4.5.1.json",
)

ALLOWED_BENCHMARK_TOP = {
    "binary.md",
    "prime.md",
    "multi-row.md",
    "transforms.md",
    "bits.md",
    "scalar-and-setup.md",
    "tiers.md",
    "competitors.md",
    "audit",
    "charts",
}

PRIVACY_PATTERNS = (
    re.compile(r"\bmsi-agent\b", re.IGNORECASE),
    re.compile(r"\bzbox-agent\b", re.IGNORECASE),
    re.compile(r"\bop6-agent\b", re.IGNORECASE),
    re.compile(r"\bComet\b"),
    re.compile(r"@\s*\d+\.\d+\s*GHz", re.IGNORECASE),
    re.compile(r"\(R\)"),
    re.compile(r"\(TM\)"),
    re.compile(r"\b\d+(?:th|st|nd|rd)\s+Gen\b"),
    re.compile(r"/home/[A-Za-z0-9_.-]+"),
    re.compile(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+-agent"),
)

HOST_COLORS = {
    "willow-cove": "#2563eb",
    "golden-cove": "#d97706",
}

ARM_COLORS = {
    "fgf": "#2563eb",
    "ISA-L": "#059669",
    "klauspost": "#d97706",
    "GF-Complete": "#7c3aed",
    "reed-solomon-erasure": "#dc2626",
    "reed-solomon-simd": "#0891b2",
    "Leopard-RS 1.x": "#059669",
    "Plonky3": "#d97706",
}

COMP_ARM_ALIASES = {
    "gf-complete": "GF-Complete",
    "leopard": "Leopard-RS 1.x",
}

EXCLUDED_COMP_ARMS = {"fgf-control"}

SPREAD_THRESHOLD = 0.05
MIN_JITTER_NS = 0.25
WIN_RATIO = 1.05
CONTROL_LO = 0.97
CONTROL_HI = 1.03

# Exact selector popcounts used by the v4.5.1 bits::xor_gather harnesses.
OPS_BITS_GATHER_ACTIVE = 3  # selector 0x15 in operations/cells.rs
SURFACES_BITS_GATHER_ACTIVE = 3  # selector 0b1011 in surfaces/bits_cases.rs


try:
    from pair_session import PublishError, fail, validate_session
except ImportError:
    from benches.pair_session import PublishError, fail, validate_session


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"


def pretty_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def load_json_strict(path: Path) -> Any:
    def reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                fail(f"duplicate JSON key {k!r} in {path}")
            out[k] = v
        return out

    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_dups)
    except Exception as exc:
        fail(f"invalid JSON in {path}: {exc}")


# ---------------------------------------------------------------------------
# Number formatting (B6: 3 sig figs on smallest value, never round integer part)
# ---------------------------------------------------------------------------

def _round_half_up(value: float, decimals: int) -> Decimal:
    return Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def _int_digits(value: float) -> int:
    return len(str(int(value))) if value >= 1.0 else 1


def table_digits(values: list[float | None]) -> int:
    pos = [v for v in values if v is not None and math.isfinite(v) and v > 0.0]
    if not pos:
        return 3
    smallest = min(pos)
    exp = math.floor(math.log10(smallest))
    rounded = float(_round_half_up(smallest, max(0, 2 - exp)))
    digits = _int_digits(rounded) + max(0, 2 - math.floor(math.log10(rounded)))
    return max(
        digits,
        max(_int_digits(float(_round_half_up(v, max(0, digits - _int_digits(v))))) for v in pos),
    )


def fmt_sig(value: float | None, digits: int, cap: int = 3) -> str:
    if value is None:
        return "-"
    if not math.isfinite(value) or value <= 0.0:
        fail(f"non-positive/non-finite metric: {value!r}")
    int_d = _int_digits(value)
    dec = max(0, min(cap, digits - int_d))
    rounded = _round_half_up(value, dec)
    if rounded == 0:
        return f"<{Decimal(1).scaleb(-dec):.{dec}f}"
    return f"{rounded:.{dec}f}"


def fmt_rate_floor(value: float | None, digits: int | None = None, floor: float = 0.01) -> str:
    if value is None:
        return "-"
    if not math.isfinite(value) or value <= 0.0:
        fail(f"non-positive/non-finite metric: {value!r}")
    if value < floor:
        return f"<{floor:g}"
    if digits is None:
        return fmt_3sf(value)
    return fmt_sig(value, digits)


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024 and n % (1024 * 1024) == 0:
        return f"{n // (1024 * 1024)} MiB"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024} KiB"
    return f"{n} B"


def normalize_comp_arms(raw_arms: dict[str, list[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for key, vals in raw_arms.items():
        if key in EXCLUDED_COMP_ARMS:
            continue
        out[COMP_ARM_ALIASES.get(key, key)] = vals
    return out


def fmt_3sf(value: float) -> str:
    return fmt_sig(value, table_digits([value]))


def gib_per_sec(work_bytes: int, ns: float) -> float:
    if work_bytes <= 0 or not math.isfinite(ns) or ns <= 0.0:
        fail(f"invalid throughput args: bytes={work_bytes}, ns={ns}")
    return (work_bytes / (ns / 1e9)) / GIB


# ---------------------------------------------------------------------------
# Fail-closed semantic byte-accounting registry (Council A D2)
# ---------------------------------------------------------------------------

def _bits_bytes(bits: int) -> int:
    return (bits + 7) // 8


def ops_work_bytes(entry: dict[str, Any]) -> tuple[int | None, str]:
    """Return `(logical_work_bytes, unit)` for an operations cell, failing closed."""
    op = entry["operation"]
    row_len = int(entry["row_len"])
    rows = int(entry["rows"])
    sources = int(entry["sources"])
    field = entry["field"]
    if row_len <= 0:
        return None, "ns/op"

    # Single-row / elementwise / inverse / division / dot / validation.
    single_row = {
        "add_assign",
        "sub_assign",
        "sub_into",
        "add_assign_scalar",
        "sub_assign_scalar",
        "mul_add",
        "mul_sub",
        "mul_into",
        "mul_assign",
        "mul_elementwise_into",
        "mul_elementwise_assign",
        "div_elementwise_into",
        "div_elementwise_assign",
        "inv_into",
        "inv_assign",
        "dot_product",
        "canonicalize_assign",
        "canonicalize_into",
        "is_zero",
        "is_equal",
        "xor_assign",
        "and_assign",
        "andnot_assign",
        "and_into",
        "weight",
    }
    if op in single_row:
        return row_len, "GiB/s"
    if op in {"add_assign_rows", "sub_assign_rows", "mul_add_scatter", "mul_into_scatter", "mul_add_scatter_rows"}:
        return row_len * rows, "GiB/s"
    if op in {
        "mul_add_gather",
        "mul_into_gather",
        "mul_sub_gather",
        "add_gather_offsets",
        "sub_gather_offsets",
        "mul_add_gather_offsets",
        "mul_into_gather_offsets",
        "mul_sub_gather_offsets",
    }:
        return row_len * sources, "GiB/s"
    if op in {"mul_add_matrix", "mul_into_matrix", "mul_add_matrix_at", "mul_into_matrix_at", "mul_add_matrix_rows_with", "mul_into_matrix_rows_with"}:
        return row_len * rows * sources, "MAC GiB/s"
    if op in {"butterfly_dit_stage", "butterfly_dit_stage_with"}:
        # In operations, rows = 2 * twiddles and sources = blocks.
        return row_len * rows * sources, "GiB/s"
    if op == "xor_gather" and field == "gf2-bits":
        # operations selector 0x15 enables exactly 3 of 8 sources.
        return row_len * OPS_BITS_GATHER_ACTIVE, "GiB/s"
    if op in {"xor_range", "clear_range", "set_range", "copy_range_into"} and field == "gf2-bits":
        bits = row_len * 8
        lo = bits // 4
        hi = bits - bits // 8
        return _bits_bytes(max(0, hi - lo)), "GiB/s"
    if op in {"pack", "unpack", "pack_bytes_into", "unpack_bytes_into"}:
        return row_len, "GiB/s"
    fail(f"unclassified operations op={op!r} field={field!r} id={entry.get('id')!r}")


def _surf_op(entry: dict[str, Any]) -> str:
    return entry.get("operation") or entry.get("op") or ""


def surface_work_bytes(entry: dict[str, Any]) -> tuple[int | None, str]:
    """Return `(logical_work_bytes, unit)` for a surfaces case (None => ns/op)."""
    scope = entry.get("scope", "")
    case = entry.get("case", "")
    op = _surf_op(entry)
    raw_bytes = int(entry.get("bytes", 0) or 0)
    sources = int(entry.get("sources", 1) or 1)
    if scope in ("scalar", "setup", "query") or case.startswith("scalar/") or raw_bytes <= 0:
        return None, "ns/op"
    scalar_or_noop = {
        "decode",
        "empty-buffers",
        "empty-range",
        "encode",
        "even-composite",
        "from-index",
        "from-residue",
        "gather-empty-sources",
        "index round trip",
        "is-prime",
        "large-prime",
        "matrix-empty-terms",
        "mul-add (zero no-op)",
        "mul-assign (unit no-op)",
        "mul-assign-prepared (unit no-op)",
        "residue conversion",
        "component conversion",
        "scatter-zero-coeffs",
        "semiprime",
        "sqrt",
        "to-index",
        "to-residue",
    }
    if op in scalar_or_noop:
        return None, "ns/op"
    if op in {
        "butterfly-forward",
        "butterfly-forward-prepared",
        "butterfly-inverse",
        "butterfly-inverse-prepared",
    }:
        # bulk.rs registers one half; both halves are updated in place.
        return 2 * raw_bytes, "GiB/s"
    if op in {"butterfly-dit-stage", "butterfly-dit-stage-prepared"}:
        # butterfly.rs already registers 2 * HALF * row_bytes.
        return raw_bytes, "GiB/s"
    if op in {"matrix-add-rows-prepared", "matrix-into-rows-prepared"}:
        # details_maps.rs registers row * OUTPUTS; multiply by SOURCES for R*K*L.
        return raw_bytes * sources, "MAC GiB/s"
    if op in {
        "matrix",
        "matrix-prepared",
        "matrix-at",
        "matrix-at-prepared",
        "matrix-at-into",
        "matrix-at-into-prepared",
        "matrix-into-one-shot",
        "matrix-into-prepared",
    }:
        # spread.rs / bulk.rs / details_maps.rs already register row * SOURCES * OUTPUTS.
        return raw_bytes, "MAC GiB/s"
    if op == "xor-gather":
        # bits_cases.rs uses selector 0b1011 (3 active of 4 sources).
        return raw_bytes * SURFACES_BITS_GATHER_ACTIVE, "GiB/s"
    if op in {"xor-gather-offsets", "xor-gather-slices"}:
        # bits_cases.rs folds all 8 sources into dst.
        return raw_bytes * sources, "GiB/s"
    if op in {
        "xor-range",
        "xor-range-prepared",
        "clear-range",
        "set-range",
        "copy-range-equal",
        "copy-range-shifted",
    }:
        # bits_cases.rs window(bits) = (11, bits - 17) => bits - 28 live bits.
        bits = raw_bytes * 8
        if bits <= 28:
            fail(f"invalid bit range window for case={case!r} bits={bits}")
        return _bits_bytes(bits - 28), "GiB/s"
    bulk_prescaled = {
        "add-assign",
        "add-gather",
        "add-rows",
        "add-scalar",
        "and-assign",
        "and-into",
        "andnot-assign",
        "canonicalize-assign",
        "canonicalize-into",
        "control byte xor",
        "div-elementwise",
        "div-elementwise-assign",
        "dot-product",
        "elementwise",
        "elementwise-assign",
        "gather",
        "gather-into-prepared",
        "gather-offsets",
        "gather-offsets-into",
        "gather-offsets-prepared",
        "gather-offsets-weighted",
        "gather-prepared",
        "gather-single-source",
        "horner-lanes",
        "inv-assign",
        "inv-into",
        "is-equal",
        "is-zero",
        "mul-add",
        "mul-add (unit add)",
        "mul-add-prepared",
        "mul-add-prepared (unit add)",
        "mul-assign",
        "mul-assign-prepared",
        "mul-into",
        "mul-into (unit copy)",
        "mul-into-prepared",
        "mul-into-prepared (unit copy)",
        "pack",
        "pack-bytes-into",
        "pack_to_vec",
        "scatter",
        "scatter-into",
        "scatter-prepared",
        "scatter-rows",
        "scatter-rows-prepared",
        "sub",
        "sub-assign",
        "sub-gather",
        "sub-gather-offsets",
        "sub-gather-offsets-prepared",
        "sub-gather-prepared",
        "sub-into",
        "sub-prepared",
        "sub-rows",
        "sub-scalar",
        "unit-coeff",
        "unpack",
        "unpack-bytes-into",
        "unpack_to_vec",
        "weight",
        "xor-assign",
        "xor-scatter-at",
        "xor-scatter-rows",
    }
    if op in bulk_prescaled:
        return raw_bytes, "GiB/s"
    fail(f"unclassified surfaces op={op!r} case={case!r}")


# ---------------------------------------------------------------------------
# Stats & instability (Council A D5)
# ---------------------------------------------------------------------------

def run_stats(ns_vals: list[float]) -> tuple[float, float, float, float, bool]:
    if not ns_vals or any(not math.isfinite(v) or v <= 0.0 for v in ns_vals):
        fail(f"invalid timing vector: {ns_vals!r}")
    med = float(statistics.median(ns_vals))
    lo = min(ns_vals)
    hi = max(ns_vals)
    spread = (hi - lo) / med if med > 0 else 0.0
    unstable = spread > SPREAD_THRESHOLD and (hi - lo) > MIN_JITTER_NS
    return med, lo, hi, spread, unstable


def parse_dec_vec(vals: list[str]) -> list[float]:
    return [float(Decimal(v)) for v in vals]


# ---------------------------------------------------------------------------
# Privacy check (U2)
# ---------------------------------------------------------------------------

def check_privacy(content: str, where: str) -> None:
    for pat in PRIVACY_PATTERNS:
        m = pat.search(content)
        if m:
            fail(f"privacy leak ({m.group(0)!r}) in {where}")


# ---------------------------------------------------------------------------
# Stage 1: Raw fgf-direct/1 parsers & ingest
# ---------------------------------------------------------------------------

def parse_ops_log(text: str, where: str) -> dict[str, Any]:
    backend = None
    field_backends: dict[str, str] = {}
    inventory: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    controls: dict[str, str] = {}
    timings: dict[str, str] = {}
    outputs: dict[str, str] = {}
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("BACKEND\t"):
            backend = line.split("\t", 1)[1].strip()
        elif line.startswith("FIELD_BACKEND\t"):
            _, f, b = line.split("\t")
            field_backends[f] = b
        elif line.startswith("CELL\t"):
            rec = json.loads(line.split("\t", 1)[1])
            cid = rec["id"]
            if cid in inventory:
                fail(f"{where}: duplicate CELL {cid}")
            inventory[cid] = rec
            order.append(cid)
        elif line.startswith("OUTPUT\t"):
            parts = line.split("\t")
            if len(parts) < 3:
                fail(f"{where}: malformed OUTPUT line")
            outputs[parts[1]] = parts[2]
        elif line.startswith("CONTROL\t"):
            _, phase, ns_str = line.split("\t")
            controls[phase] = ns_str
        elif line.startswith("ROUND\t"):
            _, cid, r_idx, ns_str = line.split("\t")
            if r_idx != "0":
                fail(f"{where}: expected round 0, got {r_idx}")
            if cid in timings:
                fail(f"{where}: duplicate ROUND for {cid}")
            timings[cid] = ns_str
    if backend is None:
        fail(f"{where}: missing BACKEND line")
    return {
        "backend": backend,
        "field_backends": field_backends,
        "inventory": inventory,
        "order": order,
        "outputs": outputs,
        "controls": controls,
        "timings": timings,
    }


def parse_surfaces_log(text: str, where: str) -> dict[str, Any]:
    backend = None
    field_backends: dict[str, str] = {}
    inventory: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    checked: list[str] = []
    timings: dict[str, dict[str, Any]] = {}
    complete = None
    for line in text.splitlines():
        if line.startswith("fgf surfaces benchmark — backend: "):
            backend = line.rsplit(" ", 1)[-1].strip()
        elif line.startswith("FIELD_BACKEND\t"):
            _, f, b = line.split("\t")
            field_backends[f] = b
        elif line.startswith("SURFACE_INVENTORY\t"):
            rec = json.loads(line.split("\t", 1)[1])
            case = rec["case"]
            if case in inventory:
                fail(f"{where}: duplicate SURFACE_INVENTORY {case}")
            inventory[case] = rec
            order.append(case)
        elif line.startswith("SURFACE_CHECKED\t"):
            checked.append(line.split("\t", 1)[1])
        elif line.startswith("SURFACES_CHECK_COMPLETE\tcases="):
            complete = int(line.rsplit("=", 1)[1])
        elif line.startswith("SURFACE\t"):
            rec = json.loads(line.split("\t", 1)[1])
            case = rec["case"]
            if case in timings:
                fail(f"{where}: duplicate SURFACE timing {case}")
            timings[case] = rec
    if backend is None:
        fail(f"{where}: missing surfaces backend banner")
    return {
        "backend": backend,
        "field_backends": field_backends,
        "inventory": inventory,
        "order": order,
        "checked": checked,
        "complete": complete,
        "timings": timings,
    }


GF8_SINGLE_RE = re.compile(r"^(\d+) B single source$")
GF8_GATHER_RE = re.compile(r"^(\d+) B x (\d+) sources -> 1 row$")
GF8_ENCODE_RE = re.compile(r"^(\d+) B x (\d+) sources -> (\d+) rows$")


def parse_gf8_log(text: str, where: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    cur_geom: tuple[int, int, int] | None = None  # (row_len, sources, rows)
    controls: list[dict[str, str]] = []
    rows: dict[str, dict[str, str]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("fgf — process backend "):
            meta["banner"] = line
        elif line.startswith("ISA-L "):
            meta["isal"] = line
        elif line.startswith("klauspost/reedsolomon "):
            meta["klauspost"] = line
            m = re.search(r"GOMAXPROCS (\d+)", line)
            if not m or int(m.group(1)) != 1:
                fail(f"{where}: klauspost GOMAXPROCS must be 1, got {line!r}")
            meta["gomaxprocs"] = 1
        elif (m := GF8_SINGLE_RE.match(line)):
            cur_geom = (int(m.group(1)), 1, 1)
        elif (m := GF8_GATHER_RE.match(line)):
            cur_geom = (int(m.group(1)), int(m.group(2)), 1)
        elif (m := GF8_ENCODE_RE.match(line)):
            cur_geom = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        elif raw.startswith("TRIO\t"):
            parts = raw.split("\t")
            if len(parts) != 10:
                fail(f"{where}: malformed TRIO row: {raw!r}")
            label = parts[1]
            src_bytes = int(parts[2])
            if label.startswith("control:"):
                controls.append({"fgf": parts[3], "isal_slot": parts[4], "kp_slot": parts[5]})
                continue
            if cur_geom is None:
                fail(f"{where}: TRIO record without geometry banner: {raw!r}")
            row_len, sources, dests = cur_geom
            if row_len * sources != src_bytes:
                fail(f"{where}: TRIO byte count {src_bytes} != {row_len}*{sources} for {label}")
            key = f"{label}|{row_len}|{sources}|{dests}"
            if key in rows:
                fail(f"{where}: duplicate GF8 workload key {key}")
            rows[key] = {
                "op": label,
                "row_len": row_len,
                "sources": sources,
                "rows": dests,
                "fgf": parts[3],
                "ISA-L": parts[4],
                "klauspost": parts[5],
            }
    if len(controls) != 1:
        fail(f"{where}: expected 1 GF8 control, got {len(controls)}")
    if len(rows) != 13:
        fail(f"{where}: expected 13 distinct GF8 workloads, got {len(rows)}")
    return {"meta": meta, "control": controls[0], "rows": rows}


def parse_gf16_log(text: str, where: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    controls: dict[str, str] = {}
    rows: dict[str, dict[str, Any]] = {}
    for raw in text.splitlines():
        if raw.startswith("fgf") and "backend" in raw:
            meta["banner"] = raw.strip()
        elif raw.startswith("CONTROL\t"):
            parts = raw.split("\t")
            if len(parts) != 7:
                fail(f"{where}: malformed GF16 CONTROL: {raw!r}")
            key = f"{parts[1]}|{parts[2]}|{parts[3]}|{parts[4]}|{parts[5]}"
            controls[key] = parts[6]
        elif raw.startswith("RESULT\t"):
            parts = raw.split("\t")
            if len(parts) != 12:
                fail(f"{where}: malformed GF16 RESULT: {raw!r}")
            op, src, dst, rbytes, sched, arm, ns_str = parts[1], int(parts[2]), int(parts[3]), int(parts[4]), parts[5], parts[6], parts[7]
            key = f"{op}|{src}|{dst}|{rbytes}|{sched}"
            entry = rows.setdefault(
                key,
                {"op": op, "sources": src, "rows": dst, "row_len": rbytes, "schedule": sched, "arms": {}},
            )
            if arm in entry["arms"]:
                fail(f"{where}: duplicate GF16 arm {arm} for {key}")
            entry["arms"][arm] = ns_str
    total_results = sum(len(v["arms"]) for v in rows.values())
    if len(rows) != 58 or total_results != 276:
        fail(f"{where}: expected 58 geometries / 276 RESULT rows, got {len(rows)} / {total_results}")
    return {"meta": meta, "controls": controls, "rows": rows}


def parse_gf16_pres_log(text: str, where: str) -> dict[str, Any]:
    records: dict[str, dict[str, Any]] = {}
    for raw in text.splitlines():
        if raw.startswith("GF16_SURFACE\t"):
            rec = json.loads(raw.split("\t", 1)[1])
            case = rec["case"]
            if case in records:
                fail(f"{where}: duplicate GF16_SURFACE {case}")
            records[case] = rec
    if len(records) != 376:
        fail(f"{where}: expected 376 GF16_SURFACE records, got {len(records)}")
    return {"records": records}


PRIME_SECTION_RE = re.compile(r"^([A-Za-z0-9]+)\s+[—-]\s+(\d+)\s+B regions,\s+(\d+)\s+B lanes$")


def parse_prime_log(text: str, where: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    cur_field: str | None = None
    cur_region = 0
    controls: list[dict[str, str]] = []
    rows: dict[str, dict[str, Any]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("fgf — process backend "):
            meta["banner"] = line
        elif line.startswith("Plonky3 "):
            meta["plonky3"] = line
        elif (m := PRIME_SECTION_RE.match(line)):
            cur_field = m.group(1)
            cur_region = int(m.group(2))
        elif raw.startswith("PRIME\t"):
            parts = raw.split("\t")
            if len(parts) != 8:
                fail(f"{where}: malformed PRIME row: {raw!r}")
            label, kind, _b, ours, theirs = parts[1], parts[2], int(parts[3]), parts[4], parts[5]
            if label.startswith("control:"):
                controls.append({"fgf": ours, "other": theirs})
                continue
            if cur_field is None:
                fail(f"{where}: PRIME record without field banner: {raw!r}")
            key = f"{cur_field}|{kind}|{label}"
            if key in rows:
                fail(f"{where}: duplicate PRIME workload key {key}")
            rows[key] = {
                "field": cur_field,
                "kind": kind,
                "op": label,
                "row_len": cur_region if kind == "rate" else 0,
                "fgf": ours,
                "Plonky3": theirs,
            }
    if len(controls) != 1:
        fail(f"{where}: expected 1 Prime control, got {len(controls)}")
    if len(rows) != 18:
        fail(f"{where}: expected 18 distinct Prime workloads, got {len(rows)}")
    return {"meta": meta, "control": controls[0], "rows": rows}


def ingest_records(records_root: Path, output_root: Path) -> None:
    audit_dir = output_root / "benchmarks/audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    hosts_meta = load_json_strict(audit_dir / "hosts.json")
    host_order = hosts_meta["order"]

    campaign: dict[str, Any] = {
        "schema": "fgf-campaign/1",
        "release": CAMPAIGN_VERSION,
        "library_sha": LIBRARY_SHA,
        "instability_rule": {
            "spread_threshold": SPREAD_THRESHOLD,
            "min_jitter_ns": MIN_JITTER_NS,
            "note": "descriptive (max - min) / median across 5 processes; not a confidence interval",
        },
        "win_rule": {
            "ratio_threshold": WIN_RATIO,
            "control_band": [CONTROL_LO, CONTROL_HI],
        },
        "hosts": {},
    }
    inventories: dict[str, Any] = {"schema": "fgf-inventories/1", "operations": [], "surfaces": []}
    ops_audit: dict[str, Any] = {"schema": "fgf-operations/1", "hosts": {}}
    surf_audit: dict[str, Any] = {"schema": "fgf-surfaces/1", "hosts": {}}
    tiers_audit: dict[str, Any] = {"schema": "fgf-tiers/1", "cells": [], "hosts": {}}
    comp_audit: dict[str, Any] = {"schema": "fgf-competitors/1", "hosts": {}}

    ops_inv_ref: dict[str, dict[str, Any]] | None = None
    surf_inv_ref: dict[str, dict[str, Any]] | None = None

    for host in host_order:
        hdir = records_root / host
        mpath = hdir / "manifest.json"
        if not mpath.exists():
            continue
        manifest = load_json_strict(mpath)
        if manifest.get("schema") != "fgf-direct/1":
            fail(f"{mpath}: unexpected schema {manifest.get('schema')!r}")
        if manifest.get("library_sha") != LIBRARY_SHA:
            fail(f"{mpath}: library_sha mismatch {manifest.get('library_sha')!r} != {LIBRARY_SHA!r}")

        steps_by_kind: dict[str, list[dict[str, Any]]] = {}
        for st in manifest["steps"]:
            log_path = hdir / st["log"]
            raw = log_path.read_bytes()
            if sha256_bytes(raw) != st["log_sha256"]:
                fail(f"{log_path}: SHA-256 mismatch against manifest")
            if st["returncode"] != 0:
                fail(f"{log_path}: non-zero exit {st['returncode']}")
            steps_by_kind.setdefault(st["kind"], []).append({**st, "_text": raw.decode("utf-8", errors="replace")})

        native = manifest["native_tier"]
        tiers = manifest["tiers"]
        runs = int(manifest["runs"])

        # Validate preflight inventories & checks.
        check_digests: dict[str, str] = {}
        ops_field_backends: dict[str, dict[str, str]] = {}
        for st in steps_by_kind.get("preflight", []):
            if st["name"] == f"ops-inventory-{native}":
                parsed = parse_ops_log(st["_text"], st["log"])
                if parsed["backend"] != native:
                    fail(f"{host}: ops native backend {parsed['backend']} != {native}")
                ops_field_backends[native] = parsed["field_backends"]
                if ops_inv_ref is None:
                    ops_inv_ref = parsed["inventory"]
                    inventories["operations"] = [parsed["inventory"][cid] for cid in parsed["order"]]
                elif parsed["inventory"] != ops_inv_ref:
                    fail(f"{host}: operations inventory differs across hosts")
            elif st["name"] == "surfaces-inventory":
                parsed = parse_surfaces_log(st["_text"], st["log"])
                if surf_inv_ref is None:
                    surf_inv_ref = parsed["inventory"]
                    inventories["surfaces"] = [parsed["inventory"][c] for c in parsed["order"]]
                elif parsed["inventory"] != surf_inv_ref:
                    fail(f"{host}: surfaces inventory differs across hosts")

        ref_check_sha: str | None = None
        for st in steps_by_kind.get("check", []):
            if st["name"].startswith("ops-check-"):
                tier = st["tier"]
                parsed = parse_ops_log(st["_text"], st["log"])
                if parsed["backend"] != tier:
                    fail(f"{host}: ops check tier {tier} reported {parsed['backend']}")
                ops_field_backends[tier] = parsed["field_backends"]
                out_sha = sha256_bytes(canonical_json(parsed["outputs"]).encode("utf-8"))
                check_digests[f"ops:{tier}"] = out_sha
                if ref_check_sha is None:
                    ref_check_sha = out_sha
                elif out_sha != ref_check_sha:
                    fail(f"{host}: ops oracle digest mismatch on tier {tier}")
            elif st["name"] == "surfaces-check":
                parsed = parse_surfaces_log(st["_text"], st["log"])
                if parsed["complete"] is None or parsed["complete"] != len(parsed["checked"]):
                    fail(f"{host}: incomplete surfaces check ({parsed['complete']} != {len(parsed['checked'])})")
                if surf_inv_ref is not None and len(parsed["checked"]) != len(surf_inv_ref):
                    fail(f"{host}: surfaces check count {len(parsed['checked'])} != inventory {len(surf_inv_ref)}")
                check_digests["surfaces"] = sha256_bytes(canonical_json(parsed["checked"]).encode("utf-8"))
            elif st["name"] in ("gf16-check", "gf16-pres-check"):
                check_digests[st["name"]] = st["log_sha256"]

        # Native operations (5x1).
        ops_steps = sorted(steps_by_kind.get("ops", []), key=lambda s: s["cycle"])
        if len(ops_steps) != runs:
            fail(f"{host}: expected {runs} ops runs, got {len(ops_steps)}")
        ops_vecs: dict[str, list[str]] = {}
        ops_ctrls: list[list[str]] = []
        for st in ops_steps:
            p = parse_ops_log(st["_text"], st["log"])
            if p["backend"] != native:
                fail(f"{host}: ops timing backend {p['backend']} != {native}")
            ops_ctrls.append([p["controls"]["start"], p["controls"]["end"]])
            for cid, ns_str in p["timings"].items():
                ops_vecs.setdefault(cid, []).append(ns_str)
        ops_audit["hosts"][host] = {
            "tier": native,
            "controls": ops_ctrls,
            "field_backends": ops_field_backends.get(native, {}),
            "timings": ops_vecs,
        }

        # Native surfaces (5x1).
        surf_steps = sorted(steps_by_kind.get("surfaces", []), key=lambda s: s["cycle"])
        if len(surf_steps) != runs:
            fail(f"{host}: expected {runs} surfaces runs, got {len(surf_steps)}")
        surf_vecs: dict[str, list[str]] = {}
        surf_ctrls: list[list[str]] = []
        surf_fb: dict[str, str] = {}
        for st in surf_steps:
            p = parse_surfaces_log(st["_text"], st["log"])
            if p["backend"] != native:
                fail(f"{host}: surfaces timing backend {p['backend']} != {native}")
            surf_fb = p["field_backends"]
            c_entry = c_exit = None
            for case, rec in p["timings"].items():
                ctrl_meta = (surf_inv_ref or {}).get(case) or p["inventory"].get(case) or {}
                if ctrl_meta.get("control") or rec.get("control"):
                    phase = rec.get("phase") or ctrl_meta.get("phase")
                    if phase == "entry":
                        c_entry = f"{rec['ns']:.9f}"
                    elif phase == "exit":
                        c_exit = f"{rec['ns']:.9f}"
                else:
                    surf_vecs.setdefault(case, []).append(f"{rec['ns']:.9f}")
            if c_entry is None or c_exit is None:
                fail(f"{host}: missing entry/exit controls in {st['log']}")
            surf_ctrls.append([c_entry, c_exit])
        surf_audit["hosts"][host] = {
            "tier": native,
            "controls": surf_ctrls,
            "field_backends": surf_fb,
            "timings": surf_vecs,
        }

        # Interleaved 120-cell matched-tier ladder.
        tier_data: dict[str, dict[str, Any]] = {t: {"controls": [], "timings": {}, "field_backends": ops_field_backends.get(t, {})} for t in tiers}
        ladder_ids: list[str] = []
        for st in sorted(steps_by_kind.get("tiers", []), key=lambda s: (s["cycle"], s["order_pos"])):
            t = st["tier"]
            p = parse_ops_log(st["_text"], st["log"])
            if p["backend"] != t:
                fail(f"{host}: tier ladder {t} reported {p['backend']}")
            tier_data[t]["controls"].append([p["controls"]["start"], p["controls"]["end"]])
            if not ladder_ids:
                ladder_ids = sorted(p["timings"].keys())
            for cid, ns_str in p["timings"].items():
                tier_data[t]["timings"].setdefault(cid, []).append(ns_str)
        if not tiers_audit["cells"]:
            tiers_audit["cells"] = ladder_ids
        tiers_audit["hosts"][host] = tier_data

        # Native competitors.
        pres_runs = int(manifest.get("pres_runs", runs))
        gf8_runs = [parse_gf8_log(st["_text"], st["log"]) for st in sorted(steps_by_kind.get("comp-gf8", []), key=lambda s: s["cycle"])]
        gf16_runs = [parse_gf16_log(st["_text"], st["log"]) for st in sorted(steps_by_kind.get("comp-gf16", []), key=lambda s: s["cycle"])]
        gf16_pres_runs = [parse_gf16_pres_log(st["_text"], st["log"]) for st in sorted(steps_by_kind.get("comp-gf16-pres", []), key=lambda s: s["cycle"])]
        prime_runs = [parse_prime_log(st["_text"], st["log"]) for st in sorted(steps_by_kind.get("comp-prime", []), key=lambda s: s["cycle"])]
        if gf8_runs and len(gf8_runs) != runs:
            fail(f"{host}: expected {runs} gf8 runs, got {len(gf8_runs)}")
        if gf16_runs and len(gf16_runs) != runs:
            fail(f"{host}: expected {runs} gf16 runs, got {len(gf16_runs)}")
        if prime_runs and len(prime_runs) != runs:
            fail(f"{host}: expected {runs} prime runs, got {len(prime_runs)}")
        if gf16_pres_runs and len(gf16_pres_runs) != pres_runs:
            fail(f"{host}: expected {pres_runs} gf16-pres runs, got {len(gf16_pres_runs)}")

        def agg_gf8(runs_list: list[dict[str, Any]]) -> dict[str, Any]:
            rows_out: dict[str, Any] = {}
            for key in runs_list[0]["rows"]:
                base = runs_list[0]["rows"][key]
                rows_out[key] = {
                    "op": base["op"],
                    "row_len": base["row_len"],
                    "sources": base["sources"],
                    "rows": base["rows"],
                    "arms": {arm: [r["rows"][key][arm] for r in runs_list] for arm in ("fgf", "ISA-L", "klauspost")},
                }
            return {
                "meta": runs_list[0]["meta"],
                "controls": [r["control"] for r in runs_list],
                "rows": rows_out,
            }

        def agg_gf16(runs_list: list[dict[str, Any]]) -> dict[str, Any]:
            rows_out: dict[str, Any] = {}
            for key in runs_list[0]["rows"]:
                base = runs_list[0]["rows"][key]
                arms = list(base["arms"].keys())
                rows_out[key] = {
                    "op": base["op"],
                    "row_len": base["row_len"],
                    "sources": base["sources"],
                    "rows": base["rows"],
                    "schedule": base["schedule"],
                    "arms": {arm: [r["rows"][key]["arms"][arm] for r in runs_list] for arm in arms},
                }
            return {
                "meta": runs_list[0]["meta"],
                "controls": {k: [r["controls"][k] for r in runs_list] for k in runs_list[0]["controls"]},
                "rows": rows_out,
            }

        def agg_gf16_pres(runs_list: list[dict[str, Any]]) -> dict[str, Any]:
            cases_out: dict[str, Any] = {}
            for case, rec in runs_list[0]["records"].items():
                cases_out[case] = {
                    "meta": {k: rec[k] for k in rec if k not in ("ns", "p10_ns", "p90_ns", "samples", "batch_reps")},
                    "ns": [f"{r['records'][case]['ns']:.9f}" for r in runs_list],
                }
            return {"cases": cases_out}

        def agg_prime(runs_list: list[dict[str, Any]]) -> dict[str, Any]:
            rows_out: dict[str, Any] = {}
            for key in runs_list[0]["rows"]:
                base = runs_list[0]["rows"][key]
                rows_out[key] = {
                    "field": base["field"],
                    "kind": base["kind"],
                    "op": base["op"],
                    "row_len": base["row_len"],
                    "arms": {arm: [r["rows"][key][arm] for r in runs_list] for arm in ("fgf", "Plonky3")},
                }
            return {
                "meta": runs_list[0]["meta"],
                "controls": [r["control"] for r in runs_list],
                "rows": rows_out,
            }

        comp_audit["hosts"][host] = {
            "gf8": agg_gf8(gf8_runs) if gf8_runs else None,
            "gf16": agg_gf16(gf16_runs) if gf16_runs else None,
            "gf16_presentations": agg_gf16_pres(gf16_pres_runs) if gf16_pres_runs else None,
            "prime": agg_prime(prime_runs) if prime_runs else None,
        }

        campaign["hosts"][host] = {
            "manifest_sha256": sha256_file(mpath),
            "native_tier": native,
            "tiers": tiers,
            "runs": runs,
            "gf16_presentations_runs": pres_runs,
            "kernel": manifest["kernel"],
            "rustc": manifest["rustc_vv"].splitlines()[0] if manifest["rustc_vv"] else "",
            "go_version": manifest["go_version"],
            "libisal_version": manifest["libisal_version"],
            "gcc_version": manifest["gcc_version"],
            "governor": manifest["governor"],
            "pinned_core": manifest["pinned_core"],
            "binaries": manifest["binaries"],
            "check_digests": check_digests,
            "raw_log_digests": {st["name"]: st["log_sha256"] for st in manifest["steps"]},
        }

    # Check fail-closed accounting on every ingested inventory item.
    for entry in inventories["operations"]:
        ops_work_bytes(entry)
    for entry in inventories["surfaces"]:
        if not entry.get("control"):
            surface_work_bytes(entry)

    outputs = {
        "benchmarks/audit/campaign-4.5.1.json": pretty_json(campaign),
        "benchmarks/audit/inventories-4.5.1.json": canonical_json(inventories),
        "benchmarks/audit/operations-4.5.1.json": canonical_json(ops_audit),
        "benchmarks/audit/surfaces-4.5.1.json": canonical_json(surf_audit),
        "benchmarks/audit/tiers-4.5.1.json": canonical_json(tiers_audit),
        "benchmarks/audit/competitors-4.5.1.json": canonical_json(comp_audit),
    }
    for rel, text in outputs.items():
        check_privacy(text, rel)
        dest = output_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")

    rendered = render_all(output_root)
    for rel, text in rendered.items():
        check_privacy(text, rel)
        dest = output_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Pure-Python deterministic SVG helpers
# ---------------------------------------------------------------------------

def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _nice_ticks(max_val: float, count: int = 5) -> list[float]:
    if max_val <= 0:
        return [0.0, 1.0]
    raw = max_val / count
    exp = math.floor(math.log10(raw))
    frac = raw / (10 ** exp)
    step = (1 if frac <= 1 else 2 if frac <= 2 else 5 if frac <= 5 else 10) * (10 ** exp)
    top = math.ceil(max_val / step) * step
    ticks = []
    cur = 0.0
    while cur <= top + step * 1e-6:
        ticks.append(round(cur, 6))
        cur += step
    return ticks


def svg_grouped_bars(
    title: str,
    desc: str,
    labels: list[str],
    series: list[tuple[str, str, list[float | None]]],
    unit: str,
    width: int = 960,
    height: int = 500,
    left_pad: int = 230,
) -> str:
    vals = [v for _, _, vs in series for v in vs if v is not None and v > 0]
    max_v = max(vals) * 1.12 if vals else 1.0
    ticks = _nice_ticks(max_v, 5)
    axis_max = ticks[-1] if ticks else 1.0
    top_pad, bot_pad, right_pad = 82, 48, 72
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bot_pad
    n_groups = max(1, len(labels))
    n_ser = max(1, len(series))
    group_h = plot_h / n_groups
    bar_h = max(4.0, (group_h * 0.72) / n_ser)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">',
        f"<title>{_esc(title)}</title>",
        f"<desc>{_esc(desc)}</desc>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="#111827">{_esc(title)}</text>',
        f'<text x="16" y="44" font-size="11" fill="#4b5563">{_esc(desc)}</text>',
    ]
    # Dedicated legend row below the subtitle so it never collides with the title.
    lx = 16.0
    for name, color, _ in series:
        lines.append(f'<rect x="{lx:.1f}" y="56" width="10" height="10" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 14:.1f}" y="65" font-size="11" fill="#374151">{_esc(name)}</text>')
        lx += max(95.0, len(name) * 6.8 + 30.0)
    # Subtle alternating row bands for horizontal eye tracking.
    for gi in range(len(labels)):
        if gi % 2 == 0:
            gy = top_pad + gi * group_h
            lines.append(f'<rect x="{left_pad}" y="{gy:.1f}" width="{plot_w:.1f}" height="{group_h:.1f}" fill="#f8fafc"/>')
    # Grid & ticks.
    for t in ticks:
        x = left_pad + (t / axis_max) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{top_pad}" x2="{x:.1f}" y2="{top_pad + plot_h}" stroke="#e5e7eb" stroke-width="1"/>')
        tlabel = f"{t:g}"
        lines.append(f'<text x="{x:.1f}" y="{top_pad + plot_h + 18}" text-anchor="middle" font-size="11" fill="#4b5563">{tlabel}</text>')
    lines.append(f'<text x="{left_pad + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" font-size="11" fill="#374151">{_esc(unit)}</text>')
    # Bars.
    for gi, lbl in enumerate(labels):
        gy = top_pad + gi * group_h
        mid_y = gy + group_h / 2 + 4
        lines.append(f'<text x="{left_pad - 10}" y="{mid_y:.1f}" text-anchor="end" font-size="11" fill="#111827">{_esc(lbl)}</text>')
        band_top = gy + (group_h - bar_h * n_ser) / 2
        for si, (_, color, vs) in enumerate(series):
            v = vs[gi]
            by = band_top + si * bar_h
            if v is None:
                continue
            bw = max(1.0, (v / axis_max) * plot_w)
            lines.append(f'<rect x="{left_pad}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, bar_h - 1.5):.1f}" fill="{color}" rx="1"/>')
            lines.append(f'<text x="{left_pad + bw + 4:.1f}" y="{by + bar_h * 0.72:.1f}" font-size="10" fill="#374151">{fmt_3sf(v)}</text>')
    lines.append(f'<line x1="{left_pad}" y1="{top_pad}" x2="{left_pad}" y2="{top_pad + plot_h}" stroke="#374151" stroke-width="1"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def svg_line_categorical(
    title: str,
    desc: str,
    xlabels: list[str],
    series: list[tuple[str, str, str, list[float | None]]],
    unit: str,
    width: int = 1080,
    height: int = 600,
) -> str:
    vals = [v for _, _, _, vs in series for v in vs if v is not None and v > 0]
    max_v = max(vals) * 1.12 if vals else 1.0
    ticks = _nice_ticks(max_v, 5)
    axis_max = ticks[-1] if ticks else 1.0
    left_pad, top_pad, right_pad, bot_pad = 72, 80, 32, 58
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bot_pad
    n = max(1, len(xlabels))
    xs = [left_pad + (i / max(1, n - 1)) * plot_w for i in range(n)]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">',
        f"<title>{_esc(title)}</title>",
        f"<desc>{_esc(desc)}</desc>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="#111827">{_esc(title)}</text>',
        f'<text x="16" y="44" font-size="11" fill="#4b5563">{_esc(desc)}</text>',
    ]
    lx = 16.0
    for name, color, dash, _ in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx:.1f}" y1="62" x2="{lx + 20:.1f}" y2="62" stroke="{color}" stroke-width="2"{da}/>')
        lines.append(f'<text x="{lx + 25:.1f}" y="66" font-size="11" fill="#374151">{_esc(name)}</text>')
        lx += max(125.0, len(name) * 6.5 + 42.0)
    for t in ticks:
        y = top_pad + plot_h - (t / axis_max) * plot_h
        lines.append(f'<line x1="{left_pad}" y1="{y:.1f}" x2="{left_pad + plot_w}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{left_pad - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{t:g}</text>')
    for i, xl in enumerate(xlabels):
        lines.append(f'<text x="{xs[i]:.1f}" y="{top_pad + plot_h + 18}" text-anchor="middle" font-size="11" fill="#374151">{_esc(xl)}</text>')
    lines.append(f'<text x="18" y="{top_pad + plot_h / 2:.1f}" transform="rotate(-90 18 {top_pad + plot_h / 2:.1f})" text-anchor="middle" font-size="11" fill="#374151">{_esc(unit)}</text>')
    for _, color, dash, vs in series:
        pts = [(xs[i], top_pad + plot_h - (v / axis_max) * plot_h) for i, v in enumerate(vs) if v is not None]
        if len(pts) >= 2:
            d = " ".join(f"{'M' if j == 0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py) in enumerate(pts))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"{da}/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')
    lines.append(f'<line x1="{left_pad}" y1="{top_pad}" x2="{left_pad}" y2="{top_pad + plot_h}" stroke="#374151" stroke-width="1"/>')
    lines.append(f'<line x1="{left_pad}" y1="{top_pad + plot_h}" x2="{left_pad + plot_w}" y2="{top_pad + plot_h}" stroke="#374151" stroke-width="1"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def svg_faceted_competitors(
    title: str,
    desc: str,
    panels: list[tuple[str, list[str], list[tuple[str, str, list[float | None]]]]],
    unit: str,
    width: int = 1080,
    height: int = 480,
    left_label: int = 175,
) -> str:
    all_vals = [v for _, _, ser in panels for _, _, vs in ser for v in vs if v is not None and v > 0]
    max_v = max(all_vals) * 1.15 if all_vals else 1.0
    ticks = _nice_ticks(max_v, 4)
    axis_max = ticks[-1] if ticks else 1.0
    n_panels = max(1, len(panels))
    panel_w = (width - 32) / n_panels
    top_pad, bot_pad = 86, 46
    plot_h = height - top_pad - bot_pad
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">',
        f"<title>{_esc(title)}</title>",
        f"<desc>{_esc(desc)}</desc>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="26" font-size="15" font-weight="600" fill="#111827">{_esc(title)}</text>',
        f'<text x="16" y="44" font-size="11" fill="#4b5563">{_esc(desc)}</text>',
    ]
    if panels and panels[0][2]:
        lx = 16.0
        for name, color, _ in panels[0][2]:
            lines.append(f'<rect x="{lx:.1f}" y="54" width="10" height="10" fill="{color}" rx="2"/>')
            lines.append(f'<text x="{lx + 14:.1f}" y="63" font-size="11" fill="#374151">{_esc(name)}</text>')
            lx += max(100.0, len(name) * 6.8 + 30.0)
    for pi, (pname, labels, series) in enumerate(panels):
        px0 = 16 + pi * panel_w
        if pi > 0:
            lines.append(f'<line x1="{px0:.1f}" y1="{top_pad - 14}" x2="{px0:.1f}" y2="{top_pad + plot_h + 24}" stroke="#e5e7eb" stroke-width="1"/>')
        plot_x = px0 + left_label
        plot_w = panel_w - left_label - 56
        ng = max(1, len(labels))
        ns = max(1, len(series))
        gh = plot_h / ng
        bh = max(4.0, (gh * 0.76) / ns)
        lines.append(f'<text x="{plot_x:.1f}" y="80" font-size="12" font-weight="600" fill="#111827">{_esc(pname)}</text>')
        for gi in range(len(labels)):
            if gi % 2 == 0:
                gy = top_pad + gi * gh
                lines.append(f'<rect x="{plot_x:.1f}" y="{gy:.1f}" width="{plot_w:.1f}" height="{gh:.1f}" fill="#f8fafc"/>')
        for t in ticks:
            x = plot_x + (t / axis_max) * plot_w
            lines.append(f'<line x1="{x:.1f}" y1="{top_pad}" x2="{x:.1f}" y2="{top_pad + plot_h}" stroke="#e5e7eb" stroke-width="1"/>')
            lines.append(f'<text x="{x:.1f}" y="{top_pad + plot_h + 16}" text-anchor="middle" font-size="10" fill="#4b5563">{t:g}</text>')
        lines.append(f'<text x="{plot_x + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" font-size="11" fill="#374151">{_esc(unit)}</text>')
        for gi, lbl in enumerate(labels):
            gy = top_pad + gi * gh
            lines.append(f'<text x="{plot_x - 8:.1f}" y="{gy + gh / 2 + 4:.1f}" text-anchor="end" font-size="10" fill="#111827">{_esc(lbl)}</text>')
            btop = gy + (gh - bh * ns) / 2
            for si, (_, color, vs) in enumerate(series):
                v = vs[gi]
                if v is None:
                    continue
                by = btop + si * bh
                bw = max(1.0, (v / axis_max) * plot_w)
                lines.append(f'<rect x="{plot_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, bh - 1.2):.1f}" fill="{color}" rx="1"/>')
                lines.append(f'<text x="{plot_x + bw + 3:.1f}" y="{by + bh * 0.74:.1f}" font-size="9" fill="#374151">{fmt_3sf(v)}</text>')
        lines.append(f'<line x1="{plot_x:.1f}" y1="{top_pad}" x2="{plot_x:.1f}" y2="{top_pad + plot_h}" stroke="#374151" stroke-width="1"/>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage 2: Offline validation & rendering (9 Markdown pages + 10 SVGs)
# ---------------------------------------------------------------------------

def render_all(root: Path) -> dict[str, str]:
    audit_dir = root / "benchmarks/audit"
    for rel in AUDIT_FILES:
        if not (root / rel).exists():
            fail(f"missing required audit artifact: {rel}")
    fields_doc = load_json_strict(audit_dir / "fields.json")
    hosts_doc = load_json_strict(audit_dir / "hosts.json")
    campaign = load_json_strict(audit_dir / "campaign-4.5.1.json")
    inventories = load_json_strict(audit_dir / "inventories-4.5.1.json")
    ops_audit = load_json_strict(audit_dir / "operations-4.5.1.json")
    surf_audit = load_json_strict(audit_dir / "surfaces-4.5.1.json")
    tiers_audit = load_json_strict(audit_dir / "tiers-4.5.1.json")
    comp_audit = load_json_strict(audit_dir / "competitors-4.5.1.json")

    if campaign.get("library_sha") != LIBRARY_SHA:
        fail(f"campaign library_sha mismatch: {campaign.get('library_sha')!r}")

    host_order: list[str] = hosts_doc["order"]
    field_map: dict[str, dict[str, Any]] = fields_doc["fields"]
    field_order: list[str] = fields_doc["order"]
    surf_aliases: dict[str, str] = fields_doc["surface_aliases"]

    ops_inv = {e["id"]: e for e in inventories["operations"]}
    surf_inv = {e["case"]: e for e in inventories["surfaces"]}

    # Validate fail-closed accounting on all inventory rows.
    ops_meta: dict[str, tuple[int | None, str]] = {cid: ops_work_bytes(e) for cid, e in ops_inv.items()}
    surf_meta: dict[str, tuple[int | None, str]] = {c: surface_work_bytes(e) for c, e in surf_inv.items() if not e.get("control")}

    unstable_map: dict[tuple[str, str, str, str, str], str] = {}

    def ops_cell(host: str, cid: str, tier: str | None = None) -> tuple[float | None, bool, str]:
        if tier is None:
            hdata = ops_audit["hosts"].get(host)
            if not hdata or cid not in hdata["timings"]:
                return None, False, "GiB/s"
            ns_vals = parse_dec_vec(hdata["timings"][cid])
            tname = hdata["tier"]
        else:
            tdata = tiers_audit["hosts"].get(host, {}).get(tier)
            if not tdata or cid not in tdata["timings"]:
                return None, False, "GiB/s"
            ns_vals = parse_dec_vec(tdata["timings"][cid])
            tname = tier
        med_ns, lo_ns, hi_ns, spread, unstab = run_stats(ns_vals)
        work_b, unit = ops_meta[cid]
        val = gib_per_sec(work_b, med_ns) if work_b is not None else med_ns
        if unstab:
            entry = ops_inv[cid]
            fname = field_map.get(entry["field"], {}).get("name", entry["field"])
            geom = f"{entry['row_len']}x{entry['rows']}x{entry['sources']}"
            key = (hosts_doc["hosts"][host]["label"], tname, fname, entry["operation"], geom)
            unstable_map[key] = f"spread {spread * 100:.1f}% ({lo_ns:.1f}..{hi_ns:.1f} ns)"
        return val, unstab, unit

    def pair_cell(cid: str, digits: int, tier_wc: str | None = None, tier_gc: str | None = None) -> str:
        vw, uw, _ = ops_cell("willow-cove", cid, tier_wc)
        vg, ug, _ = ops_cell("golden-cove", cid, tier_gc)
        sw = f"{fmt_sig(vw, digits)}{'†' if uw else ''}" if vw is not None else "-"
        sg = f"{fmt_sig(vg, digits)}{'†' if ug else ''}" if vg is not None else "-"
        return f"{sw} / {sg}"

    def pair_digits(cids: list[str]) -> int:
        vals: list[float | None] = []
        for cid in cids:
            for h in host_order:
                if h in ops_audit["hosts"] and cid in ops_audit["hosts"][h]["timings"]:
                    vals.append(ops_cell(h, cid)[0])
        return table_digits(vals)

    def surf_cell(host: str, case: str) -> tuple[float | None, bool]:
        hdata = surf_audit["hosts"].get(host)
        if not hdata or case not in hdata["timings"]:
            return None, False
        ns_vals = parse_dec_vec(hdata["timings"][case])
        med_ns, lo_ns, hi_ns, spread, unstab = run_stats(ns_vals)
        work_b, _ = surf_meta[case]
        val = gib_per_sec(work_b, med_ns) if work_b is not None else med_ns
        if unstab:
            entry = surf_inv[case]
            key = (hosts_doc["hosts"][host]["label"], hdata["tier"], surf_aliases.get(entry["field"], entry["field"]), _surf_op(entry), str(entry.get("bytes", "")))
            unstable_map[key] = f"spread {spread * 100:.1f}% ({lo_ns:.1f}..{hi_ns:.1f} ns)"
        return val, unstab

    def surf_pair_str(case: str) -> str:
        parts = []
        for hk in host_order:
            val, unstab = surf_cell(hk, case)
            parts.append(f"{fmt_3sf(val)}{'†' if unstab else ''}" if val is not None else "-")
        return " / ".join(parts)

    def fname(slug: str) -> str:
        return field_map.get(slug, {}).get("name", slug)

    pages: dict[str, str] = {}
    charts: dict[str, str] = {}

    # Helper to format competitor row with >5% conditional bolding and control-drift gate.
    def comp_row(
        arm_data: dict[str, dict[str, list[str]]],
        arms: list[str],
        work_b: int | None,
        is_latency: bool,
        controls_ok: dict[str, bool] | None = None,
        unstable_ctx: tuple[str, str, str] | None = None,
    ) -> list[str]:
        meds: dict[str, dict[str, float | None]] = {h: {} for h in host_order}
        flags: dict[str, dict[str, bool]] = {h: {} for h in host_order}
        all_nums: list[float | None] = []
        for h in host_order:
            for arm in arms:
                raw_v = arm_data.get(h, {}).get(arm)
                if raw_v is None:
                    meds[h][arm] = None
                    flags[h][arm] = False
                else:
                    med_ns, lo_ns, hi_ns, spread, unstab = run_stats(parse_dec_vec(raw_v))
                    val = med_ns if is_latency else gib_per_sec(work_b or 1, med_ns)
                    meds[h][arm] = val
                    flags[h][arm] = unstab
                    all_nums.append(val)
                    if unstab and unstable_ctx is not None:
                        f_lbl, o_lbl, g_lbl = unstable_ctx
                        key = (hosts_doc["hosts"][h]["label"], arm, f_lbl, o_lbl, g_lbl)
                        unstable_map[key] = f"spread {spread * 100:.1f}% ({lo_ns:.1f}..{hi_ns:.1f} ns)"
        digs = table_digits(all_nums)
        winners: dict[str, str | None] = {}
        for h in host_order:
            ctrl_pass = True if controls_ok is None else controls_ok.get(h, False)
            avail = [(arm, meds[h][arm]) for arm in arms if meds[h][arm] is not None]
            if ctrl_pass and len(avail) >= 2:
                avail.sort(key=lambda x: x[1] if is_latency else -x[1])
                best_arm, best_v = avail[0]
                next_arm, next_v = avail[1]
                if not flags[h][best_arm] and not flags[h][next_arm]:
                    ratio = (next_v / best_v) if is_latency else (best_v / next_v)
                    winners[h] = best_arm if ratio > WIN_RATIO else None
                else:
                    winners[h] = None
            else:
                winners[h] = None
        cells = []
        for arm in arms:
            parts = []
            for h in host_order:
                v = meds[h][arm]
                if v is None:
                    parts.append("-")
                else:
                    s = f"{fmt_sig(v, digs)}{'†' if flags[h][arm] else ''}"
                    parts.append(f"**{s}**" if winners[h] == arm else s)
            cells.append(" / ".join(parts))
        return cells

    def gf8_ctrl_ok(h: str) -> bool:
        g8 = (comp_audit["hosts"].get(h) or {}).get("gf8")
        if not g8:
            return False
        isal_ratios: list[float] = []
        kp_ratios: list[float] = []
        for c in g8.get("controls", []):
            fgf_v = float(Decimal(c["fgf"]))
            if fgf_v <= 0:
                return False
            isal_v = float(Decimal(c["isal_slot"]))
            kp_v = float(Decimal(c["kp_slot"]))
            if isal_v > 0:
                isal_ratios.append(isal_v / fgf_v)
            if kp_v > 0:
                kp_ratios.append(kp_v / fgf_v)
        return (
            bool(isal_ratios)
            and bool(kp_ratios)
            and CONTROL_LO <= float(statistics.median(isal_ratios)) <= CONTROL_HI
            and CONTROL_LO <= float(statistics.median(kp_ratios)) <= CONTROL_HI
        )

    def gf16_ctrl_ok(h: str, row_key: str) -> bool:
        g16 = (comp_audit["hosts"].get(h) or {}).get("gf16")
        if not g16:
            return False
        raw = g16.get("controls", {}).get(row_key)
        if not raw:
            return False
        vals = [float(Decimal(v)) for v in raw]
        return bool(vals) and CONTROL_LO <= float(statistics.median(vals)) <= CONTROL_HI

    def prime_ctrl_ok(h: str) -> bool:
        pr = (comp_audit["hosts"].get(h) or {}).get("prime")
        if not pr:
            return False
        ratios: list[float] = []
        for c in pr.get("controls", []):
            fgf_v = float(Decimal(c["fgf"]))
            ov = float(Decimal(c["other"]))
            if fgf_v <= 0 or ov <= 0:
                return False
            ratios.append(ov / fgf_v)
        return bool(ratios) and CONTROL_LO <= float(statistics.median(ratios)) <= CONTROL_HI

    def _ops_cid_first(*candidates: str) -> str | None:
        for c in candidates:
            if c in ops_inv:
                return c
        return None

    def _ops_ns_cell(host: str, cid: str) -> tuple[float | None, bool]:
        hdata = ops_audit["hosts"].get(host)
        if not hdata or cid not in hdata["timings"]:
            return None, False
        med_ns, lo_ns, hi_ns, spread, unstab = run_stats(parse_dec_vec(hdata["timings"][cid]))
        if unstab:
            entry = ops_inv[cid]
            fname_u = field_map.get(entry["field"], {}).get("name", entry["field"])
            geom = f"{entry['row_len']}x{entry['rows']}x{entry['sources']}"
            key = (hosts_doc["hosts"][host]["label"], hdata["tier"], fname_u, entry["operation"], geom)
            unstable_map[key] = f"spread {spread * 100:.1f}% ({lo_ns:.1f}..{hi_ns:.1f} ns)"
        return med_ns, unstab

    def _pair_ns_opt(cid: str | None, digits: int) -> str:
        if cid is None:
            return "-"
        vw, uw = _ops_ns_cell("willow-cove", cid)
        vg, ug = _ops_ns_cell("golden-cove", cid)
        sw = f"{fmt_sig(vw, digits)}{'†' if uw else ''}" if vw is not None else "-"
        sg = f"{fmt_sig(vg, digits)}{'†' if ug else ''}" if vg is not None else "-"
        return f"{sw} / {sg}"

    def _pair_ns_digits_opt(cids: list[str | None]) -> int:
        vals: list[float | None] = []
        for cid in cids:
            if cid is None:
                continue
            for h in host_order:
                if h in ops_audit["hosts"] and cid in ops_audit["hosts"][h]["timings"]:
                    vals.append(_ops_ns_cell(h, cid)[0])
        return table_digits(vals)

    def _pair_opt(cid: str | None, digits: int, tier_wc: str | None = None, tier_gc: str | None = None) -> str:
        if cid is None:
            return "-"
        return pair_cell(cid, digits, tier_wc, tier_gc)

    def _pair_digits_opt(cids: list[str | None]) -> int:
        return pair_digits([c for c in cids if c is not None])

    def _surf_pair_dig(case: str | None, digits: int) -> str:
        if not case:
            return "-"
        parts = []
        for hk in host_order:
            val, unstab = surf_cell(hk, case)
            parts.append(f"{fmt_sig(val, digits)}{'†' if unstab else ''}" if val is not None else "-")
        return " / ".join(parts)

    def _surf_digits(cases: list[str | None]) -> int:
        vals: list[float | None] = []
        for c in cases:
            if not c:
                continue
            for hk in host_order:
                if hk in surf_audit["hosts"] and c in surf_audit["hosts"][hk]["timings"]:
                    vals.append(surf_cell(hk, c)[0])
        return table_digits(vals)

    def _comp_arm_med(arm_data: dict[str, dict[str, list[str]]], host: str, arm: str, work_b: int) -> tuple[float | None, bool]:
        raw_v = arm_data.get(host, {}).get(arm)
        if raw_v is None:
            return None, False
        med_ns, _, _, _, unstab = run_stats(parse_dec_vec(raw_v))
        return gib_per_sec(work_b, med_ns), unstab

    # --- Build Charts (10 deterministic SVGs) ---
    bin_fields = [f for f in field_order if field_map[f]["family"] == "binary"]
    pri_fields = [f for f in field_order if field_map[f]["family"] == "prime"]

    def make_bar_chart(filename: str, title: str, desc: str, f_list: list[str], suffix: str, unit: str, w: int, h: int) -> None:
        labels = [fname(f) for f in f_list if f"{f}/{suffix}" in ops_inv]
        cids = [f"{f}/{suffix}" for f in f_list if f"{f}/{suffix}" in ops_inv]
        series = []
        for hk in host_order:
            vs = [ops_cell(hk, cid)[0] for cid in cids]
            series.append((hosts_doc["hosts"][hk]["label"], HOST_COLORS[hk], vs))
        charts[filename] = svg_grouped_bars(title, desc, labels, series, unit, width=w, height=h)

    make_bar_chart(
        "benchmarks/charts/binary-mul-add.svg",
        "Binary Fields: mul_add (4 KiB, aligned, unprepared)",
        "Willow Cove vs Golden Cove · GiB/s (higher is better) · fgf v4.5.1",
        bin_fields, "mul_add/unprepared/4096x1x1/aligned", "GiB/s", 960, 540,
    )
    make_bar_chart(
        "benchmarks/charts/prime-mul-add.svg",
        "Prime & Extension Fields: mul_add (4 KiB, aligned, unprepared)",
        "Willow Cove vs Golden Cove · GiB/s (higher is better) · fgf v4.5.1",
        pri_fields, "mul_add/unprepared/4096x1x1/aligned", "GiB/s", 960, 500,
    )
    mat_fields = ["gf8-aes", "gf8-rs", "gf16-rijndael", "m31", "goldilocks", "qm31", "residue-1000000007"]
    make_bar_chart(
        "benchmarks/charts/matrix-8x8.svg",
        "Matrix 8×8: mul_add_matrix (4 KiB rows, aligned, prepared)",
        "Willow Cove vs Golden Cove · MAC GiB/s (R×K×L, higher is better) · fgf v4.5.1",
        mat_fields, "mul_add_matrix/prepared/4096x8x8/aligned", "MAC GiB/s", 960, 500,
    )
    dot_cids = [f"{f}/dot_product/unprepared/4096x1x1/aligned" for f in mat_fields if f"{f}/dot_product/unprepared/4096x1x1/aligned" in ops_inv]
    dot_labels = [fname(c.split("/")[0]) for c in dot_cids]
    if "gf2-bits/dot_product/unprepared/4096x1x2/aligned" in ops_inv:
        dot_cids.append("gf2-bits/dot_product/unprepared/4096x1x2/aligned")
        dot_labels.append(fname("gf2-bits"))
    charts["benchmarks/charts/dot-product.svg"] = svg_grouped_bars(
        "Dot Product (4 KiB, aligned, unprepared)",
        "Willow Cove vs Golden Cove · GiB/s (higher is better) · fgf v4.5.1",
        dot_labels,
        [(hosts_doc["hosts"][hk]["label"], HOST_COLORS[hk], [ops_cell(hk, c)[0] for c in dot_cids]) for hk in host_order],
        "GiB/s", 960, 520,
    )
    # Short-row GF8 chart (latency, ns/op).
    sr_sizes = [64, 128, 256, 512, 1024, 2047, 2048, 2049, 4096]
    sr_x = [f"{s} B" if s < 1024 else (f"{s // 1024} KiB" if s % 1024 == 0 else f"{s} B") for s in sr_sizes]
    sr_series = []
    for f, short_lbl, dash in (("gf8-aes", "AES", ""), ("gf8-rs", "RS", "6,3")):
        for hk in host_order:
            vs = []
            for s in sr_sizes:
                cid = f"{f}/mul_add/unprepared/{s}x1x1/aligned"
                if cid in ops_inv and hk in ops_audit["hosts"] and cid in ops_audit["hosts"][hk]["timings"]:
                    vs.append(float(statistics.median(parse_dec_vec(ops_audit["hosts"][hk]["timings"][cid]))))
                else:
                    vs.append(None)
            sr_series.append((f"{short_lbl} — {hosts_doc['hosts'][hk]['label']}", HOST_COLORS[hk], dash, vs))
    charts["benchmarks/charts/gf8-short-rows.svg"] = svg_line_categorical(
        "GF(2^8) Short-Row Latency: mul_add (aligned, unprepared)",
        "Buffer sizes 64 B to 4 KiB · ns/op (lower is better) · fgf v4.5.1",
        sr_x, sr_series, "ns/op", 1080, 520,
    )
    # Bits XOR chart (log2-spaced sizes).
    bx_sizes = [16, 64, 128, 256, 4096, 65536]
    bx_labels = [fmt_bytes(s) for s in bx_sizes]
    bx_cids = [f"gf2-bits/xor_assign/unprepared/{s}x1x1/aligned" for s in bx_sizes]
    charts["benchmarks/charts/bits-xor.svg"] = svg_line_categorical(
        "Packed GF(2) XOR Throughput by Buffer Size",
        "Willow Cove vs Golden Cove · GiB/s (higher is better) · fgf v4.5.1",
        bx_labels,
        [(hosts_doc["hosts"][hk]["label"], HOST_COLORS[hk], "", [ops_cell(hk, c)[0] if c in ops_inv else None for c in bx_cids]) for hk in host_order],
        "GiB/s", 960, 440,
    )
    # Tier ladder chart.
    tier_chart_fields = ["gf8-aes", "gf8-rs", "gf16-rijndael", "m31", "goldilocks", "qm31"]
    all_tiers = ["v4x", "v3_gfni_crypto", "v3", "v2", "scalar"]
    t_colors = {
        "v4x": "#1e3a8a",
        "v3_gfni_crypto": "#0284c7",
        "v3": "#059669",
        "v2": "#d97706",
        "scalar": "#9ca3af",
    }
    t_labels = [fname(f) for f in tier_chart_fields]
    t_series = []
    for t in all_tiers:
        vs = []
        for f in tier_chart_fields:
            cid = f"{f}/mul_add/unprepared/4096x1x1/aligned"
            v = ops_cell("willow-cove", cid, t)[0] if t in tiers_audit["hosts"].get("willow-cove", {}) else None
            vs.append(v)
        t_series.append((t, t_colors[t], vs))
    charts["benchmarks/charts/tiers.svg"] = svg_grouped_bars(
        "ISA Tier Scaling on Willow Cove: mul_add (4 KiB, aligned)",
        "Throughput by x86-64 SIMD tier · GiB/s (higher is better) · fgf v4.5.1",
        t_labels, t_series, "GiB/s", 1080, 620,
    )

    # Competitor charts.
    gf16_chart_specs = [
        (("mul_add", 1, 1, 65536), "mul_add (64 KiB)"),
        (("mul_into", 1, 1, 65536), "mul_into (64 KiB)"),
        (("mul_assign", 1, 1, 65536), "mul_assign (64 KiB)"),
        (("mul_add_gather_with", 16, 1, 65536), "gather 16→1 (64 KiB)"),
        (("mul_add_matrix_with", 10, 4, 65536), "matrix 10→4 (64 KiB)"),
    ]
    prime_op_label = {
        "dst += c * src": "mul_add",
        "dst = c * src": "mul_into",
        "dst = a * b": "elem_mul",
        "mul_add": "mul_add",
        "mul_into": "mul_into",
    }
    prime_op_order = {"mul_add": 0, "mul_into": 1, "elem_mul": 2}
    prime_field_order = {"Mersenne31": 0, "Goldilocks": 1, "QuadMersenne31": 2}

    gf8_panels = []
    gf16_panels = []
    prime_panels = []
    for hk in host_order:
        hc = comp_audit["hosts"].get(hk)
        if not hc:
            continue
        hl = hosts_doc["hosts"][hk]["label"]
        if hc.get("gf8"):
            g8 = hc["gf8"]["rows"]
            keys = [k for k in ("systematic encode|4096|10|4", "systematic encode|16384|10|4", "systematic encode|65536|10|4") if k in g8]
            labels = [f"{fmt_bytes(g8[k]['row_len'])} 10→4" for k in keys]
            ser = [
                (arm, ARM_COLORS[arm], [gib_per_sec(g8[k]["row_len"] * g8[k]["sources"], float(statistics.median(parse_dec_vec(g8[k]["arms"][arm])))) for k in keys])
                for arm in ("fgf", "ISA-L", "klauspost")
            ]
            gf8_panels.append((hl, labels, ser))
        if hc.get("gf16"):
            g16 = hc["gf16"]["rows"]
            norm_g16 = {k: normalize_comp_arms(v["arms"]) for k, v in g16.items()}
            selected: list[tuple[str, str]] = []
            for spec, lbl in gf16_chart_specs:
                match = next(
                    (
                        k for k, v in g16.items()
                        if v["schedule"] == "fixed" and (v["op"], v["sources"], v["rows"], v["row_len"]) == spec
                    ),
                    None,
                )
                if match is not None:
                    selected.append((match, lbl))
            if not selected:
                fallback_keys = sorted(
                    (k for k, v in g16.items() if v["schedule"] == "fixed"),
                    key=lambda k: (g16[k]["op"], g16[k]["sources"], g16[k]["rows"], g16[k]["row_len"]),
                )
                selected = [(k, f"{g16[k]['op']} ({fmt_bytes(g16[k]['row_len'])})") for k in fallback_keys[:5]]
            labels = [lbl for _, lbl in selected]
            keys = [k for k, _ in selected]
            arms = ["fgf", "GF-Complete", "reed-solomon-erasure", "reed-solomon-simd", "Leopard-RS 1.x"]
            ser = [
                (
                    a,
                    ARM_COLORS[a],
                    [
                        gib_per_sec(g16[k]["row_len"] * g16[k]["sources"], float(statistics.median(parse_dec_vec(norm_g16[k][a]))))
                        if a in norm_g16[k] else None
                        for k in keys
                    ],
                )
                for a in arms
            ]
            gf16_panels.append((hl, labels, ser))
        if hc.get("prime"):
            pr = hc["prime"]["rows"]
            keys = [
                k for k in pr
                if pr[k]["kind"] == "rate" and pr[k]["op"] in prime_op_label
            ]
            keys.sort(key=lambda k: (prime_field_order.get(pr[k]["field"], 9), pr[k]["field"], prime_op_order.get(prime_op_label[pr[k]["op"]], 9), pr[k]["op"]))
            labels = [f"{pr[k]['field']}: {prime_op_label[pr[k]['op']]}" for k in keys]
            ser = [
                (a, ARM_COLORS[a], [gib_per_sec(pr[k]["row_len"], float(statistics.median(parse_dec_vec(pr[k]["arms"][a])))) for k in keys])
                for a in ("fgf", "Plonky3")
            ]
            prime_panels.append((hl, labels, ser))

    charts["benchmarks/charts/competitors-gf8.svg"] = svg_faceted_competitors(
        "GF(2^8) 0x11D Competitors: 10→4 Systematic Encode",
        "Same-process Source GiB/s (K×L, higher is better) · fgf v4.5.1",
        gf8_panels, "Source GiB/s", 1080, 480, left_label=150,
    )
    charts["benchmarks/charts/competitors-gf16.svg"] = svg_faceted_competitors(
        "GF(2^16) Competitors: Fixed 64 KiB Highlights",
        "Same-process Source GiB/s (K×L, higher is better) · fgf v4.5.1",
        gf16_panels, "Source GiB/s", 1080, 560, left_label=155,
    )
    charts["benchmarks/charts/competitors-prime.svg"] = svg_faceted_competitors(
        "Prime & Extension Competitors: 64 KiB vs Plonky3",
        "Same-process GiB/s (-C target-cpu=native, higher is better) · fgf v4.5.1",
        prime_panels, "GiB/s", 1080, 520, left_label=175,
    )

    # --- Build 8 Companion Markdown Pages FIRST (so unstable_map captures all displayed † flags) ---
    audit_footer = "> Full per-run timings, additional buffer sizes, alignments, and unsupported/fallback variants live in `benchmarks/audit/` (see [Finding Any Exact Number](../BENCHMARKS.md#finding-any-exact-number-full-dataset))."

    # Page 2: benchmarks/binary.md
    bin_core_cols = [
        ("add_assign", "unprepared", "`add_assign`"),
        ("mul_into", "unprepared", "`mul_into`"),
        ("mul_add", "unprepared", "`mul_add`"),
        ("mul_add", "prepared", "`mul_add` (prep)"),
        ("mul_assign", "unprepared", "`mul_assign`"),
        ("mul_elementwise_into", "unprepared", "`elem_mul`"),
    ]
    bin_core_rows = [
        (f, [_ops_cid_first(f"{f}/{op}/{prep}/4096x1x1/aligned") for op, prep, _ in bin_core_cols])
        for f in bin_fields
    ]
    bin_core_rows = [(f, cs) for f, cs in bin_core_rows if any(c is not None for c in cs)]
    bin_core_digs = _pair_digits_opt([c for _, cs in bin_core_rows for c in cs])

    bin_scale_sizes = [64, 4096, 65536]
    bin_scale_rows = [
        (f, [_ops_cid_first(f"{f}/mul_add/unprepared/{s}x1x1/aligned") for s in bin_scale_sizes])
        for f in bin_fields
    ]
    bin_scale_rows = [(f, cs) for f, cs in bin_scale_rows if sum(1 for c in cs if c is not None) >= 2]
    bin_scale_digs = _pair_digits_opt([c for _, cs in bin_scale_rows for c in cs])

    bin_sr_rows = [
        (
            s,
            [
                _ops_cid_first(f"gf8-aes/mul_add/unprepared/{s}x1x1/aligned"),
                _ops_cid_first(f"gf8-aes/mul_add/prepared/{s}x1x1/aligned"),
                _ops_cid_first(f"gf8-rs/mul_add/unprepared/{s}x1x1/aligned"),
                _ops_cid_first(f"gf8-rs/mul_add/prepared/{s}x1x1/aligned"),
            ],
        )
        for s in sr_sizes
    ]
    bin_sr_rows = [(s, cs) for s, cs in bin_sr_rows if any(c is not None for c in cs)]
    bin_sr_digs = _pair_ns_digits_opt([c for _, cs in bin_sr_rows for c in cs])

    bin_inv_ops = ["inv_into", "inv_assign", "div_elementwise_into", "div_elementwise_assign"]
    bin_inv_rows = [
        (f, [_ops_cid_first(f"{f}/{op}/unprepared/4096x1x1/aligned") for op in bin_inv_ops])
        for f in bin_fields
    ]
    bin_inv_rows = [(f, cs) for f, cs in bin_inv_rows if any(c is not None for c in cs)]
    bin_inv_digs = _pair_digits_opt([c for _, cs in bin_inv_rows for c in cs])

    b_lines = [
        "# Binary Fields",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput is logical work `1×L` (`GiB/s`, higher is better).",
        "",
        "![Binary mul_add 4 KiB](charts/binary-mul-add.svg)",
        "",
        "## Core Operations (4 KiB, aligned, `GiB/s`)",
        "",
        "| Field | " + " | ".join(lbl for _, _, lbl in bin_core_cols) + " |",
        "| --- | " + " | ".join("---:" for _ in bin_core_cols) + " |",
        *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, bin_core_digs) for c in cs) + " |" for f, cs in bin_core_rows],
    ]
    if bin_scale_rows:
        b_lines.extend([
            "",
            "## Buffer-Size Scaling (`mul_add`, aligned, unprepared, `GiB/s`)",
            "",
            "| Field | " + " | ".join(fmt_bytes(s) for s in bin_scale_sizes) + " |",
            "| --- | " + " | ".join("---:" for _ in bin_scale_sizes) + " |",
            *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, bin_scale_digs) for c in cs) + " |" for f, cs in bin_scale_rows],
        ])
    if bin_sr_rows:
        b_lines.extend([
            "",
            "## `GF(2^8)` Short-Row Latency (`mul_add`, aligned, `ns/op`)",
            "",
            "Lower `ns/op` is better.",
            "",
            "![GF8 short rows](charts/gf8-short-rows.svg)",
            "",
            "| Row | AES (unprep) | AES (prep) | RS (unprep) | RS (prep) |",
            "| ---: | ---: | ---: | ---: | ---: |",
            *[f"| {fmt_bytes(s)} | " + " | ".join(_pair_ns_opt(c, bin_sr_digs) for c in cs) + " |" for s, cs in bin_sr_rows],
        ])
    if bin_inv_rows:
        b_lines.extend([
            "",
            "## Batch Inversion & Division (4 KiB, aligned, `GiB/s`)",
            "",
            "| Field | " + " | ".join(f"`{op}`" for op in bin_inv_ops) + " |",
            "| --- | " + " | ".join("---:" for _ in bin_inv_ops) + " |",
            *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, bin_inv_digs) for c in cs) + " |" for f, cs in bin_inv_rows],
        ])
    b_lines.extend(["", audit_footer, ""])
    pages["benchmarks/binary.md"] = "\n".join(b_lines)

    # Page 3: benchmarks/prime.md
    pri_priority = ["m31", "goldilocks", "qm31", "residue-101", "residue-251", "residue-1000000007", "residue-18446744073709551557", "components-gf49"]
    pri_ordered = [f for f in pri_priority if f in pri_fields] + [f for f in pri_fields if f not in pri_priority]
    pri_core_cols = [
        ("add_assign", "unprepared", "`add_assign`"),
        ("sub_assign", "unprepared", "`sub_assign`"),
        ("mul_into", "unprepared", "`mul_into`"),
        ("mul_add", "unprepared", "`mul_add`"),
        ("mul_assign", "unprepared", "`mul_assign`"),
        ("mul_elementwise_into", "unprepared", "`elem_mul`"),
    ]
    pri_core_rows = [
        (f, [_ops_cid_first(f"{f}/{op}/{prep}/4096x1x1/aligned") for op, prep, _ in pri_core_cols])
        for f in pri_ordered
    ]
    pri_core_rows = [(f, cs) for f, cs in pri_core_rows if any(c is not None for c in cs)]
    pri_core_digs = _pair_digits_opt([c for _, cs in pri_core_rows for c in cs])

    pri_scale_rows = [
        (f, [_ops_cid_first(f"{f}/mul_add/unprepared/{s}x1x1/aligned") for s in bin_scale_sizes])
        for f in pri_ordered
    ]
    pri_scale_rows = [(f, cs) for f, cs in pri_scale_rows if sum(1 for c in cs if c is not None) >= 2]
    pri_scale_digs = _pair_digits_opt([c for _, cs in pri_scale_rows for c in cs])

    pri_inv_rows = [
        (f, [_ops_cid_first(f"{f}/{op}/unprepared/4096x1x1/aligned") for op in bin_inv_ops])
        for f in pri_ordered
    ]
    pri_inv_rows = [(f, cs) for f, cs in pri_inv_rows if any(c is not None for c in cs)]
    pri_inv_digs = _pair_digits_opt([c for _, cs in pri_inv_rows for c in cs])

    p_lines = [
        "# Prime & Extension Fields",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput is logical work `1×L` (`GiB/s`, higher is better).",
        "",
        "![Prime mul_add 4 KiB](charts/prime-mul-add.svg)",
        "",
        "## Core Operations (4 KiB, aligned, `GiB/s`)",
        "",
        "| Field | " + " | ".join(lbl for _, _, lbl in pri_core_cols) + " |",
        "| --- | " + " | ".join("---:" for _ in pri_core_cols) + " |",
        *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, pri_core_digs) for c in cs) + " |" for f, cs in pri_core_rows],
    ]
    if pri_scale_rows:
        p_lines.extend([
            "",
            "## Buffer-Size Scaling (`mul_add`, aligned, unprepared, `GiB/s`)",
            "",
            "| Field | " + " | ".join(fmt_bytes(s) for s in bin_scale_sizes) + " |",
            "| --- | " + " | ".join("---:" for _ in bin_scale_sizes) + " |",
            *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, pri_scale_digs) for c in cs) + " |" for f, cs in pri_scale_rows],
        ])
    if pri_inv_rows:
        p_lines.extend([
            "",
            "## Batch Inversion & Division (4 KiB, aligned, `GiB/s`)",
            "",
            "| Field | " + " | ".join(f"`{op}`" for op in bin_inv_ops) + " |",
            "| --- | " + " | ".join("---:" for _ in bin_inv_ops) + " |",
            *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, pri_inv_digs) for c in cs) + " |" for f, cs in pri_inv_rows],
        ])
    p_lines.extend(["", audit_footer, ""])
    pages["benchmarks/prime.md"] = "\n".join(p_lines)

    # Page 4: benchmarks/multi-row.md
    mr_cols = [
        ("add_assign_rows", "unprepared", "4096x8x1", "`add_rows` (8, GiB/s)"),
        ("mul_add_scatter", "prepared", "4096x8x1", "`scatter` (8, GiB/s)"),
        ("mul_add_gather", "prepared", "4096x1x8", "`gather` (8, GiB/s)"),
        ("mul_add_matrix", "prepared", "4096x8x8", "`matrix` MAC (8×8, GiB/s)"),
        ("mul_into_matrix", "prepared", "4096x8x8", "`matrix_into` MAC (8×8, GiB/s)"),
    ]
    mr_rows = [
        (f, [_ops_cid_first(f"{f}/{op}/{prep}/{geom}/aligned") for op, prep, geom, _ in mr_cols])
        for f in field_order if f != "gf2-bits"
    ]
    mr_rows = [(f, cs) for f, cs in mr_rows if any(c is not None for c in cs)]
    mr_digs = _pair_digits_opt([c for _, cs in mr_rows for c in cs])

    mr_shape_specs = [
        ("2×4 (4 KiB)", "2x4", 4096),
        ("8×8 (64 B)", "8x8", 64),
        ("8×8 (4 KiB)", "8x8", 4096),
        ("8×8 (64 KiB)", "8x8", 65536),
        ("8×32 (4 KiB)", "8x32", 4096),
    ]
    mr_shape_fields = [f for f in ("gf8-rs", "gf16-rijndael") if f in field_map]
    mr_shape_rows = []
    for lbl, shape, sz in mr_shape_specs:
        cs = [
            _ops_cid_first(
                f"{f}/mul_add_matrix/prepared/{sz}x{shape}/aligned",
                f"{f}/mul_add_matrix/unprepared/{sz}x{shape}/aligned",
            )
            for f in mr_shape_fields
        ]
        if any(c is not None for c in cs):
            mr_shape_rows.append((lbl, cs))
    mr_shape_digs = _pair_digits_opt([c for _, cs in mr_shape_rows for c in cs])

    mr_lines = [
        "# Multi-Row Kernels",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). `add_assign_rows` and `scatter` report `R × L` (`GiB/s`), `gather` reports `K × L` (`GiB/s`), and `matrix` reports `R × K × L` (`MAC GiB/s`).",
        "",
        "![Matrix 8x8](charts/matrix-8x8.svg)",
        "",
        "## Across All Fields (4 KiB rows, aligned)",
        "",
        *(
            ["*(No matching multi-row cells in inventory.)*"]
            if not mr_rows
            else [
                "| Field | " + " | ".join(lbl for _, _, _, lbl in mr_cols) + " |",
                "| --- | " + " | ".join("---:" for _ in mr_cols) + " |",
                *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, mr_digs) for c in cs) + " |" for f, cs in mr_rows],
            ]
        ),
    ]
    if mr_shape_rows:
        mr_lines.extend([
            "",
            "## Matrix Shape & Size Highlights (`mul_add_matrix`, aligned, `MAC GiB/s`)",
            "",
            "| Shape & Row Size | " + " | ".join(fname(f) for f in mr_shape_fields) + " |",
            "| --- | " + " | ".join("---:" for _ in mr_shape_fields) + " |",
            *[f"| {lbl} | " + " | ".join(_pair_opt(c, mr_shape_digs) for c in cs) + " |" for lbl, cs in mr_shape_rows],
        ])
    mr_lines.extend(["", audit_footer, ""])
    pages["benchmarks/multi-row.md"] = "\n".join(mr_lines)

    # Page 5: benchmarks/transforms.md
    dot_sizes = [64, 4096, 65536]
    dot_rows = []
    for f in field_order:
        cs = [_ops_cid_first(f"{f}/dot_product/unprepared/{s}x1x1/aligned", f"{f}/dot_product/unprepared/{s}x1x2/aligned") for s in dot_sizes]
        if any(c is not None for c in cs):
            dot_rows.append((f, cs))
    dot_digs = _pair_digits_opt([c for _, cs in dot_rows for c in cs])

    dit_sizes = [16, 32, 64, 4096]
    dit_fields = sorted({e["field"] for e in inventories["operations"] if "butterfly_dit_stage" in e["operation"]})
    dit_rows = []
    for f in dit_fields:
        for mode_lbl, op_name, prep in (("unprepared", "butterfly_dit_stage", "unprepared"), ("prepared", "butterfly_dit_stage_with", "prepared")):
            cs = [_ops_cid_first(f"{f}/{op_name}/{prep}/{s}x16x8/aligned") for s in dit_sizes]
            if any(c is not None for c in cs):
                dit_rows.append((f, mode_lbl, cs))
    dit_digs = _pair_digits_opt([c for _, _, cs in dit_rows for c in cs])

    # Notable extra DIT fields from the full field sweep (e.g. Mersenne31, GF(65537), GF(0xfff00001)).
    extra_dit_priority = ["m31", "gf65537", "gfff00001-128", "gfu32max", "gfmaxp", "gf2p8-aes", "gf2p16-rijndael"]
    dit_surf_prep = {
        e["field"]: c
        for c, e in surf_inv.items()
        if not e.get("control") and _surf_op(e) == "butterfly-dit-stage-prepared"
    }
    extra_dit_cases = [(f, dit_surf_prep[f]) for f in extra_dit_priority if f in dit_surf_prep]
    extra_dit_digs = _surf_digits([c for _, c in extra_dit_cases])

    # Strictly additive butterflies (exclude DIT stages!).
    add_bf_ops = [
        ("butterfly-forward", "Forward"),
        ("butterfly-forward-prepared", "Forward (prep)"),
        ("butterfly-inverse", "Inverse"),
        ("butterfly-inverse-prepared", "Inverse (prep)"),
    ]
    add_bf_by_field: dict[str, dict[str, str]] = {}
    for c, e in surf_inv.items():
        if e.get("control"):
            continue
        sop = _surf_op(e)
        if sop in {k for k, _ in add_bf_ops}:
            add_bf_by_field.setdefault(e["field"], {})[sop] = c
    add_bf_digs = _surf_digits([c for m in add_bf_by_field.values() for c in m.values()])

    surf_horner = sorted(c for c, e in surf_inv.items() if "horner" in _surf_op(e) and not e.get("control"))
    horner_digs = _surf_digits(surf_horner)

    tr_lines = [
        "# Dot Products, Butterflies & Horner",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Throughput in `GiB/s` (higher is better).",
        "",
        "![Dot Product 4 KiB](charts/dot-product.svg)",
        "",
        "## Vector Dot Products (aligned, unprepared, `1×L`, `GiB/s`)",
        "",
        *(
            ["*(No dot-product entries in inventory.)*"]
            if not dot_rows
            else [
                "| Field | " + " | ".join(fmt_bytes(s) for s in dot_sizes) + " |",
                "| --- | " + " | ".join("---:" for _ in dot_sizes) + " |",
                *[f"| {fname(f)} | " + " | ".join(_pair_opt(c, dot_digs) for c in cs) + " |" for f, cs in dot_rows],
            ]
        ),
    ]
    if dit_rows:
        tr_lines.extend([
            "",
            "## Multiplicative DIT Butterfly Stages (`16×8` blocks, `2×half×blocks×L`, `GiB/s`)",
            "",
            "| Field | Mode | " + " | ".join(fmt_bytes(s) for s in dit_sizes) + " |",
            "| --- | --- | " + " | ".join("---:" for _ in dit_sizes) + " |",
            *[f"| {fname(f)} | {mode} | " + " | ".join(_pair_opt(c, dit_digs) for c in cs) + " |" for f, mode, cs in dit_rows],
        ])
    if extra_dit_cases:
        tr_lines.extend([
            "",
            "### Selected Additional NTT/DIT Fields (prepared, `GiB/s`)",
            "",
            "Highlights from the 33-field DIT sweep (`audit/surfaces-4.5.1.json` holds the rest, including `GF(0xfff00001)`):",
            "",
            "| Field | Total Stage Size | fgf (GiB/s) |",
            "| --- | ---: | ---: |",
            *[
                f"| {surf_aliases.get(f, f)} | {fmt_bytes(int(surf_inv[c]['bytes']))} | {_surf_pair_dig(c, extra_dit_digs)} |"
                for f, c in extra_dit_cases
            ],
        ])
    if add_bf_by_field:
        tr_lines.extend([
            "",
            "## Additive Butterflies (`2×L`, `GiB/s`)",
            "",
            "| Field | " + " | ".join(lbl for _, lbl in add_bf_ops) + " |",
            "| --- | " + " | ".join("---:" for _ in add_bf_ops) + " |",
            *[
                f"| {surf_aliases.get(f, f)} | "
                + " | ".join(_surf_pair_dig(add_bf_by_field[f].get(op), add_bf_digs) for op, _ in add_bf_ops)
                + " |"
                for f in sorted(add_bf_by_field)
            ],
        ])
    if surf_horner:
        tr_lines.extend([
            "",
            "## Horner Evaluation (`1×L`, `GiB/s`)",
            "",
            "| Field | Points | fgf (GiB/s) |",
            "| --- | ---: | ---: |",
            *[
                f"| {surf_aliases.get(surf_inv[c]['field'], surf_inv[c]['field'])} | {fmt_bytes(int(surf_inv[c]['bytes']))} | {_surf_pair_dig(c, horner_digs)} |"
                for c in surf_horner
            ],
        ])
    tr_lines.extend(["", audit_footer, ""])
    pages["benchmarks/transforms.md"] = "\n".join(tr_lines)

    # Page 6: benchmarks/bits.md
    bits_scale_sizes = [16, 64, 128, 256, 512, 4096, 65536]
    bits_scale_rows = []
    for s in bits_scale_sizes:
        cx = _ops_cid_first(f"gf2-bits/xor_assign/unprepared/{s}x1x1/aligned")
        cd = _ops_cid_first(f"gf2-bits/dot_product/unprepared/{s}x1x2/aligned", f"gf2-bits/dot_product/unprepared/{s}x1x1/aligned")
        if cx or cd:
            bits_scale_rows.append((s, cx, cd))
    bits_scale_digs = _pair_digits_opt([c for _, cx, cd in bits_scale_rows for c in (cx, cd)])

    bits_op_specs = [
        ("`xor_assign`", "xor_assign", "unprepared", "1x1"),
        ("`and_assign`", "and_assign", "unprepared", "1x1"),
        ("`and_into`", "and_into", "unprepared", "1x2"),
        ("`andnot_assign`", "andnot_assign", "unprepared", "1x1"),
        ("`xor_range`", "xor_range", "unprepared", "1x1"),
        ("`xor_range` (prep)", "xor_range", "prepared", "1x1"),
        ("`clear_range`", "clear_range", "unprepared", "1x1"),
        ("`set_range`", "set_range", "unprepared", "1x1"),
        ("`weight`", "weight", "unprepared", "1x1"),
        ("`xor_gather` (3/8 active)", "xor_gather", "unprepared", "1x8"),
    ]
    bits_op_rows = []
    for lbl, op, prep, rs in bits_op_specs:
        c4 = _ops_cid_first(f"gf2-bits/{op}/{prep}/4096x{rs}/aligned")
        c64 = _ops_cid_first(f"gf2-bits/{op}/{prep}/65536x{rs}/aligned")
        if c4 or c64:
            bits_op_rows.append((lbl, c4, c64))
    bits_op_digs = _pair_digits_opt([c for _, c4, c64 in bits_op_rows for c in (c4, c64)])

    bits_lines = [
        "# Packed `GF(2)` Bits",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Whole-buffer ops count `1×L`; `xor_gather` counts the 3 active sources selected by bitmask `0x15` (`3×L`); range ops count `ceil((hi − lo) / 8)`.",
        "",
        "![Packed GF(2) XOR](charts/bits-xor.svg)",
    ]
    if bits_scale_rows:
        bits_lines.extend([
            "",
            "## Scaling by Buffer Size (aligned, `GiB/s`)",
            "",
            "| Buffer | `xor_assign` | `dot_product` |",
            "| ---: | ---: | ---: |",
            *[f"| {fmt_bytes(s)} | {_pair_opt(cx, bits_scale_digs)} | {_pair_opt(cd, bits_scale_digs)} |" for s, cx, cd in bits_scale_rows],
        ])
    if bits_op_rows:
        bits_lines.extend([
            "",
            "## Bitwise, Range, Weight & Gather (aligned, `GiB/s`)",
            "",
            "| Operation | 4 KiB | 64 KiB |",
            "| --- | ---: | ---: |",
            *[f"| {lbl} | {_pair_opt(c4, bits_op_digs)} | {_pair_opt(c64, bits_op_digs)} |" for lbl, c4, c64 in bits_op_rows],
        ])
    bits_lines.extend(["", audit_footer, ""])
    pages["benchmarks/bits.md"] = "\n".join(bits_lines)

    # Page 7: benchmarks/scalar-and-setup.md
    scalar_ops = ["add", "sub", "mul", "square", "inv", "div"]
    scalar_cases: dict[str, dict[str, str]] = {}
    coeff_setup: dict[str, dict[str, str]] = {}
    other_setup: list[str] = []
    for c, e in surf_inv.items():
        if e.get("control"):
            continue
        sc = e.get("scope", "")
        sop = _surf_op(e)
        if sc == "scalar" or (c.startswith("scalar/") and sc == "steady"):
            if sop in scalar_ops:
                scalar_cases.setdefault(e["field"], {})[sop] = c
        elif sc == "setup":
            if sop in ("coeff preparation", "coeff vector preparation", "coefficient matrix preparation", "coeffvec-refill", "coeffmatrix-refill"):
                coeff_setup.setdefault(e["field"], {})[sop] = c
            else:
                other_setup.append(c)

    scalar_priority = [
        "gf2p8-aes", "gf2p8-rs", "gf2p16-rijndael", "gf2p16-fanpaar",
        "gf2p32-rijndael", "gf2p64-rijndael",
        "m31", "goldilocks", "qm31",
        "gf101", "gf65537", "gf1e9p7", "gfu32max", "gfmaxp",
        "gf49", "goldilocks-squared",
    ]
    nonempty_scalar = [f for f in scalar_cases if any(o in scalar_cases[f] for o in scalar_ops)]
    if len(nonempty_scalar) <= 18:
        scalar_order = [f for f in scalar_priority if f in nonempty_scalar] + sorted(f for f in nonempty_scalar if f not in scalar_priority)
    else:
        scalar_order = [f for f in scalar_priority if f in nonempty_scalar]
    scalar_digs = _surf_digits([scalar_cases[f].get(o) for f in scalar_order for o in scalar_ops])

    setup_cols = [
        ("coeff preparation", "Coeff"),
        ("coeff vector preparation", "CoeffVec"),
        ("coefficient matrix preparation", "CoeffMatrix"),
        ("coeffvec-refill", "Vec Refill"),
        ("coeffmatrix-refill", "Matrix Refill"),
    ]
    setup_field_order = [f for f in ("gf2p8-aes", "gf2p8-rs", "gf2p16-rijndael", "gf2p16-fanpaar", "m31", "gfmaxp", "gf49") if f in coeff_setup]
    setup_field_order += sorted(f for f in coeff_setup if f not in setup_field_order)
    setup_digs = _surf_digits([coeff_setup[f].get(op) for f in setup_field_order for op, _ in setup_cols])
    other_setup_sorted = sorted(other_setup)
    other_setup_digs = _surf_digits(other_setup_sorted)

    s_lines = [
        "# Scalar Arithmetic, Setup & Maps",
        "",
        "Native-tier results (**Willow Cove `v4x` / Golden Cove `v3_gfni_crypto`**). Latency in `ns/op` (lower is better).",
        "",
        "## Scalar Field Arithmetic (`ns/op`)",
        "",
        "| Field | " + " | ".join(f"`{o}`" for o in scalar_ops) + " |",
        "| --- | " + " | ".join("---:" for _ in scalar_ops) + " |",
        *[
            f"| {surf_aliases.get(fslug, fslug)} | "
            + " | ".join(_surf_pair_dig(scalar_cases[fslug].get(o), scalar_digs) for o in scalar_ops)
            + " |"
            for fslug in scalar_order
        ],
    ]
    if setup_field_order:
        s_lines.extend([
            "",
            "## Coefficient & Table Preparation (`ns/op`)",
            "",
            "| Field | " + " | ".join(lbl for _, lbl in setup_cols) + " |",
            "| --- | " + " | ".join("---:" for _ in setup_cols) + " |",
            *[
                f"| {surf_aliases.get(fslug, fslug)} | "
                + " | ".join(_surf_pair_dig(coeff_setup[fslug].get(op), setup_digs) for op, _ in setup_cols)
                + " |"
                for fslug in setup_field_order
            ],
        ])
    if other_setup_sorted:
        s_lines.extend([
            "",
            "## Isomorphism & Map Construction (`ns/op`)",
            "",
            "| Target | Operation | Latency (ns/op) |",
            "| --- | --- | ---: |",
            *[
                f"| {surf_aliases.get(surf_inv[c]['field'], surf_inv[c]['field'])} | `{_surf_op(surf_inv[c])}` | {_surf_pair_dig(c, other_setup_digs)} |"
                for c in other_setup_sorted
            ],
        ])
    s_lines.extend(["", audit_footer, ""])
    pages["benchmarks/scalar-and-setup.md"] = "\n".join(s_lines)

    # Page 8: benchmarks/tiers.md
    tier_hdr = "| Field | " + " | ".join(f"`{t}`" for t in all_tiers) + " |"
    tier_sep = "| --- | " + " | ".join("---:" for _ in all_tiers) + " |"
    tier_fields_8 = ["gf8-aes", "gf8-rs", "gf16-rijndael", "fanpaar16", "m31", "goldilocks", "qm31", "residue-1000000007"]

    def _tier_subtable(items: list[tuple[str, str]]) -> list[str]:
        present = [(lbl, cid) for lbl, cid in items if cid in tiers_audit["cells"] or cid in ops_inv]
        present = [(lbl, cid) for lbl, cid in present if any(ops_cell(h, cid, t)[0] is not None for h in host_order for t in all_tiers)]
        if not present:
            return ["*(No matching cells in tier dataset.)*"]
        out = [tier_hdr, tier_sep]
        for lbl, cid in present:
            vals = [ops_cell(h, cid, t)[0] for h in host_order for t in all_tiers]
            digs = table_digits(vals)
            out.append(f"| {lbl} | " + " | ".join(pair_cell(cid, digs, t, t) for t in all_tiers) + " |")
        return out

    t_lines = [
        "# Matched-Tier ISA Scaling",
        "",
        "Same-binary comparison across x86-64 SIMD tiers (**Willow Cove / Golden Cove** per cell; `v4x` is Willow Cove only).",
        "",
        "- `v4x`: AVX-512 + GFNI/VPCLMULQDQ (Willow Cove)",
        "- `v3_gfni_crypto`: AVX2 + GFNI/VPCLMULQDQ",
        "- `v3`: AVX2",
        "- `v2`: SSE4.2 / SSSE3",
        "- `scalar`: portable fallback",
        "",
        "![ISA Tier Ladder](charts/tiers.svg)",
        "",
        "## `mul_add` (4 KiB, aligned, unprepared, `GiB/s`)",
        "",
        *_tier_subtable([(fname(f), f"{f}/mul_add/unprepared/4096x1x1/aligned") for f in tier_fields_8]),
        "",
        "## `mul_add_matrix` (8×8, 4 KiB, aligned, prepared, `MAC GiB/s`)",
        "",
        *_tier_subtable([(fname(f), f"{f}/mul_add_matrix/prepared/4096x8x8/aligned") for f in tier_fields_8]),
        "",
        "## `dot_product` (4 KiB, aligned, `GiB/s`)",
        "",
        *_tier_subtable(
            [(fname(f), f"{f}/dot_product/unprepared/4096x1x1/aligned") for f in tier_fields_8]
            + [(fname("gf2-bits"), "gf2-bits/dot_product/unprepared/4096x1x2/aligned")]
        ),
        "",
        "## Packed `GF(2)` Bits, DIT Butterfly & Inversion (4 KiB, aligned, `GiB/s`)",
        "",
        *_tier_subtable([
            ("GF(2) `xor_assign`", "gf2-bits/xor_assign/unprepared/4096x1x1/aligned"),
            ("GF(2) `weight`", "gf2-bits/weight/unprepared/4096x1x1/aligned"),
            ("GF(2) `xor_gather` (3/8)", "gf2-bits/xor_gather/unprepared/4096x1x8/aligned"),
            ("GF(10^9 + 7) DIT (prep)", "residue-1000000007/butterfly_dit_stage_with/prepared/4096x16x8/aligned"),
            ("Goldilocks DIT (prep)", "goldilocks/butterfly_dit_stage_with/prepared/4096x16x8/aligned"),
            ("QuadMersenne31 DIT (prep)", "qm31/butterfly_dit_stage_with/prepared/4096x16x8/aligned"),
            ("GF(2^8) AES `inv_into`", "gf8-aes/inv_into/unprepared/4096x1x1/aligned"),
            ("Mersenne31 `inv_into`", "m31/inv_into/unprepared/4096x1x1/aligned"),
        ]),
        "",
        "> All 120 tier-comparison cells (including `add_assign`, `mul_into`, `mul_assign`, `scatter`, `gather`, and `64 B`/`2 KiB`/`64 KiB` sweeps) are in `benchmarks/audit/tiers-4.5.1.json`.",
        "",
    ]
    pages["benchmarks/tiers.md"] = "\n".join(t_lines)

    # Page 9: benchmarks/competitors.md
    c_lines = [
        "# Competitors",
        "",
        "All numbers come from **same-process comparisons** on identical buffers.",
        "Within each host, the fastest implementation is **bolded** when it leads the runner-up by >5%, neither of the top two is flagged `†`, and the self-control check stays within ±3%.",
        "",
        "## GF(2^8) (`0x11D`): vs Intel ISA-L & `klauspost/reedsolomon` (`Source GiB/s`)",
        "",
        "![GF8 Competitors](charts/competitors-gf8.svg)",
        "",
        "| Operation | Row | Sources | Outputs | fgf | ISA-L | klauspost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    g8_ctrl = {h: gf8_ctrl_ok(h) for h in host_order}
    g8_sample = next((comp_audit["hosts"][h]["gf8"]["rows"] for h in host_order if comp_audit["hosts"].get(h, {}).get("gf8")), {})
    gf8_op_order = {
        "dst = c * src": 0,
        "mul_into": 0,
        "dst ^= c * src": 1,
        "mul_add": 1,
        "dst = sum(c[i] * src[i])": 2,
        "systematic encode": 3,
    }
    g8_keys = sorted(
        g8_sample.keys(),
        key=lambda k: (gf8_op_order.get(g8_sample[k]["op"], 9), g8_sample[k]["op"], g8_sample[k]["sources"], g8_sample[k]["rows"], g8_sample[k]["row_len"]),
    )
    for k in g8_keys:
        arm_d = {h: comp_audit["hosts"][h]["gf8"]["rows"][k]["arms"] for h in host_order if comp_audit["hosts"].get(h, {}).get("gf8")}
        b = g8_sample[k]
        cols = comp_row(
            arm_d, ["fgf", "ISA-L", "klauspost"], b["row_len"] * b["sources"], False, g8_ctrl,
            unstable_ctx=("GF(2^8) 0x11D", b["op"], f"{fmt_bytes(b['row_len'])} {b['sources']}→{b['rows']}"),
        )
        c_lines.append(f"| `{b['op']}` | {fmt_bytes(b['row_len'])} | {b['sources']} | {b['rows']} | " + " | ".join(cols) + " |")

    c_lines.extend([
        "",
        "## GF(2^16): vs GF-Complete, `reed-solomon-erasure`, `reed-solomon-simd` & Leopard-RS 1.x",
        "",
        "![GF16 Competitors](charts/competitors-gf16.svg)",
        "",
        "### Key Workloads (`fixed` coefficients, `Source GiB/s`)",
        "",
        "| Operation | Row | Sources | Outputs | fgf | GF-Complete | reed-solomon-erasure | reed-solomon-simd | Leopard-RS 1.x |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    gf16_arms = ["fgf", "GF-Complete", "reed-solomon-erasure", "reed-solomon-simd", "Leopard-RS 1.x"]
    gf16_highlights = [
        ("mul_add", 1, 1, 4096),
        ("mul_add", 1, 1, 65536),
        ("mul_add", 1, 1, 1048576),
        ("mul_into", 1, 1, 4096),
        ("mul_into", 1, 1, 65536),
        ("mul_into", 1, 1, 1048576),
        ("mul_assign", 1, 1, 4096),
        ("mul_assign", 1, 1, 65536),
        ("mul_assign", 1, 1, 1048576),
        ("mul_add_gather_with", 16, 1, 4096),
        ("mul_add_gather_with", 16, 1, 65536),
        ("mul_into_gather_with", 16, 1, 4096),
        ("mul_into_gather_with", 16, 1, 65536),
        ("mul_add_matrix_with", 10, 2, 4096),
        ("mul_add_matrix_with", 10, 2, 65536),
        ("mul_add_matrix_with", 10, 4, 4096),
        ("mul_add_matrix_with", 10, 4, 65536),
        ("mul_add_matrix_with", 10, 6, 4096),
        ("mul_add_matrix_with", 10, 6, 65536),
    ]
    g16_sample = next((comp_audit["hosts"][h]["gf16"]["rows"] for h in host_order if comp_audit["hosts"].get(h, {}).get("gf16")), {})
    g16_keys: list[str] = []
    for spec in gf16_highlights:
        mk = next(
            (k for k, v in g16_sample.items() if v["schedule"] == "fixed" and (v["op"], v["sources"], v["rows"], v["row_len"]) == spec),
            None,
        )
        if mk is not None:
            g16_keys.append(mk)
    if not g16_keys:
        g16_keys = sorted(
            (k for k, v in g16_sample.items() if v["schedule"] == "fixed"),
            key=lambda k: (g16_sample[k]["op"], g16_sample[k]["sources"], g16_sample[k]["rows"], g16_sample[k]["row_len"]),
        )
    for k in g16_keys:
        arm_d = {
            h: normalize_comp_arms(comp_audit["hosts"][h]["gf16"]["rows"][k]["arms"])
            for h in host_order
            if comp_audit["hosts"].get(h, {}).get("gf16")
        }
        b = g16_sample[k]
        cols = comp_row(
            arm_d, gf16_arms, b["row_len"] * b["sources"], False, {h: gf16_ctrl_ok(h, k) for h in host_order},
            unstable_ctx=("GF(2^16)", b["op"], f"{fmt_bytes(b['row_len'])} {b['sources']}→{b['rows']}"),
        )
        c_lines.append(f"| `{b['op']}` | {fmt_bytes(b['row_len'])} | {b['sources']} | {b['rows']} | " + " | ".join(cols) + " |")
    c_lines.extend([
        "",
        "> All 58 `fixed` and `cycling16` geometries (`64 B` to `8 MiB`) are stored in `benchmarks/audit/competitors-4.5.1.json`.",
        "",
    ])

    # GF(2^16) Presentations Overview (compact pivot, excluding zero-byte latency, isomorphism_convert_*, and self-control arm).
    pres_groups: dict[tuple[str, str, int, int, int], dict[str, dict[str, list[str]]]] = {}
    for h in host_order:
        gp = (comp_audit["hosts"].get(h) or {}).get("gf16_presentations")
        if not gp:
            continue
        for rec in gp.get("cases", {}).values():
            m = rec["meta"]
            total_b = int(m["bytes"])
            op_name = str(m["operation"])
            if total_b <= 0 or op_name.startswith("isomorphism_convert_"):
                continue
            raw_arm = str(m["arm"])
            if raw_arm in EXCLUDED_COMP_ARMS:
                continue
            arm = COMP_ARM_ALIASES.get(raw_arm, raw_arm)
            srcs = max(1, int(m["sources"]))
            dsts = max(1, int(m["destinations"]))
            row_b = total_b // (srcs * dsts)
            gkey = (str(m["field"]), op_name, row_b, srcs, dsts)
            pres_groups.setdefault(gkey, {}).setdefault(h, {})[arm] = rec["ns"]

    if pres_groups:
        pres_field_order = [
            ("gf16-rijndael16", "GF(2^16) Rijndael (SIMD)"),
            ("gf16-fanpaar16", "GF(2^16) Fan-Paar (SIMD)"),
            ("gf16-cantor-base", "GF(2^16) Cantor base"),
            ("gf16-normal-base", "GF(2^16) Normal base"),
            ("gf16-rs-quad", "GF(2^16) RS quadratic"),
            ("gf16-flat-0x1002d", "GF(2^16) Flat 0x1002D (fallback)"),
            ("gf16-flat-0x1100b", "GF(2^16) Flat 0x1100B (fallback)"),
        ]
        known_pfields = {k for k, _ in pres_field_order}
        present_pfields = sorted({k[0] for k in pres_groups})
        active_pfields = [(k, lbl) for k, lbl in pres_field_order if k in present_pfields]
        active_pfields += [(k, k) for k in present_pfields if k not in known_pfields]

        pres_col_specs = [
            ("mul_add", 65536, 1, 1, "`mul_add` (64 KiB)"),
            ("mul_into", 65536, 1, 1, "`mul_into` (64 KiB)"),
            ("mul_assign", 65536, 1, 1, "`mul_assign` (64 KiB)"),
            ("mul_add_gather_with", 4096, 16, 1, "gather 16→1 (4 KiB)"),
            ("mul_add_matrix_with", 4096, 10, 4, "matrix 10→4 (4 KiB)"),
        ]

        def _find_pres_group(pfield: str, op: str, row_b: int, srcs: int, dsts: int) -> tuple[str, str, int, int, int] | None:
            exact = (pfield, op, row_b, srcs, dsts)
            if exact in pres_groups:
                return exact
            for gk in sorted(pres_groups):
                if gk[0] == pfield and gk[1] == op and gk[3] == srcs and gk[4] == dsts:
                    return gk
            return None

        active_cols = [
            spec for spec in pres_col_specs
            if any(_find_pres_group(pf, spec[0], spec[1], spec[2], spec[3]) is not None for pf, _ in active_pfields)
        ]

        if active_cols:
            pres_run_counts = [
                campaign["hosts"][h].get("gf16_presentations_runs", campaign["hosts"][h].get("runs", 5))
                for h in host_order
                if h in campaign.get("hosts", {})
            ]
            if pres_run_counts and len(set(pres_run_counts)) == 1:
                run_note = f"Medians of {pres_run_counts[0]} independent runs per host."
            elif pres_run_counts:
                detail = ", ".join(
                    f"{hosts_doc['hosts'][h]['label']} {campaign['hosts'][h].get('gf16_presentations_runs', campaign['hosts'][h].get('runs', 5))}×"
                    for h in host_order if h in campaign.get("hosts", {})
                )
                run_note = f"Medians of {min(pres_run_counts)}–{max(pres_run_counts)} independent runs per host ({detail})."
            else:
                run_note = ""

            # Gather values >= 0.01 for clean significant-digit rounding (avoid tiny fallback values bloating digits).
            pres_vals: list[float | None] = []
            ref_arms = ["Leopard-RS 1.x", "reed-solomon-simd", "GF-Complete"]
            ref_order = ["gf16-rijndael16"] + [pf for pf, _ in active_pfields if pf != "gf16-rijndael16"]

            def _pres_cell_vals(gkey: tuple[str, str, int, int, int] | None, arm: str) -> dict[str, tuple[float | None, bool]]:
                out: dict[str, tuple[float | None, bool]] = {}
                for h in host_order:
                    if gkey is None:
                        out[h] = (None, False)
                    else:
                        work_b = gkey[2] * gkey[3]
                        out[h] = _comp_arm_med(pres_groups[gkey], h, arm, work_b)
                return out

            def _ref_cell_vals(arm: str, op: str, row_b: int, srcs: int, dsts: int) -> dict[str, tuple[float | None, bool]]:
                for pf in ref_order:
                    gk = _find_pres_group(pf, op, row_b, srcs, dsts)
                    if gk is not None and any(arm in pres_groups[gk].get(h, {}) for h in host_order):
                        return _pres_cell_vals(gk, arm)
                return {h: (None, False) for h in host_order}

            pres_matrix: list[tuple[str, list[dict[str, tuple[float | None, bool]]]]] = []
            for pf, lbl in active_pfields:
                row_vals = [_pres_cell_vals(_find_pres_group(pf, op, rb, sc, ds), "fgf") for op, rb, sc, ds, _ in active_cols]
                pres_matrix.append((lbl, row_vals))
                for rv in row_vals:
                    for v, _ in rv.values():
                        if v is not None and v >= 0.01:
                            pres_vals.append(v)

            ref_matrix: list[tuple[str, list[dict[str, tuple[float | None, bool]]]]] = []
            for arm in ref_arms:
                row_vals = [_ref_cell_vals(arm, op, rb, sc, ds) for op, rb, sc, ds, _ in active_cols]
                if any(v is not None for rv in row_vals for v, _ in rv.values()):
                    ref_matrix.append((f"*Ref: {arm}*", row_vals))
                    for rv in row_vals:
                        for v, _ in rv.values():
                            if v is not None and v >= 0.01:
                                pres_vals.append(v)

            pres_digs = table_digits(pres_vals)

            def _fmt_pres_pair(cv: dict[str, tuple[float | None, bool]]) -> str:
                parts = []
                for h in host_order:
                    v, unstab = cv[h]
                    if v is None:
                        parts.append("-")
                    else:
                        parts.append(f"{fmt_rate_floor(v, pres_digs, floor=0.01)}{'†' if unstab else ''}")
                return " / ".join(parts)

            c_lines.extend([
                "### GF(2^16) Presentations Overview (`Source GiB/s`)",
                "",
                f"`fgf` accelerates `GF(2^16)` via its SIMD tower presentations (Rijndael and Fan-Paar); generic quadratic extensions and flat degree-16 polynomials use portable fallback kernels (`<0.01 GiB/s`, roughly 0.2–1.3 MiB/s). {run_note}".strip(),
                "",
                "| Presentation | " + " | ".join(lbl for _, _, _, _, lbl in active_cols) + " |",
                "| --- | " + " | ".join("---:" for _ in active_cols) + " |",
                *[
                    f"| {lbl} | " + " | ".join(_fmt_pres_pair(rv) for rv in row_vals) + " |"
                    for lbl, row_vals in pres_matrix + ref_matrix
                ],
                "",
                "> Setup latencies (`prepare_*`), `scalar_mul`, and basis-conversion timings are retained in `benchmarks/audit/competitors-4.5.1.json`.",
                "",
            ])

    plonky_banner = next(
        (
            comp_audit["hosts"][h]["prime"]["meta"].get("plonky3", "")
            for h in host_order
            if (comp_audit["hosts"].get(h) or {}).get("prime")
            and comp_audit["hosts"][h]["prime"].get("meta", {}).get("plonky3")
        ),
        "Plonky3",
    )
    m_pver = re.match(r"^(Plonky3\s+\S+?)(?:,|$)", plonky_banner.strip())
    plonky_title = m_pver.group(1) if m_pver else "Plonky3"
    packing_note = ""
    if "packing widths:" in plonky_banner:
        raw_pw = plonky_banner.split("packing widths:", 1)[1].strip()
        raw_pw = raw_pw.replace("m31", "Mersenne31 =").replace("gld", "Goldilocks =").replace("extension", "QuadMersenne31 =")
        packing_note = f" Packing widths: {raw_pw}."

    pr_ctrl = {h: prime_ctrl_ok(h) for h in host_order}
    c_lines.extend([
        f"## Prime & Extension Fields: vs {plonky_title}",
        "",
        f"Built with `-C target-cpu=native`.{packing_note} Bulk rates report `1×64 KiB` (`GiB/s`).",
        "",
        "![Prime Competitors](charts/competitors-prime.svg)",
        "",
        "### Bulk (`GiB/s`)",
        "",
        "| Field | Operation | Row | fgf | Plonky3 |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    pr_sample = next((comp_audit["hosts"][h]["prime"]["rows"] for h in host_order if comp_audit["hosts"].get(h, {}).get("prime")), {})
    pr_rate_keys = sorted(
        (k for k, v in pr_sample.items() if v["kind"] == "rate"),
        key=lambda k: (prime_field_order.get(pr_sample[k]["field"], 9), pr_sample[k]["field"], pr_sample[k]["op"]),
    )
    for k in pr_rate_keys:
        b = pr_sample[k]
        arm_d = {h: comp_audit["hosts"][h]["prime"]["rows"][k]["arms"] for h in host_order if comp_audit["hosts"].get(h, {}).get("prime")}
        cols = comp_row(
            arm_d, ["fgf", "Plonky3"], b["row_len"], False, pr_ctrl,
            unstable_ctx=(b["field"], b["op"], fmt_bytes(b["row_len"])),
        )
        c_lines.append(f"| {b['field']} | `{b['op']}` | {fmt_bytes(b['row_len'])} | " + " | ".join(cols) + " |")
    c_lines.extend([
        "",
        "### Scalar Indexed Multiply-Accumulate Loop (`ns/op`)",
        "",
        "| Field | Workload | fgf | Plonky3 |",
        "| --- | --- | ---: | ---: |",
    ])
    pr_scalar_keys = sorted(
        (k for k, v in pr_sample.items() if v["kind"] == "scalar"),
        key=lambda k: (prime_field_order.get(pr_sample[k]["field"], 9), pr_sample[k]["field"], pr_sample[k]["op"]),
    )
    for k in pr_scalar_keys:
        b = pr_sample[k]
        arm_d = {h: comp_audit["hosts"][h]["prime"]["rows"][k]["arms"] for h in host_order if comp_audit["hosts"].get(h, {}).get("prime")}
        cols = comp_row(
            arm_d, ["fgf", "Plonky3"], None, True, pr_ctrl,
            unstable_ctx=(b["field"], b["op"], "scalar"),
        )
        c_lines.append(f"| {b['field']} | `{b['op']}` | " + " | ".join(cols) + " |")
    pages["benchmarks/competitors.md"] = "\n".join(c_lines) + "\n"

    # --- Build Page 1: BENCHMARKS.md LAST (so unstable_map reflects all rendered pages & charts) ---
    def host_prov_table() -> list[str]:
        rows = [
            "| Microarchitecture | CPU Model | Native SIMD Tier | OS | Rust | Revision |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for hk in host_order:
            hm = hosts_doc["hosts"][hk]
            cm = campaign["hosts"].get(hk, {})
            rustc = cm.get("rustc", "-")
            rows.append(f"| {hm['microarchitecture']} | {hm['cpu']} | `{hm['native_tier']}` | {cm.get('kernel', hm['os'])} | {rustc} | `v{CAMPAIGN_VERSION}` (`{LIBRARY_SHA[:7]}`) |")
        for u in hosts_doc.get("unverified", []):
            rows.append(f"| {u['label']} | {u['cpu']} | `{u['native_tier']}` | - | - | - ({u['note']}) |")
        return rows

    rep_fields = ["gf8-aes", "gf8-rs", "gf16-rijndael", "m31", "goldilocks", "qm31"]
    rep_cids = [f"{f}/{op}/unprepared/4096x1x1/aligned" for f in rep_fields for op in ("mul_add", "mul_into", "dot_product")]
    rep_mat_cids = [f"{f}/mul_add_matrix/prepared/4096x8x8/aligned" for f in rep_fields]
    rep_digs = _pair_digits_opt(rep_cids)
    rep_mat_digs = _pair_digits_opt(rep_mat_cids)

    idx_lines = [
        f"# Benchmarks (`fgf` v{CAMPAIGN_VERSION})",
        "",
        "## How to Read These Results",
        "",
        "- Every numeric cell lists **Willow Cove / Golden Cove** (`-` means unmeasured or unsupported on that CPU).",
        "- Units appear in column headers: higher `GiB/s` is better; lower `ns/op` is better.",
        "- Single-threaded, core-pinned runs with ASLR disabled; medians of 5 independent runs per host (3–5 for the `GF(2^16)` presentation matrix).",
        "- `†` flags measurements whose `(max − min) / median` exceeds 5% (and `0.25 ns`).",
        "",
        "## Headline Highlights (4 KiB, aligned)",
        "",
        "| Field | `mul_add` (GiB/s) | `mul_into` (GiB/s) | `dot_product` (GiB/s) | 8×8 matrix (MAC GiB/s) |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {fname(f)} | {_pair_opt(_ops_cid_first(f'{f}/mul_add/unprepared/4096x1x1/aligned'), rep_digs)} "
            f"| {_pair_opt(_ops_cid_first(f'{f}/mul_into/unprepared/4096x1x1/aligned'), rep_digs)} "
            f"| {_pair_opt(_ops_cid_first(f'{f}/dot_product/unprepared/4096x1x1/aligned'), rep_digs)} "
            f"| {_pair_opt(_ops_cid_first(f'{f}/mul_add_matrix/prepared/4096x8x8/aligned'), rep_mat_digs)} |"
            for f in rep_fields
        ],
        "",
        "## Pages",
        "",
        "| Page | What You Will Find |",
        "| --- | --- |",
        "| [binary.md](benchmarks/binary.md) | `GF(2^8)`–`GF(2^64)` core ops, size scaling, `GF(2^8)` short-row latency chart & inversion |",
        "| [prime.md](benchmarks/prime.md) | Mersenne31, Goldilocks, QuadMersenne31, general prime residues, `GF(7^2)` & inversion |",
        "| [multi-row.md](benchmarks/multi-row.md) | `add_rows`, scatter, gather, and 8×8 matrix kernels across all 16 major fields |",
        "| [transforms.md](benchmarks/transforms.md) | Dot products, DIT stages (incl. NTT primes like `GF(0xfff00001)`), additive butterflies & Horner |",
        "| [bits.md](benchmarks/bits.md) | Packed `GF(2)` XOR scaling, bitwise ops, bit ranges, popcount weight & gather |",
        "| [scalar-and-setup.md](benchmarks/scalar-and-setup.md) | Scalar `FieldElem` ops, coefficient/matrix preparation & isomorphism/map setup |",
        "| [tiers.md](benchmarks/tiers.md) | Same-binary scaling across `v4x`, `v3_gfni_crypto`, `v3`, `v2` & `scalar` |",
        "| [competitors.md](benchmarks/competitors.md) | Same-process comparisons vs ISA-L, klauspost, GF-Complete, reed-solomon-erasure/simd, Leopard-RS 1.x & Plonky3 |",
        "",
        "## Finding Any Exact Number (Full Dataset)",
        "",
        "The Markdown pages and SVGs highlight the main fields and representative sizes. **Every** measured field, buffer size, alignment, and per-run timing is stored as JSON in `benchmarks/audit/` (`fields.json`, `hosts.json`, `campaign-4.5.1.json`, `inventories-4.5.1.json`, `operations-4.5.1.json`, `surfaces-4.5.1.json`, `tiers-4.5.1.json`, `competitors-4.5.1.json`).",
        "",
        "```bash",
        "# Check every measurement mentioning a field or op (e.g. fff00001 or gf8-aes/mul_add):",
        "python3 -c \"",
        "import json, sys",
        "q = sys.argv[1]",
        "inv = json.load(open('benchmarks/audit/inventories-4.5.1.json'))",
        "ops = json.load(open('benchmarks/audit/operations-4.5.1.json'))['hosts']",
        "srf = json.load(open('benchmarks/audit/surfaces-4.5.1.json'))['hosts']",
        "print('ops:', [e['id'] for e in inv['operations'] if q in e['id']])",
        "print('surfaces:', [e['case'] for e in inv['surfaces'] if q in e['case'] or q in e.get('field','')])",
        "\" fff00001",
        "```",
        "",
        "To verify every table and SVG offline against the JSON data, run `python3 benches/publish.py --verify`.",
        "",
        "## Test Machines & Methodology",
        "",
        *host_prov_table(),
        "",
        "- **Throughput accounting:** single-row ops count `1×L`, `add_assign_rows`/scatter count `R×L`, gather counts `K×L`, matrix counts `R×K×L` (`MAC GiB/s`), additive butterflies count `2×L`, DIT stages count `2×half×blocks×L`, packed `GF(2)` `xor_gather` counts the 3 active sources, and bit ranges count `ceil((hi − lo) / 8)`. Erasure-codec competitor tables report `Source GiB/s` (`K×L`).",
        "- **Competitor scope:** `GF(2^8)` compares against Intel ISA-L and `klauspost/reedsolomon`; `GF(2^16)` against GF-Complete, `reed-solomon-erasure`, `reed-solomon-simd`, and Leopard-RS 1.x; prime/extension fields against Plonky3. Additional libraries are not included in this release.",
        "",
        "## Measurements with >5% Spread (`†`)",
        "",
        *(
            ["*(None.)*"]
            if not unstable_map
            else [
                f"{len(unstable_map)} displayed measurements exceeded the 5% (`>0.25 ns`) run-to-run spread screen:",
                "",
                "| Host | Variant / Arm | Field | Operation | Geometry | Spread |",
                "| --- | --- | --- | --- | --- | --- |",
                *[f"| {h} | `{t}` | {f} | `{o}` | {g} | {r} |" for (h, t, f, o, g), r in sorted(unstable_map.items())[:25]],
                *([] if len(unstable_map) <= 25 else ["", f"*({len(unstable_map) - 25} more flagged entries are retained in `benchmarks/audit/`.)*"]),
            ]
        ),
    ]
    pages["BENCHMARKS.md"] = "\n".join(idx_lines) + "\n"

    return {**pages, **charts}


def verify_all(root: Path) -> None:
    # Check for stray/obsolete files under benchmarks/.
    bdir = root / "benchmarks"
    if not bdir.exists():
        fail("missing benchmarks/ directory")
    for entry in sorted(bdir.iterdir()):
        if entry.name not in ALLOWED_BENCHMARK_TOP:
            fail(f"obsolete or unexpected file under benchmarks/: {entry.name}")
    for rel in AUDIT_FILES:
        check_privacy((root / rel).read_text(encoding="utf-8"), rel)
    rendered = render_all(root)
    for rel, expected in rendered.items():
        check_privacy(expected, rel)
        actual_path = root / rel
        if not actual_path.exists():
            fail(f"missing generated file: {rel}")
        actual = actual_path.read_text(encoding="utf-8")
        if actual != expected:
            fail(f"generated file differs from audit data: {rel}")
    # Check no stray audit files or charts.
    expected_audit = {Path(a).name for a in AUDIT_FILES}
    for p in sorted((bdir / "audit").iterdir()):
        if p.name not in expected_audit:
            fail(f"unexpected audit file under benchmarks/audit/: {p.name}")
    expected_charts = {Path(c).name for c in MANAGED_CHARTS}
    for p in sorted((bdir / "charts").iterdir()):
        if p.name not in expected_charts:
            fail(f"unexpected chart under benchmarks/charts/: {p.name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ingest", action="store_true")
    ap.add_argument("--records", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.ingest:
            if args.records is None:
                fail("--ingest requires --records PATH")
            ingest_records(args.records.resolve(), args.output.resolve())
        elif args.verify:
            verify_all(args.output.resolve())
        else:
            rendered = render_all(args.output.resolve())
            for rel, text in rendered.items():
                check_privacy(text, rel)
                dest = args.output.resolve() / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8", newline="\n")
    except PublishError as exc:
        print(f"publish: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
