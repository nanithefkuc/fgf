#!/usr/bin/env python3
"""Publish the scoped #220 public-API measurements, or verify their rendering."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks/gf8-short-rows.json"
MARKDOWN = ROOT / "benchmarks/gf8-short-rows.md"
CHART = ROOT / "benchmarks/charts/gf8-short-rows.svg"


def summaries(record):
    cells = record["cells"]
    assert len(cells) == len(set(cells))
    outputs = [record["checks"][arm]["outputs"] for arm in ("before", "after", "gfni")]
    assert outputs[0] == outputs[1] == outputs[2]
    assert set(outputs[0]) == set(cells)
    for path, expected in (record["candidate_sha256"] | record["harness_sha256"]).items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    per_run = {}
    for arm in ("before", "after", "gfni"):
        per_run[arm] = []
        tier = "v3_gfni_crypto" if arm == "gfni" else "v4x"
        for run in range(record["pairs"]):
            strata = [entry for entry in record["runs"] if entry["arm"] == arm and entry["run"] == run]
            assert sorted(entry["stratum"] for entry in strata) == list(range(len(record["placements"])))
            for entry in strata:
                assert entry["backend"] == tier
                assert set(entry["field_backends"].values()) == {tier}
                assert set(entry["ns"]) == set(cells)
                assert all(value > 0 for value in entry["ns"].values())
            per_run[arm].append({cell: median(entry["ns"][cell] for entry in strata) for cell in cells})
    return {
        cell: {
            **{arm: median(run[cell] for run in per_run[arm]) for arm in per_run},
            "ratio": median(after[cell] / before[cell] for before, after in zip(per_run["before"], per_run["after"])),
        }
        for cell in cells
    }


def markdown(record, rows):
    host = record["host"]
    lines = [
        "# GF(2^8) short-row AXPY",
        "",
        "## Provenance",
        "",
        "| Microarchitecture | CPU | Native tier | OS | Rust | Base revision |",
        "| --- | --- | --- | --- | --- | --- |",
        f'| {host["microarchitecture"]} | {host["cpu"]} | v4x | {host["os"]} | {host["rust"]} | `{record["base_revision"]}` |',
        "",
        "Candidate: the short-row dispatch fix in this change. Source hashes, binary hashes,",
        "harness hashes, oracle outputs, placements, controls, and all process samples are",
        "retained in the [audit record](gf8-short-rows.json).",
        "",
        "## Public API measurements",
        "",
        "Operation: `ops::mul_add` or `ops::mul_add_with`, except the final unchanged",
        "`ops::bits::xor_assign` control. Native-tier arms both resolve v4x; the GFNI",
        "reference runs the candidate binary with `SIMD_BACKEND=v3_gfni_crypto`.",
        "Lower latency is better. Negative change means lower latency. Change is the",
        "median paired-run ratio, not a ratio of the displayed session medians.",
        "",
        "![Short-row latency comparison](charts/gf8-short-rows.svg)",
        "",
        "| Field | Row bytes | Preparation | Offset mod 64 | Before (ns/op) | After (ns/op) | GFNI reference (ns/op) | Paired change (%) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell, values in rows.items():
        field, _, prep, geometry, alignment = cell.split("/")
        length = geometry.split("x")[0]
        offset = "0" if alignment == "aligned" else alignment.removeprefix("offset")
        lines.append(f'| {field} | {length} | {prep} | {offset} | {values["before"]:.3f} | {values["after"]:.3f} | {values["gfni"]:.3f} | {(values["ratio"] - 1) * 100:+.1f} |')
    lines += [
        "",
        "## Measurement details and limits",
        "",
        "- Same-session, alternating before/after process order; native execution under an exclusive benchmark CPU lock on one pinned core; ASLR disabled with `setarch -R`.",
        f'- {record["pairs"]} paired runs, each with {len(record["placements"])} destination/source page-placement strata; one round per cell and process. Session values are medians of per-run placement medians; observed spreads remain in the audit record.',
        "- Existing operations-harness sampler: warmed inputs, adaptive inner batches, and sample medians. Allocation and coefficient preparation stay outside timing. Nontrivial coefficients are generated independently for each cell, so different geometries are not a coefficient-controlled crossover experiment.",
        "- Both arms and the GFNI reference match the independent oracle for every selected cell. Each timed process brackets its cells with the unchanged byte-XOR control; the selection also includes an unchanged public bit-XOR cell.",
        "- The conservative cutoff covers misaligned rows but can give up AVX-512 gains on aligned rows below it. Those cases are retained, not excluded.",
        "- Diagnostic evidence only: no calibrated confidence bound, universal non-regression claim, competitor comparison, or downstream interpolation/encoding timing. Other microarchitectures were not measured. Existing competitor measurements are linked from the benchmark index.",
        "",
        "## Reproduction",
        "",
        "Build the base revision in a separate checkout and this candidate with the same",
        "`Cargo.toml`, `Cargo.lock`, and `benches/` snapshot from this change. Use separate",
        "`CARGO_TARGET_DIR` directories for the two checkouts to avoid stale artifact reuse.",
        "In each:",
        "",
        "```sh",
        "RUSTFLAGS='-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6' \\",
        "  cargo bench --features simd512 --bench operations --no-run",
        "```",
        "",
        "Write the audit record's `cells` array as a newline-delimited selection file.",
        "With the exclusive benchmark lock held, invoke each operations binary as follows:",
        "",
        "```sh",
        'SIMD_BACKEND=v4x taskset -c "$ETALE_CORE" setarch "$(uname -m)" -R \\',
        "  ./operations --check --cells cells.txt",
        'SIMD_BACKEND=v4x taskset -c "$ETALE_CORE" setarch "$(uname -m)" -R \\',
        "  ./operations --time --rounds 1 --cells cells.txt",
        "```",
        "",
        "Repeat the check and timing with the candidate binary and",
        "`SIMD_BACKEND=v3_gfni_crypto` for the reference. Use the record's `placements`",
        "as `FGF_PLACEMENT_DST` / `FGF_PLACEMENT_SRC`, alternate base/candidate order",
        "within each run and stratum, then execute the reference. Keep all `ROUND`,",
        "`CONTROL`, backend, and placement records. The audit record describes the aggregation.",
        "",
        "Regenerate or verify this table and chart from the checked-in audit record:",
        "",
        "```sh",
        "python3 benches/publish_gf8_short_rows.py",
        "python3 benches/publish_gf8_short_rows.py --verify",
        "```",
        "",
    ]
    return "\n".join(lines)


def chart(rows):
    selected = [(cell, values) for cell, values in rows.items() if "/unprepared/128x1x1/" in cell]
    maximum = max(values[arm] for _, values in selected for arm in ("before", "after", "gfni")) * 1.15
    width, left, plot = 900, 160, 650
    height = 90 + len(selected) * 64
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<title>GF(2^8) mul_add, 128-byte rows, unprepared; latency in ns/op, lower is better</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="12" fill="#111">',
             '<text x="15" y="20">Willow Cove: GF(2^8) mul_add, 128-byte rows, unprepared; lower ns/op is better</text>']
    arms = [("before", "#64748b"), ("after", "#2563eb"), ("gfni", "#d97706")]
    for index, (arm, color) in enumerate(arms):
        x = 180 + index * 170
        lines += [f'<rect x="{x}" y="32" width="12" height="12" fill="{color}"/>', f'<text x="{x + 18}" y="43">{arm}</text>']
    for tick in range(6):
        value = maximum * tick / 5
        x = left + plot * tick / 5
        lines += [f'<path d="M{x:.2f} 62V{height - 15}" stroke="#e2e8f0"/>', f'<text x="{x:.2f}" y="58">{value:.1f}</text>']
    for index, (cell, values) in enumerate(selected):
        field, _, _, _, alignment = cell.split("/")
        y = 72 + index * 64
        lines.append(f'<text x="10" y="{y + 26}">{field} {alignment}</text>')
        for arm_index, (arm, color) in enumerate(arms):
            lines.append(f'<rect x="{left}" y="{y + arm_index * 16}" width="{values[arm] / maximum * plot:.2f}" height="12" fill="{color}"/>')
    lines += ["</g>", "</svg>", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = json.loads(RECORD.read_text())
    rows = summaries(record)
    for path, content in ((MARKDOWN, markdown(record, rows)), (CHART, chart(rows))):
        if args.verify:
            assert path.read_text() == content, f"stale generated file: {path.relative_to(ROOT)}"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    print("GF8 short-row audit, table, and chart verified" if args.verify else "GF8 short-row table and chart published")


if __name__ == "__main__":
    main()
