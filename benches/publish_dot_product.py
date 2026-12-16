#!/usr/bin/env python3
"""Publish the scoped #234 dot_product paired measurements, or verify their rendering."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "benchmarks/dot-product.json"
MARKDOWN = ROOT / "benchmarks/dot-product.md"
CHART = ROOT / "benchmarks/charts/dot-product.svg"

GIB_NUMERATOR = 4096.0 / (1 << 30) * 1e9  # 4096 B / ns -> GiB/s
CHART_FIELDS = (
    "gf8-aes",
    "gf8-rs",
    "gf16-rijndael",
    "m31",
    "goldilocks",
    "qm31",
    "residue-1000000007",
)


def summarize_host(host_rec, cells):
    arms = tuple(host_rec["checks"].keys())
    outputs = [host_rec["checks"][arm]["outputs"] for arm in arms]
    for other in outputs[1:]:
        assert other == outputs[0], f'{host_rec["microarchitecture"]}: check output mismatch'
    assert set(outputs[0]) == set(cells)

    per_run = {}
    for arm in arms:
        per_run[arm] = []
        tier = "v3_gfni_crypto" if arm == "v3_gfni_crypto" else host_rec["native_tier"]
        assert host_rec["checks"][arm]["backend"] == tier
        for run in range(host_rec["pairs"]):
            strata = [
                entry
                for entry in host_rec["runs"]
                if entry["arm"] == arm and entry["run"] == run
            ]
            expected_indices = [pt["index"] for pt in host_rec["plans"][str(run)]]
            assert sorted(entry["stratum"] for entry in strata) == sorted(expected_indices)
            for entry in strata:
                assert entry["backend"] == tier
                assert set(entry["ns"]) == set(cells)
                assert all(value > 0 for value in entry["ns"].values())
            per_run[arm].append(
                {cell: median(entry["ns"][cell] for entry in strata) for cell in cells}
            )

    summary = {}
    for cell in cells:
        entry = {arm: median(run[cell] for run in per_run[arm]) for arm in arms}
        entry["ratio"] = median(
            after[cell] / before[cell]
            for before, after in zip(per_run["before"], per_run["after"])
        )
        summary[cell] = entry
    return summary, outputs[0]


def summaries(record):
    cells = record["cells"]
    assert len(cells) == len(set(cells))
    for path, expected in (record["candidate_sha256"] | record["harness_sha256"]).items():
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        assert actual == expected, f"hash mismatch for {path}: {actual} != {expected}"

    assert [h["microarchitecture"] for h in record["hosts"]] == ["Willow Cove", "Golden Cove"]
    host_rows = {}
    host_outputs = []
    for host_rec in record["hosts"]:
        summary, outputs = summarize_host(host_rec, cells)
        host_rows[host_rec["microarchitecture"]] = summary
        host_outputs.append(outputs)
    assert host_outputs[0] == host_outputs[1], "cross-host oracle digest mismatch"
    return host_rows


def _shape_label(cell):
    field, op, _, geometry, alignment = cell.split("/")
    length = geometry.split("x")[0]
    row_note = f"{length} B" if alignment == "aligned" else f"{length} B ({alignment})"
    return field, op, row_note


def markdown(record, host_rows):
    willow_rec, golden_rec = record["hosts"]
    willow = host_rows["Willow Cove"]
    golden = host_rows["Golden Cove"]

    lines = [
        "# Vector dot product",
        "",
        "## Provenance",
        "",
        "| Microarchitecture | CPU | Native tier | OS | Rust | Base revision |",
        "| --- | --- | --- | --- | --- | --- |",
        (
            f'| {willow_rec["microarchitecture"]} | {willow_rec["cpu"]} | '
            f'{willow_rec["native_tier"]} | {willow_rec["os"]} | {willow_rec["rust"]} | '
            f'`{record["base_revision"]}` |'
        ),
        (
            f'| {golden_rec["microarchitecture"]} | {golden_rec["cpu"]} | '
            f'{golden_rec["native_tier"]} | {golden_rec["os"]} | {golden_rec["rust"]} | '
            f'`{record["base_revision"]}` |'
        ),
        "",
        "Candidate: safe x86 SIMD kernels for `ops::dot_product` added for",
        "[#234](https://github.com/nanithefkuc/fgf/issues/234). Source hashes, binary hashes,",
        "harness hashes, oracle outputs, placements, controls, and all process samples are",
        "retained in the [audit record](dot-product.json).",
        "",
        "## Public API measurements",
        "",
        "Host order: `Willow Cove / Golden Cove` (`v4x / v3_gfni_crypto`). Operations:",
        "`ops::dot_product` for byte-lane fields and `ops::bits::dot_product` for",
        "bit-packed GF(2) buffers (`gf2-bits`), plus unchanged `ops::add_assign` and",
        "`ops::bits::xor_assign` controls. The `Willow Cove v3_gfni_crypto` column runs the",
        "candidate binary with `SIMD_BACKEND=v3_gfni_crypto`. Lower `ns/op` is better; negative",
        "paired change means lower latency. Change is the median paired-run ratio per host,",
        "not a ratio of displayed session medians.",
        "",
        "![Vector dot product throughput comparison](charts/dot-product.svg)",
        "",
        (
            "| Field | Operation | Shape | Before (ns/op) | After (ns/op) | "
            "Willow Cove v3_gfni_crypto (ns/op) | Paired change (%) |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for cell in record["cells"]:
        field, op, shape = _shape_label(cell)
        w = willow[cell]
        g = golden[cell]
        w_pct = f'{(w["ratio"] - 1.0) * 100:+.1f}'
        g_pct = f'{(g["ratio"] - 1.0) * 100:+.1f}'
        lines.append(
            f'| {field} | {op} | {shape} | '
            f'{w["before"]:.3f} / {g["before"]:.3f} | '
            f'{w["after"]:.3f} / {g["after"]:.3f} | '
            f'{w["v3_gfni_crypto"]:.3f} | '
            f'{w_pct} / {g_pct} |'
        )

    lines += [
        "",
        "## Measurement details and limits",
        "",
        (
            "- Same-session, alternating before/after process order on each host under an "
            "exclusive benchmark CPU lock on one pinned core (`ETALE_CORE=3` on Willow Cove, "
            "`ETALE_CORE=8` on Golden Cove); ASLR disabled with `setarch -R`."
        ),
        (
            f'- {willow_rec["pairs"]} paired runs per host, each covering '
            f'{len(willow_rec["plans"]["0"])} `page-sparse/1` destination/source/stack '
            "placement strata; one round per cell and process. Session values are medians "
            "of per-run placement medians; observed spreads remain in the audit record."
        ),
        (
            "- Existing operations-harness sampler: warmed inputs, adaptive inner batches, "
            "and sample medians. Allocation and fixture setup stay outside timing."
        ),
        (
            "- Both hosts and all measured arms produce identical oracle SHA-256 digests for "
            "every cell. Each timed process brackets its cells with the byte-XOR drift control, "
            "and every selection includes unchanged `gf8-aes/add_assign` and `gf2-bits/xor_assign` "
            "public controls plus `gf2-bits/dot_product`."
        ),
        (
            "- On QuadMersenne31, short slices below `QUAD_VECTOR_MUL_MIN_BYTES` (32 bytes, "
            "e.g. `16x1x1` and `24x1x1`) remain on the inline scalar path, preventing short-row "
            "regression while vectorizing slices from 32 bytes upward."
        ),
        (
            "- Diagnostic paired evidence only: no calibrated confidence bound, universal "
            "non-regression claim, or downstream polynomial/codec timing. Other microarchitectures "
            "were not measured."
        ),
        "",
        "## Reproduction",
        "",
        "Build the base revision (`1de49d1b`) overlaid with this candidate's `Cargo.toml`,",
        "`Cargo.lock`, and `benches/` in one checkout, and build this candidate in another,",
        "using separate `CARGO_TARGET_DIR` paths:",
        "",
        "```sh",
        "RUSTFLAGS='-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6' \\",
        "  cargo bench --features simd512 --bench operations --no-run",
        "```",
        "",
        "Write `cells` from `benchmarks/dot-product.json` into `cells.txt`. Under an exclusive",
        "benchmark CPU lock on one pinned core (`etale-bench`), verify digests and run",
        "`page-sparse/1` paired strata (`benches/placement.py` with `setarch -R`) via:",
        "",
        "```sh",
        './operations --check --cells cells.txt',
        './operations --time --rounds 1 --cells cells.txt',
        "```",
        "",
        "Regenerate or verify this table and chart from the checked-in audit record:",
        "",
        "```sh",
        "python3 benches/publish_dot_product.py",
        "python3 benches/publish_dot_product.py --verify",
        "```",
        "",
    ]
    return "\n".join(lines)


def chart(record, host_rows):
    willow = host_rows["Willow Cove"]
    golden = host_rows["Golden Cove"]
    items = []
    for field in CHART_FIELDS:
        cell = f"{field}/dot_product/unprepared/4096x1x1/aligned"
        w = willow[cell]
        g = golden[cell]
        items.append((
            field,
            GIB_NUMERATOR / w["before"],
            GIB_NUMERATOR / w["after"],
            GIB_NUMERATOR / g["before"],
            GIB_NUMERATOR / g["after"],
        ))

    maximum = max(val for item in items for val in item[1:]) * 1.15
    width, left, plot = 920, 170, 680
    height = 100 + len(items) * 76
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<title>Vector dot_product 4096-byte row throughput (GiB/s, higher is better)</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#111">',
        '<text x="15" y="20">ops::dot_product throughput (4096-byte rows; GiB/s = row bytes per second / 2^30, higher is better)</text>',
    ]
    series = [
        ("Willow Cove before (v4x)", "#94a3b8"),
        ("Willow Cove after (v4x)", "#2563eb"),
        ("Golden Cove before (v3_gfni_crypto)", "#cbd5e1"),
        ("Golden Cove after (v3_gfni_crypto)", "#d97706"),
    ]
    for idx, (label, color) in enumerate(series):
        x = 15 + (idx % 2) * 310
        y = 32 if idx < 2 else 50
        lines += [
            f'<rect x="{x}" y="{y}" width="12" height="12" fill="{color}"/>',
            f'<text x="{x + 18}" y="{y + 11}">{label}</text>',
        ]
    for tick in range(6):
        value = maximum * tick / 5
        x = left + plot * tick / 5
        lines += [
            f'<path d="M{x:.2f} 78V{height - 15}" stroke="#e2e8f0"/>',
            f'<text x="{x:.2f}" y="74">{value:.1f}</text>',
        ]
    for index, (field, w_b, w_a, g_b, g_a) in enumerate(items):
        y = 86 + index * 76
        lines.append(f'<text x="15" y="{y + 34}">{field}</text>')
        for s_idx, (val, (_, color)) in enumerate(zip((w_b, w_a, g_b, g_a), series)):
            bar_w = val / maximum * plot
            lines.append(
                f'<rect x="{left}" y="{y + s_idx * 15}" width="{bar_w:.2f}" height="12" fill="{color}"/>'
            )
            lines.append(
                f'<text x="{left + bar_w + 5:.2f}" y="{y + s_idx * 15 + 10}" font-size="10">{val:.1f}</text>'
            )
    lines += ["</g>", "</svg>", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = json.loads(RECORD.read_text())
    host_rows = summaries(record)
    for path, content in ((MARKDOWN, markdown(record, host_rows)), (CHART, chart(record, host_rows))):
        if args.verify:
            assert path.read_text() == content, f"stale generated file: {path.relative_to(ROOT)}"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    print(
        "Vector dot_product audit, table, and chart verified"
        if args.verify
        else "Vector dot_product table and chart published"
    )


if __name__ == "__main__":
    main()
