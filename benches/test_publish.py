#!/usr/bin/env python3
"""Offline unit tests for the redesigned fgf 4.5.1 benchmark publisher."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import publish


def _make_minimal_fixture(root: Path) -> None:
    """Create a complete minimal audit tree with zero bench-records/."""
    audit = root / "benchmarks/audit"
    audit.mkdir(parents=True, exist_ok=True)
    fields_doc = {
        "schema": "fgf-fields/1",
        "order": ["gf8-aes", "gf8-rs", "m31", "gf2-bits"],
        "fields": {
            "gf8-aes": {"name": "GF(2^8) AES (0x11B)", "type": "GF8A", "family": "binary", "bytes": 1, "surfaces": ["gf2p8-aes"]},
            "gf8-rs": {"name": "GF(2^8) RS (0x11D)", "type": "GF8R", "family": "binary", "bytes": 1, "surfaces": ["gf2p8-rs"]},
            "m31": {"name": "Mersenne31", "type": "M31", "family": "prime", "bytes": 4, "surfaces": ["m31"]},
            "gf2-bits": {"name": "GF(2) packed bits", "type": "Bits", "family": "bits", "bytes": 1, "surfaces": ["gf2-packed-bits"]},
        },
        "surface_aliases": {
            "gf2p8-aes": "GF(2^8) AES (0x11B)",
            "gf2p8-rs": "GF(2^8) RS (0x11D)",
            "m31": "Mersenne31",
            "gf2-packed-bits": "GF(2) packed bits",
        },
    }
    hosts_doc = {
        "schema": "fgf-hosts/1",
        "order": ["willow-cove", "golden-cove"],
        "hosts": {
            "willow-cove": {
                "label": "Willow Cove",
                "microarchitecture": "Tiger Lake (Willow Cove)",
                "cpu": "Intel Core i5-1135G7",
                "native_tier": "v4x",
                "os": "Linux",
                "pinned_core": 3,
                "profile": "precision",
            },
            "golden-cove": {
                "label": "Golden Cove",
                "microarchitecture": "Alder Lake P-core (Golden Cove)",
                "cpu": "Intel Core i7-12700K",
                "native_tier": "v3_gfni_crypto",
                "os": "Linux",
                "pinned_core": 8,
                "profile": "precision",
            },
        },
        "unverified": [{"label": "ARMv9-A (aarch64)", "cpu": "-", "native_tier": "scalar", "note": "unreachable"}],
    }
    campaign = {
        "schema": "fgf-campaign/1",
        "release": "4.5.1",
        "library_sha": publish.LIBRARY_SHA,
        "instability_rule": {"spread_threshold": 0.05, "min_jitter_ns": 0.25, "note": "test"},
        "win_rule": {"ratio_threshold": 1.05, "control_band": [0.97, 1.03]},
        "hosts": {
            "willow-cove": {"native_tier": "v4x", "tiers": ["v4x", "scalar"], "runs": 5, "kernel": "Linux", "rustc": "rustc 1.100.1", "pinned_core": 3, "check_digests": {}},
            "golden-cove": {"native_tier": "v3_gfni_crypto", "tiers": ["v3_gfni_crypto", "scalar"], "runs": 5, "kernel": "Linux", "rustc": "rustc 1.100.1", "pinned_core": 8, "check_digests": {}},
        },
    }
    ops_inv = [
        {"id": "gf8-aes/mul_add/unprepared/4096x1x1/aligned", "field": "gf8-aes", "operation": "mul_add", "prep": "unprepared", "row_len": 4096, "rows": 1, "sources": 1, "alignment": "aligned"},
        {"id": "gf8-aes/mul_add/unprepared/64x1x1/aligned", "field": "gf8-aes", "operation": "mul_add", "prep": "unprepared", "row_len": 64, "rows": 1, "sources": 1, "alignment": "aligned"},
        {"id": "gf8-aes/mul_add_matrix/prepared/4096x8x8/aligned", "field": "gf8-aes", "operation": "mul_add_matrix", "prep": "prepared", "row_len": 4096, "rows": 8, "sources": 8, "alignment": "aligned"},
        {"id": "gf8-aes/dot_product/unprepared/4096x1x1/aligned", "field": "gf8-aes", "operation": "dot_product", "prep": "unprepared", "row_len": 4096, "rows": 1, "sources": 1, "alignment": "aligned"},
        {"id": "m31/mul_add/unprepared/4096x1x1/aligned", "field": "m31", "operation": "mul_add", "prep": "unprepared", "row_len": 4096, "rows": 1, "sources": 1, "alignment": "aligned"},
        {"id": "gf2-bits/xor_assign/unprepared/4096x1x1/aligned", "field": "gf2-bits", "operation": "xor_assign", "prep": "unprepared", "row_len": 4096, "rows": 1, "sources": 1, "alignment": "aligned"},
        {"id": "gf2-bits/xor_assign/unprepared/65536x1x1/aligned", "field": "gf2-bits", "operation": "xor_assign", "prep": "unprepared", "row_len": 65536, "rows": 1, "sources": 1, "alignment": "aligned"},
    ]
    surf_inv = [
        {"case": "scalar/mul/gf2p8-aes", "field": "gf2p8-aes", "operation": "mul", "scope": "steady", "bytes": 0, "sources": 2, "destinations": 1, "control": False},
        {"case": "scalar/sqrt/gf2p64-poly", "field": "gf2p64-poly", "operation": "sqrt", "scope": "steady", "bytes": 0, "sources": 1, "destinations": 1, "control": False},
        {"case": "bulk/butterfly-forward/gf2p8-aes", "field": "gf2p8-aes", "operation": "butterfly-forward", "scope": "steady", "bytes": 262144, "sources": 1, "destinations": 2, "control": False},
        {"case": "butterfly-stage-prepared/gfff00001-128", "field": "gfff00001-128", "operation": "butterfly-dit-stage-prepared", "scope": "steady", "bytes": 65536, "sources": 1, "destinations": 1, "control": False},
        {"case": "details-maps/horner-lanes/gf2p8-aes", "field": "gf2p8-aes", "operation": "horner-lanes", "scope": "steady", "bytes": 4096, "sources": 1, "destinations": 1, "control": False},
        {"case": "control/byte-xor/entry", "field": "bytes", "operation": "control byte xor", "scope": "steady", "bytes": 262144, "sources": 1, "destinations": 1, "control": True, "phase": "entry"},
    ]
    inventories = {"schema": "fgf-inventories/1", "operations": ops_inv, "surfaces": surf_inv}
    ops_timings = {e["id"]: ["100.0", "100.5", "100.2", "99.8", "100.1"] for e in ops_inv}
    ops_audit = {
        "schema": "fgf-operations/1",
        "hosts": {
            "willow-cove": {"tier": "v4x", "controls": [["10.0", "10.0"]], "field_backends": {}, "timings": ops_timings},
            "golden-cove": {"tier": "v3_gfni_crypto", "controls": [["10.0", "10.0"]], "field_backends": {}, "timings": ops_timings},
        },
    }
    surf_timings = {
        "scalar/mul/gf2p8-aes": ["2.0", "2.0", "2.0", "2.0", "2.0"],
        "scalar/sqrt/gf2p64-poly": ["9.0", "9.0", "9.0", "9.0", "9.0"],
        "bulk/butterfly-forward/gf2p8-aes": ["1000.0", "1000.0", "1000.0", "1000.0", "1000.0"],
        "butterfly-stage-prepared/gfff00001-128": ["2000.0", "2000.0", "2000.0", "2000.0", "2000.0"],
        "details-maps/horner-lanes/gf2p8-aes": ["100.0", "100.0", "100.0", "100.0", "100.0"],
    }
    surf_audit = {
        "schema": "fgf-surfaces/1",
        "hosts": {
            "willow-cove": {"tier": "v4x", "controls": [["5.0", "5.0"]], "field_backends": {}, "timings": surf_timings},
            "golden-cove": {"tier": "v3_gfni_crypto", "controls": [["5.0", "5.0"]], "field_backends": {}, "timings": surf_timings},
        },
    }
    tiers_audit = {
        "schema": "fgf-tiers/1",
        "cells": ["gf8-aes/mul_add/unprepared/4096x1x1/aligned"],
        "hosts": {
            "willow-cove": {
                "v4x": {"controls": [], "timings": {"gf8-aes/mul_add/unprepared/4096x1x1/aligned": ["100.0"] * 5}, "field_backends": {}},
                "scalar": {"controls": [], "timings": {"gf8-aes/mul_add/unprepared/4096x1x1/aligned": ["1000.0"] * 5}, "field_backends": {}},
            },
            "golden-cove": {
                "v3_gfni_crypto": {"controls": [], "timings": {"gf8-aes/mul_add/unprepared/4096x1x1/aligned": ["120.0"] * 5}, "field_backends": {}},
                "scalar": {"controls": [], "timings": {"gf8-aes/mul_add/unprepared/4096x1x1/aligned": ["900.0"] * 5}, "field_backends": {}},
            },
        },
    }
    comp_entry = {
        "gf8": {
            "meta": {"banner": "fgf", "isal": "ISA-L 2.32.0", "klauspost": "klauspost GOMAXPROCS 1", "gomaxprocs": 1},
            "controls": [{"fgf": "100.0", "isal_slot": "100.5", "kp_slot": "99.5"}],
            "rows": {
                "mul_add|4096|1|1": {
                    "op": "mul_add", "row_len": 4096, "sources": 1, "rows": 1,
                    "arms": {"fgf": ["100.0"] * 5, "ISA-L": ["120.0"] * 5, "klauspost": ["200.0"] * 5},
                },
                "systematic encode|4096|10|4": {
                    "op": "systematic encode", "row_len": 4096, "sources": 10, "rows": 4,
                    "arms": {"fgf": ["1000.0"] * 5, "ISA-L": ["1100.0"] * 5, "klauspost": ["1200.0"] * 5},
                },
            },
        },
        "gf16": {
            "meta": {"banner": "fgf"},
            "controls": {"mul_add|1|1|65536|fixed": ["1.00"] * 5},
            "rows": {
                "mul_add|1|1|65536|fixed": {
                    "op": "mul_add", "row_len": 65536, "sources": 1, "rows": 1, "schedule": "fixed",
                    "arms": {
                        "fgf": ["1500.0"] * 5,
                        "fgf-control": ["1495.0"] * 5,
                        "gf-complete": ["5000.0"] * 5,
                        "leopard": ["2500.0"] * 5,
                        "reed-solomon-erasure": ["20000.0", "20000.0", "20000.0", "25000.0", "25000.0"],
                    },
                },
            },
        },
        "gf16_presentations": {
            "cases": {
                "gf16-rijndael16/mul_add/65536/1/1/fgf": {
                    "meta": {"field": "gf16-rijndael16", "operation": "mul_add", "bytes": 65536, "sources": 1, "destinations": 1, "arm": "fgf"},
                    "ns": ["1500.0"] * 5,
                },
                "gf16-rijndael16/mul_add/65536/1/1/fgf-control": {
                    "meta": {"field": "gf16-rijndael16", "operation": "mul_add", "bytes": 65536, "sources": 1, "destinations": 1, "arm": "fgf-control"},
                    "ns": ["1495.0"] * 5,
                },
                "gf16-rijndael16/mul_add/65536/1/1/leopard": {
                    "meta": {"field": "gf16-rijndael16", "operation": "mul_add", "bytes": 65536, "sources": 1, "destinations": 1, "arm": "leopard"},
                    "ns": ["2500.0"] * 5,
                },
                "gf16-rijndael16/prepare_coeff/0/1/1/fgf": {
                    "meta": {"field": "gf16-rijndael16", "operation": "prepare_coeff", "bytes": 0, "sources": 1, "destinations": 1, "arm": "fgf"},
                    "ns": ["6.0"] * 5,
                },
                "gf16-flat-0x1002d/mul_add/65536/1/1/fgf": {
                    "meta": {"field": "gf16-flat-0x1002d", "operation": "mul_add", "bytes": 65536, "sources": 1, "destinations": 1, "arm": "fgf"},
                    "ns": ["90000000.0"] * 5,
                },
            },
        },
        "prime": {
            "meta": {"banner": "fgf", "plonky3": "Plonky3 0.7.0, built -C target-cpu=native; packing widths: m31 16, gld 8, extension 16"},
            "controls": [{"fgf": "50.0", "other": "50.2"}],
            "rows": {
                "Mersenne31|rate|dst += c * src": {
                    "field": "Mersenne31", "kind": "rate", "op": "dst += c * src", "row_len": 65536,
                    "arms": {"fgf": ["2500.0"] * 5, "Plonky3": ["2550.0"] * 5},
                },
            },
        },
    }
    comp_audit = {"schema": "fgf-competitors/1", "hosts": {"willow-cove": comp_entry, "golden-cove": copy.deepcopy(comp_entry)}}

    for name, doc in (
        ("fields.json", fields_doc),
        ("hosts.json", hosts_doc),
        ("campaign-4.5.1.json", campaign),
        ("inventories-4.5.1.json", inventories),
        ("operations-4.5.1.json", ops_audit),
        ("surfaces-4.5.1.json", surf_audit),
        ("tiers-4.5.1.json", tiers_audit),
        ("competitors-4.5.1.json", comp_audit),
    ):
        (audit / name).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class PublishTests(unittest.TestCase):
    def test_trio_disambiguates_same_label_and_bytes_across_geometries(self) -> None:
        lines = [
            "fgf — process backend v4x, FiniteField<2, 8, Polynomial<RS>> backend v4x",
            "ISA-L 2.32.0 (runtime dispatch), GF(2^8) polynomial 0x11D",
            "klauspost/reedsolomon v1.14.2 via go1.25, GOMAXPROCS 1, GF(2^8) polynomial 0x11D",
            "1024 B single source",
            "TRIO\tcontrol: mul_into vs itself\t1024\t10.0\t10.1\t9.9\t0\t0\t0\t0",
            "1024 B x 10 sources -> 2 rows",
            "TRIO\tencode\t10240\t100.0\t110.0\t200.0\t0\t0\t0\t0",
            "1024 B x 10 sources -> 4 rows",
            "TRIO\tencode\t10240\t150.0\t160.0\t300.0\t0\t0\t0\t0",
            "1024 B x 10 sources -> 6 rows",
            "TRIO\tencode\t10240\t200.0\t210.0\t400.0\t0\t0\t0\t0",
        ]
        # Pad remaining 10 distinct rows so the 13-row invariant passes.
        for i in range(10):
            lines.append(f"TRIO\top_{i}\t10240\t100.0\t100.0\t100.0\t0\t0\t0\t0")
        parsed = publish.parse_gf8_log("\n".join(lines), "gf8-test")
        keys = [k for k in parsed["rows"] if k.startswith("encode|")]
        self.assertEqual(sorted(keys), ["encode|1024|10|2", "encode|1024|10|4", "encode|1024|10|6"])

    def test_prime_disambiguates_same_label_across_fields(self) -> None:
        lines = [
            "fgf — process backend v4x",
            "Plonky3 0.4.x, built -C target-cpu=native",
            "Mersenne31 — 65536 B regions, 4 B lanes",
            "PRIME\tcontrol: mul_into vs itself\trate\t65536\t10.0\t10.0\t0\t0",
        ]
        for i in range(6):
            lines.append(f"PRIME\top_{i}\trate\t131072\t100.0\t120.0\t0\t0")
        for field in ("Goldilocks", "QuadMersenne31"):
            lines.append(f"{field} — 65536 B regions, 8 B lanes")
            for i in range(6):
                lines.append(f"PRIME\top_{i}\trate\t131072\t200.0\t220.0\t0\t0")
        parsed = publish.parse_prime_log("\n".join(lines), "prime-test")
        self.assertEqual(len(parsed["rows"]), 18)
        self.assertIn("Mersenne31|rate|op_0", parsed["rows"])
        self.assertIn("Goldilocks|rate|op_0", parsed["rows"])
        self.assertIn("QuadMersenne31|rate|op_0", parsed["rows"])

    def test_byte_accounting_all_families_and_fail_closed(self) -> None:
        self.assertEqual(publish.ops_work_bytes({"field": "gf8-aes", "operation": "mul_add", "row_len": 4096, "rows": 1, "sources": 1}), (4096, "GiB/s"))
        self.assertEqual(publish.ops_work_bytes({"field": "gf8-aes", "operation": "mul_add_scatter", "row_len": 4096, "rows": 8, "sources": 1}), (32768, "GiB/s"))
        self.assertEqual(publish.ops_work_bytes({"field": "gf8-aes", "operation": "mul_add_gather", "row_len": 4096, "rows": 1, "sources": 8}), (32768, "GiB/s"))
        self.assertEqual(publish.ops_work_bytes({"field": "gf8-aes", "operation": "mul_add_matrix", "row_len": 4096, "rows": 8, "sources": 8}), (262144, "MAC GiB/s"))
        self.assertEqual(publish.ops_work_bytes({"field": "m31", "operation": "butterfly_dit_stage_with", "row_len": 4096, "rows": 16, "sources": 8}), (524288, "GiB/s"))
        self.assertEqual(publish.ops_work_bytes({"field": "gf2-bits", "operation": "xor_gather", "row_len": 4096, "rows": 1, "sources": 8}), (12288, "GiB/s"))
        with self.assertRaises(publish.PublishError):
            publish.ops_work_bytes({"id": "bad", "field": "gf8-aes", "operation": "unknown_op", "row_len": 64, "rows": 1, "sources": 1})

        self.assertEqual(publish.surface_work_bytes({"case": "bulk/butterfly-forward/gf2p8-aes", "operation": "butterfly-forward", "scope": "steady", "bytes": 262144, "sources": 1}), (524288, "GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "details-maps/matrix-into-rows-prepared/gf2p8-aes", "operation": "matrix-into-rows-prepared", "scope": "steady", "bytes": 12288, "sources": 4}), (49152, "MAC GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "spread/matrix/gf2p8-aes", "operation": "matrix", "scope": "steady", "bytes": 262144, "sources": 8}), (262144, "MAC GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "bits/xor-gather/resident", "operation": "xor-gather", "scope": "steady", "bytes": 262144, "sources": 4}), (786432, "GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "bits/xor-gather-offsets/resident", "operation": "xor-gather-offsets", "scope": "steady", "bytes": 262144, "sources": 8}), (2097152, "GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "bits/xor-range/resident", "operation": "xor-range", "scope": "steady", "bytes": 262144, "sources": 1}), (262141, "GiB/s"))
        self.assertEqual(publish.surface_work_bytes({"case": "scalar/mul/gf2p8-aes", "operation": "mul", "scope": "steady", "bytes": 0, "sources": 2}), (None, "ns/op"))
        with self.assertRaises(publish.PublishError):
            publish.surface_work_bytes({"case": "mystery/foo", "operation": "totally_unknown", "scope": "steady", "bytes": 4096, "sources": 1})

    def test_privacy_rejection(self) -> None:
        for bad in ("msi-agent", "zbox-agent", "op6-agent", "Comet", "Intel(R) Core", "11th Gen", "@ 2.40GHz", "/home/alice/repo"):
            with self.assertRaises(publish.PublishError):
                publish.check_privacy(f"host: {bad}", "unit-test")
        publish.check_privacy("Willow Cove (Intel Core i5-1135G7)", "unit-test")

    def test_offline_render_verify_bolding_controls_instability_and_stray_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_minimal_fixture(root)
            rendered = publish.render_all(root)
            self.assertEqual(set(rendered.keys()), set(publish.MANAGED_PAGES) | set(publish.MANAGED_CHARTS))
            for rel, text in rendered.items():
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8", newline="\n")

            # Offline verify passes with zero bench-records/.
            publish.verify_all(root)
            self.assertLessEqual(len((root / "BENCHMARKS.md").read_text(encoding="utf-8").splitlines()), 150)

            # Competitors: fgf >5% faster than ISA-L is bolded; fgf within 2% of Plonky3 is not.
            comp_md = (root / "benchmarks/competitors.md").read_text(encoding="utf-8")
            self.assertIn("GF(2^16) Presentations Overview", comp_md)
            self.assertIn("GF(2^16) Rijndael (SIMD)", comp_md)
            self.assertIn("GF(2^16) Flat 0x1002D (fallback)", comp_md)
            self.assertIn("<0.01", comp_md)
            self.assertNotIn("0.000", comp_md)
            self.assertNotIn("prepare_coeff", comp_md)
            self.assertNotIn("fgf-control", comp_md)

            gf8_ok = next(line for line in comp_md.splitlines() if line.startswith("| `mul_add` | 4 KiB | 1 | 1 |"))
            self.assertIn("**", gf8_ok.split("|")[5].split("/")[0])
            self.assertIn("**", gf8_ok.split("|")[5].split("/")[1])
            prime_row = next(line for line in comp_md.splitlines() if line.startswith("| Mersenne31 | `dst += c * src` |"))
            self.assertNotIn("**", prime_row)

            # GF(2^16) raw lowercase arm keys normalized; unstable slow 3rd arm does NOT suppress winner bolding.
            gf16_row = next(line for line in comp_md.splitlines() if line.startswith("| `mul_add` | 64 KiB | 1 | 1 |"))
            self.assertIn("**", gf16_row.split("|")[5])
            self.assertNotEqual(gf16_row.split("|")[6].strip(), "- / -")  # GF-Complete populated
            self.assertNotEqual(gf16_row.split("|")[9].strip(), "- / -")  # Leopard-RS 1.x populated
            self.assertIn("†", gf16_row.split("|")[7])  # slow reed-solomon-erasure flagged

            # Every SVG renders actual data geometry; legend sits below title; prime & gf16 charts populated.
            for chart in publish.MANAGED_CHARTS:
                svg = (root / chart).read_text(encoding="utf-8")
                if chart.endswith(("gf8-short-rows.svg", "bits-xor.svg")):
                    self.assertIn("<path ", svg, f"{chart} has no plotted line")
                else:
                    self.assertGreaterEqual(svg.count("<rect "), 3, f"{chart} has no plotted bars")
            gf16_svg = (root / "benchmarks/charts/competitors-gf16.svg").read_text(encoding="utf-8")
            self.assertIn("GF-Complete", gf16_svg)
            self.assertIn("Leopard-RS 1.x", gf16_svg)
            self.assertNotIn("fgf-control", gf16_svg)
            prime_svg = (root / "benchmarks/charts/competitors-prime.svg").read_text(encoding="utf-8")
            self.assertIn("Mersenne31: mul_add", prime_svg)
            tiers_svg = (root / "benchmarks/charts/tiers.svg").read_text(encoding="utf-8")
            self.assertIn('y="56"', tiers_svg)
            self.assertNotIn('y="14"', tiers_svg)

            # Transforms: DIT stage does NOT leak into Additive Butterflies.
            tr_md = (root / "benchmarks/transforms.md").read_text(encoding="utf-8")
            add_bf_section = tr_md.split("## Additive Butterflies", 1)[1].split("## ", 1)[0]
            self.assertNotIn("gfff00001", add_bf_section)
            self.assertNotIn("dit", add_bf_section.lower())
            self.assertIn("gfff00001-128", tr_md)

            # Binary short-row latency table prints ns/op (100.x), not GiB/s (~0.6).
            bin_md = (root / "benchmarks/binary.md").read_text(encoding="utf-8")
            sr_64 = next(l for l in bin_md.split("## `GF(2^8)` Short-Row Latency", 1)[1].splitlines() if l.startswith("| 64 B |"))
            self.assertIn("100", sr_64.split("|")[2])

            # Scalar: gf2p64-poly (sqrt only) does NOT emit an empty all-dash row.
            sc_md = (root / "benchmarks/scalar-and-setup.md").read_text(encoding="utf-8")
            self.assertNotIn("gf2p64-poly", sc_md)

            # Zero insider jargon across every generated Markdown page and SVG.
            forbidden = ("Quieter", "2-hour", "reservation", "B4 caveat", "descriptive cell", "#220", "#234", "fgf-control", "precision", "operations harness", "surfaces harness", "Latin-rotated", "bench-records")
            for rel, text in rendered.items():
                for term in forbidden:
                    self.assertNotIn(term, text, f"forbidden term {term!r} leaked into {rel}")

            # Stray files rejected under benchmarks/, benchmarks/audit/, and benchmarks/charts/.
            for stray in ("benchmarks/calibration.md", "benchmarks/audit/extra.json", "benchmarks/charts/extra.svg"):
                p = root / stray
                p.write_text("stray\n", encoding="utf-8")
                with self.assertRaises(publish.PublishError):
                    publish.verify_all(root)
                p.unlink()

            # Control drift outside [0.97, 1.03] suppresses bolding in GF8.
            comp_path = root / "benchmarks/audit/competitors-4.5.1.json"
            comp = json.loads(comp_path.read_text(encoding="utf-8"))
            comp["hosts"]["willow-cove"]["gf8"]["controls"][0]["isal_slot"] = "110.0"
            # Making the runner-up (leopard) unstable suppresses winner bolding on GF16 willow-cove.
            comp["hosts"]["willow-cove"]["gf16"]["rows"]["mul_add|1|1|65536|fixed"]["arms"]["leopard"] = ["2500.0", "2500.0", "2500.0", "2900.0", "2900.0"]
            comp_path.write_text(json.dumps(comp), encoding="utf-8")
            rendered2 = publish.render_all(root)
            gf8_line = next(line for line in rendered2["benchmarks/competitors.md"].splitlines() if "`mul_add`" in line and "4 KiB" in line)
            self.assertNotIn("**", gf8_line.split("|")[5].split("/")[0])
            self.assertIn("**", gf8_line.split("|")[5].split("/")[1])
            gf16_line = next(line for line in rendered2["benchmarks/competitors.md"].splitlines() if "`mul_add`" in line and "64 KiB" in line)
            self.assertNotIn("**", gf16_line.split("|")[5].split("/")[0])
            self.assertIn("**", gf16_line.split("|")[5].split("/")[1])

            # Subpage-only unstable cell (bits.md) propagates into BENCHMARKS.md, and deduplicates cleanly.
            ops_path = root / "benchmarks/audit/operations-4.5.1.json"
            ops_doc = json.loads(ops_path.read_text(encoding="utf-8"))
            ops_doc["hosts"]["willow-cove"]["timings"]["gf8-aes/mul_add/unprepared/4096x1x1/aligned"] = ["100.0", "100.0", "100.0", "110.0", "110.0"]
            ops_doc["hosts"]["willow-cove"]["timings"]["gf2-bits/xor_assign/unprepared/4096x1x1/aligned"] = ["100.0", "100.0", "100.0", "120.0", "120.0"]
            ops_path.write_text(json.dumps(ops_doc), encoding="utf-8")
            rendered3 = publish.render_all(root)
            self.assertIn("†", rendered3["benchmarks/binary.md"])
            self.assertIn("†", rendered3["benchmarks/bits.md"])
            unstable_lines = [l for l in rendered3["BENCHMARKS.md"].splitlines() if "mul_add" in l and "4096x1x1" in l]
            self.assertEqual(len(unstable_lines), 1)
            self.assertIn("xor_assign", rendered3["BENCHMARKS.md"])


if __name__ == "__main__":
    unittest.main()
