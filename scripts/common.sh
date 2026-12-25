#!/usr/bin/env bash
# Shared configuration constants for fgf tooling scripts.

CRATE="fgf"
MSRV="1.93"
TIERS="v4x v3_gfni_crypto v3 v2 scalar"
COV_MIN="95"

# Runtime dependency allowlist (U5).
EXTERNAL="archmage rayon"
ECOSYSTEM="simdispatch fgf butterfly-fft poly-ring polymat gfm structmat fgraph softmetric lattica ratematch order-domain funcfield linear-code key-equation-engine gs-engine fengrao-engine reliability-engine bp-engine lattice-engine sc-engine ag-codes contort multiplicity alternant reed-muller streaming-rs mix-dpc ccrlnc raptor-q ldpc polar latticode gldlc"

# Stable API & kernel-registry tool pins.
API_NIGHTLY="nightly-2026-09-30"
API_PUBLIC_API="0.52.0"
API_SEMVER_CHECKS="0.51.0"
API_FORMAT="61"
API_TARGETS="x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu wasm32-unknown-unknown"
API_PATHS_MODE="enforce"
API_MAJOR="4"
API_STABLE_FEATURES="alloc,std,simd,simd512"
KR_TARGET="x86_64-unknown-linux-gnu"
KR_DIR="target/kernel-registry"

# Coverage gate scopes (>=95% line gate; see scripts/coverage.sh).
#
# Only the two binary-field dispatch modules stay excluded, structurally:
# llvm-cov scores a generic function by its best single instantiation, so
# kernel/gf8.rs and kernel/tower.rs read 1596/1958 (81.51%) even with every
# tier executing in CI under SDE; the genuinely-unexecuted share awaits an
# audit of the unfiltered merged lcov. This supersedes the GFNI/AVX-512 part
# of PR #160's shared-scope exception.
#
# The GFNI and AVX-512 kernel files below are GATED (diagnostic groups for
# cover_groups, not exclusions). On 4.x they map only wrapper scaffolding
# (374 lines total): archmage-macros <=0.9.31 rebuilt function-body braces
# with call-site spans, dropping llvm-cov records for #[archmage::arcane] and
# #[archmage::rite] bodies -- fixed upstream in 0.9.32 (imazen/archmage
# #154). The real kernel lines arrive with archmage >=0.9.32 (the v5 line);
# the same defect thins the non-listed AVX2/SSSE3/SSE4.2 kernel files here.
#
# Two scopes:
# - full-isa (default): the CI merge/native scope; requires a native v4x host.
# - gfni-native: for hosts that execute GFNI but not AVX-512 (e.g. the
#   v3_gfni_crypto desktop node); provisioned by setting
#   FGF_COVERAGE_SCOPE=gfni-native in that host's local environment.
# The probe requires the host's native tier to equal the scope tier exactly
# and fails closed otherwise; it never switches scope silently, and
# unqualified hosts get no local 95% result.
COV_REPORT_GFNI='kernel/x86/gf8/gfni\.rs$|kernel/x86/gf8/gfni/elementwise\.rs$|kernel/x86/gf8/gfni/gather\.rs$|kernel/x86/gf8/gfni/matrix\.rs$|kernel/x86/gf8/gfni/recip\.rs$|kernel/x86/gf8/gfni/scatter\.rs$|kernel/x86/gf8/gfni/single\.rs$|kernel/x86/gf8/rows\.rs$|kernel/x86/gf16/gfni\.rs$|kernel/x86/gf16/gfni/elementwise\.rs$|kernel/x86/gf16/gfni/gather\.rs$|kernel/x86/gf16/gfni/matrix\.rs$|kernel/x86/gf16/gfni/scatter\.rs$|kernel/x86/gf16/gfni/single\.rs$|kernel/x86/gf32/gfni\.rs$|kernel/x86/gf64/gfni\.rs$|kernel/x86/fan_paar/gf16/gfni\.rs$'
COV_REPORT_AVX512='kernel/x86/bytes/avx512\.rs$|kernel/x86/gf8/avx512\.rs$|kernel/x86/gf8/avx512/elementwise\.rs$|kernel/x86/gf8/avx512/gather\.rs$|kernel/x86/gf8/avx512/matrix\.rs$|kernel/x86/gf8/avx512/recip\.rs$|kernel/x86/gf8/avx512/scatter\.rs$|kernel/x86/gf8/avx512/single\.rs$|kernel/x86/gf16/avx512\.rs$|kernel/x86/gf32/avx512\.rs$|kernel/x86/gf64/avx512\.rs$|kernel/x86/goldilocks/avx512\.rs$|kernel/x86/mersenne31/avx512\.rs$|kernel/x86/quad_mersenne31/avx512\.rs$|kernel/x86/residue/avx512\.rs$|kernel/x86/residue/avx512/matrix\.rs$|kernel/x86/residue/avx512/single\.rs$|kernel/x86/residue/avx512/single/u8\.rs$|kernel/x86/residue/avx512/single/u32\.rs$|kernel/x86/residue/avx512/single/u64\.rs$|kernel/x86/small_binary/avx512\.rs$|kernel/x86/fan_paar/gf16/avx512\.rs$'
COV_REPORT_DISPATCH='kernel/gf8\.rs$|kernel/tower\.rs$'
COV_IGNORE_FULL="${COV_REPORT_DISPATCH}"
COV_IGNORE_GFNI_NATIVE="${COV_REPORT_AVX512}|${COV_REPORT_DISPATCH}"
COV_TIER_FULL="v4x"
COV_TIER_GFNI_NATIVE="v3_gfni_crypto"
COV_EMULATED_TIERS="v4x v3_gfni_crypto"
# Forced-tier coverage passes only need tests that exercise SIMD dispatch or
# direct kernels; pure-scalar algebra/field/relation tests already run in full
# during the unforced and `--no-default-features` passes.
COV_TIER_FILTER='binary(internals) | binary(zero_alloc) | binary(gather_validation) | binary(consumers) | test(/^kernel::/) | test(/^ops::/) | test(/^bits::/) | test(/^residue_ops::/) | test(/^goldilocks_wrap::/) | test(/^prime_fields::/) | test(/^prepared_markers::/) | test(/^extension::rows::/)'

# Owned-unsafe GFNI Miri targets.
MIRI_GFNI=(
    "--test integration ops::gf8_matrix_scattered_matches_contiguous -- --exact"
    "--test integration ops::gf16_mul_into_matrix_overwrites -- --exact"
    "--features internals --test internals proven_gf8_mul_kernels_match_scalar -- --exact"
    "--features internals --test internals proven_gf8_rs_kernels_gfni_match_scalar -- --exact"
    "--features internals --test internals proven_gf8_scatter_gather_match_scalar -- --exact"
    "--features internals --test internals proven_gf8_matrix_kernels_match_scalar -- --exact"
    "--features internals --test internals proven_gf8_matrix_scattered_matches_scalar -- --exact"
    "--features internals --test internals proven_gf16_kernels_match_scalar -- --exact"
    "--features internals --test internals proven_gf16_degenerate_boundaries -- --exact"
)

# Paired & baseline benchmark policy constants.
PAIR_RUNS="golden-cove:16 willow-cove:16"
PAIR_DRIFT_CAP="golden-cove:0.015 willow-cove:0.015"
PAIR_ROUNDS="1"
PAIR_DELTA="0.03"
PAIR_GAMMA="0.03"
PAIR_FEATURES="simd512"
PAIR_ALIGN="-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6"
PAIR_CALIBRATED_HOSTS="golden-cove willow-cove"
PAIR_CALIBRATED_TIERS="golden-cove:v3_gfni_crypto,v3,v2,scalar willow-cove:v4x,v3_gfni_crypto,v3,v2,scalar"
PAIR_CALIBRATED_TOOLCHAIN="1.98.1/48a229ceaefd4985c50990b14116b6d856af0985"
PAIR_CALIBRATED_FLAGS="-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=6"
PAIR_SNAPSHOT="433a0ed47d01da1cf40b947f0e5d5e14476ff0e6"
PAIR_CALIBRATION_RUNS="16"
PAIR_DRIFT_SAFETY_FACTOR="1.25"
PAIR_SMT_WINDOW="0.2"
PAIR_SMT_BUSY_THRESHOLD="0.05"
PAIR_CHRT=""
PAIR_UNSTABLE_TARGET_RUNS="uncalibrated"
BASELINE_RUNS="5"
BASELINE_ROUNDS="1"

# Resolve pinned benchmark core: prefer ETALE_CORE, fall back to legacy FEC_GOLDEN_CORE.
resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -z "${core}" ]]; then
        echo "error: ETALE_CORE is not set (run benchmarks under etale-bench on a compute node)" >&2
        return 1
    fi
    # Export both so downstream Python scripts expecting either variable see it.
    export ETALE_CORE="${core}"
    export FEC_GOLDEN_CORE="${core}"
    printf '%s\n' "${core}"
}
