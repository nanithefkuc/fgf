# Standalone `fgf` tooling. Run `just --list` for the public surface.
# Heavy multi-step logic lives in `scripts/`; normal `cargo` commands are fine
# for fast inner-loop work.

set shell := ["bash", "-uc"]

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @scripts/checks.sh doctor

# Run tests on the host's best backend, or `just test tiers` for every tier.
[positional-arguments]
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    source scripts/common.sh
    has_nextest=0
    command -v cargo-nextest >/dev/null 2>&1 && has_nextest=1
    if [[ "${1:-}" == "tiers" ]]; then
        shift
        if [[ $# -eq 0 ]] && [[ "${has_nextest}" == 1 ]]; then
            cargo nextest run --all-features
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier}"
                SIMD_BACKEND="${tier}" cargo nextest run --all-features
            done
            cargo test --doc --all-features
        else
            cargo test --all-features --lib --tests "$@"
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier}"
                SIMD_BACKEND="${tier}" cargo test --all-features --lib --tests "$@"
            done
            if [[ "$*" != *"--test"* && "$*" != *"--lib"* ]]; then
                cargo test --doc --all-features "$@"
            fi
        fi
    elif [[ $# -eq 0 ]] && [[ "${has_nextest}" == 1 ]]; then
        cargo nextest run --all-features
        cargo test --doc --all-features
    else
        cargo test --all-features "$@"
    fi

# Run PR validation gate (`all`), or one check (lint, doc, deps, workspace, features, miri, coverage, api, msrv, ...).
validate CHECK="all" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate workspace
            just validate doc
            cargo test
            cargo test --doc --no-default-features
            cargo test --doc --all-features
            just validate coverage
            echo "fgf: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --all-features -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --no-default-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        doc-stable)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            ;;
        deps)
            scripts/checks.sh deps
            ;;
        workspace)
            scripts/checks.sh workspace
            ;;
        features)
            cargo test --no-default-features
            cargo test --no-default-features --features alloc
            cargo clippy --no-default-features --features alloc --all-targets -- -D warnings
            cargo test
            cargo test --all-features
            ;;
        features-internals)
            cargo check --all-targets --no-default-features
            cargo check --all-targets --no-default-features --features internals
            cargo check --all-targets --no-default-features --features alloc,internals
            cargo check --all-targets --no-default-features --features std,internals
            cargo check --all-targets
            cargo check --all-targets --features simd512
            cargo check --all-targets --all-features
            ;;
        miri)
            scripts/checks.sh miri
            ;;
        miri-gfni)
            scripts/checks.sh miri-gfni
            ;;
        miri-v5)
            scripts/checks.sh miri-v5
            ;;
        coverage)
            scripts/coverage.sh run
            ;;
        coverage-html)
            scripts/coverage.sh html
            ;;
        coverage-native)
            scripts/coverage.sh native
            ;;
        api)
            scripts/api.sh check
            ;;
        api-semver)
            scripts/api.sh semver {{ARGS}}
            ;;
        registry)
            scripts/api.sh registry-check
            ;;
        msrv)
            scripts/checks.sh msrv
            ;;
        examples)
            scripts/checks.sh examples
            ;;
        cross)
            scripts/checks.sh cross
            ;;
        aarch64-neon)
            scripts/checks.sh aarch64-neon
            ;;
        aarch64-sve2)
            scripts/checks.sh aarch64-sve2
            ;;
        comparisons)
            scripts/checks.sh comparisons
            ;;
        gather32)
            scripts/checks.sh gather32
            ;;
        benchmarks)
            scripts/checks.sh benchmark-check
            ;;
        benchmarks-native)
            scripts/checks.sh benchmark-check-native
            ;;
        package)
            scripts/checks.sh package
            ;;
        package-api)
            scripts/api.sh package-api
            ;;
        publish-dry)
            scripts/checks.sh publish --dry-run
            ;;
        isa)
            scripts/checks.sh isa-accept {{ARGS}}
            ;;
        release)
            just validate all
            just validate miri
            just validate features-internals
            just validate features
            just validate msrv
            just validate cross
            just validate doc-stable
            just validate comparisons
            just validate gather32
            just validate examples
            just validate benchmarks
            just validate benchmarks-native
            just validate package
            just validate api
            just validate registry
            just validate package-api
            scripts/api.sh semver-release
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc doc-stable deps workspace features features-internals miri miri-gfni miri-v5 coverage coverage-html coverage-native api api-semver registry msrv examples cross aarch64-neon aarch64-sve2 comparisons gather32 benchmarks benchmarks-native package package-api publish-dry isa release\n' >&2
            exit 2
            ;;
    esac

# Run crate benchmarks (run `just bench help` for modes; use under `etale-bench`).
bench MODE="help" *ARGS:
    @scripts/bench.sh "{{MODE}}" {{ARGS}}

# Rewrite committed api/ inventory (run only inside an authorized API change).
api-update:
    @scripts/api.sh update

# ── Private CI helpers (hidden from `just --list`) ───────────────────────────

[private]
_cover-shard SHARD:
    @scripts/coverage.sh shard "{{SHARD}}"

[private]
_cover-merge:
    @scripts/coverage.sh merge
