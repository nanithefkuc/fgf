#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

mode="${1:-help}"
shift || true

target_dir="${CARGO_TARGET_DIR:-target}"

case "${mode}" in
    help|-h|--help)
        cat <<'EOF'
Usage: just bench <mode> [args...]

Modes:
  pair [args...]              Paired before/after operations bench (benches/bench_pair.py)
  baseline [args...]          Standalone descriptive breadth/bulk snapshot
  comp <gf|gdl|m31|gf16> ...  5-round interleaved competitor campaign
  publish [args...]           Render or --verify BENCHMARKS.md & charts
  threshold-scan              Test and regenerate threshold inventory
  route-probe <tier> ...      Observe per-row compiler-mapped kernel functions
  coverage-map <tier> ...     Instrumented coverage map of operations bench
  placement-check             Unit tests for placement distributions & publisher
  placement-build             Build operations harness with calibrated toolchain
  call-sites-update           Rewrite benches/call_sites.json from current sources
  build <bench-name>          Build one bench target and record its executable path
  save [name] [args...]       Save Criterion baseline (`before`)
  compare [name] [args...]    Compare against Criterion baseline (`before`)
EOF
        ;;
    baseline)
        resolve_bench_core >/dev/null
        exec python3 benches/bench_baseline.py \
            --snapshot "${PAIR_SNAPSHOT}" \
            --runs "${BASELINE_RUNS}" \
            --rounds "${BASELINE_ROUNDS}" \
            --features "${PAIR_FEATURES}" \
            --rustflags "${PAIR_ALIGN}" \
            --smt-window "${PAIR_SMT_WINDOW}" \
            --smt-busy-threshold "${PAIR_SMT_BUSY_THRESHOLD}" \
            --chrt "${PAIR_CHRT}" \
            "$@"
        ;;
    pair)
        resolve_bench_core >/dev/null
        exec python3 benches/bench_pair.py \
            --snapshot "${PAIR_SNAPSHOT}" \
            --route-toolchain "${API_NIGHTLY}" \
            --runs "${PAIR_RUNS}" \
            --drift-cap "${PAIR_DRIFT_CAP}" \
            --rounds "${PAIR_ROUNDS}" \
            --delta "${PAIR_DELTA}" \
            --gamma "${PAIR_GAMMA}" \
            --features "${PAIR_FEATURES}" \
            --rustflags "${PAIR_ALIGN}" \
            --calibrated-hosts "${PAIR_CALIBRATED_HOSTS}" \
            --calibrated-tiers "${PAIR_CALIBRATED_TIERS}" \
            --calibrated-toolchain "${PAIR_CALIBRATED_TOOLCHAIN}" \
            --calibrated-flags "${PAIR_CALIBRATED_FLAGS}" \
            --calibration-runs "${PAIR_CALIBRATION_RUNS}" \
            --drift-safety-factor "${PAIR_DRIFT_SAFETY_FACTOR}" \
            --smt-window "${PAIR_SMT_WINDOW}" \
            --smt-busy-threshold "${PAIR_SMT_BUSY_THRESHOLD}" \
            --chrt "${PAIR_CHRT}" \
            --unstable-target-runs "${PAIR_UNSTABLE_TARGET_RUNS}" \
            --policy-json "{\"runs\":\"${PAIR_RUNS}\",\"drift_cap\":\"${PAIR_DRIFT_CAP}\",\"rounds\":\"${PAIR_ROUNDS}\",\"delta\":\"${PAIR_DELTA}\",\"gamma\":\"${PAIR_GAMMA}\",\"calibrated_hosts\":\"${PAIR_CALIBRATED_HOSTS}\",\"calibrated_tiers\":\"${PAIR_CALIBRATED_TIERS}\",\"calibrated_toolchain\":\"${PAIR_CALIBRATED_TOOLCHAIN}\",\"calibrated_flags\":\"${PAIR_CALIBRATED_FLAGS}\",\"smt_window\":\"${PAIR_SMT_WINDOW}\",\"smt_busy_threshold\":\"${PAIR_SMT_BUSY_THRESHOLD}\",\"chrt\":\"${PAIR_CHRT}\",\"unstable_target_runs\":\"${PAIR_UNSTABLE_TARGET_RUNS}\"}" \
            "$@"
        ;;
    comp)
        family="${1:?usage: just bench comp <gf|gdl|m31|gf16> [args...]}"
        shift || true
        core=$(resolve_bench_core)
        pin=(taskset -c "${core}")
        case "${family}" in
            gf)
                pkg-config --modversion libisal >/dev/null || { echo "libisal not found via pkg-config" >&2; exit 1; }
                command -v go >/dev/null || { echo "go not found in PATH" >&2; exit 1; }
                cargo build --release --manifest-path benches/compare/gf8/Cargo.toml
                cargo build --release --manifest-path benches/compare/gf16/Cargo.toml
                units=(self trio gf16)
                ;;
            gdl|m31)
                RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path benches/compare/prime/Cargo.toml --features fgf/simd512
                units=(self prime)
                ;;
            gf16)
                cargo build --release --manifest-path benches/compare/gf16/Cargo.toml
                units=(gf16)
                pin=(chrt --idle 0 taskset -c "${core}")
                ;;
            *)
                printf 'unsupported_family family=%s\n' "${family}" >&2
                exit 2
                ;;
        esac
        echo "pinned to core ${core}"
        for run in 1 2 3 4 5; do
            echo "== round ${run}"
            printf '%s\n' "${units[@]}" | shuf | while read -r unit; do
                echo "-- round ${run} unit ${unit}"
                case "${unit}" in
                    self)
                        "${pin[@]}" cargo bench --all-features --bench operations -- --time --rounds 1 --family "${family}"
                        if [[ "${family}" == gf ]]; then
                            "${pin[@]}" cargo bench --all-features --bench compare
                        fi
                        ;;
                    trio) "${pin[@]}" "${CARGO_TARGET_DIR:-benches/compare/gf8/target}/release/fgf-bench-trio" ;;
                    gf16) "${pin[@]}" "${CARGO_TARGET_DIR:-benches/compare/gf16/target}/release/fgf-gf16-bench" "$@" ;;
                    prime) "${pin[@]}" "${CARGO_TARGET_DIR:-benches/compare/prime/target}/release/fgf-bench-prime" "${family}" ;;
                esac
            done
        done
        ;;
    publish)
        exec python3 benches/publish.py "$@"
        ;;
    threshold-scan)
        inventory="${FGF_THRESHOLD_INVENTORY:-${target_dir}/threshold-inventory/inventory.json}"
        scan_dir="$(dirname "${inventory}")"
        mkdir -p "${scan_dir}"
        if [[ -n "${FGF_THRESHOLD_INVENTORY:-}" && -f "${scan_dir}/scan.py" ]]; then
            [[ -f "${scan_dir}/test_scan.py" ]] || { printf 'test_scan.py missing beside %s\n' "${scan_dir}/scan.py" >&2; exit 2; }
            python3 -m unittest discover -s "${scan_dir}" -p 'test_scan.py'
            scanner="${scan_dir}/scan.py"
        else
            python3 -m unittest discover -s benches -p 'test_threshold_scan.py'
            scanner="benches/threshold_scan.py"
        fi
        exec python3 "${scanner}" --root . --out "${inventory}" \
            --md "${scan_dir}/inventory.md" --positions "${scan_dir}/positions.json"
        ;;
    route-probe)
        tier="${1:?usage: just bench route-probe <tier> [args...]}"
        shift || true
        exec python3 benches/route_probe.py --tier "${tier}" --toolchain "${API_NIGHTLY}" "$@"
        ;;
    coverage-map)
        tier="${1:?usage: just bench coverage-map <tier> [args...]}"
        shift || true
        if [[ -n "${FGF_THRESHOLD_INVENTORY:-}" ]]; then
            inventory="${FGF_THRESHOLD_INVENTORY}"
            scan_dir="$(dirname "${inventory}")"
            scanner=$([[ -f "${scan_dir}/scan.py" ]] && echo "${scan_dir}/scan.py" || echo "benches/threshold_scan.py")
        else
            inventory="${target_dir}/threshold-inventory/inventory.json"
            scanner="benches/threshold_scan.py"
            mkdir -p "$(dirname "${inventory}")"
            python3 "${scanner}" --root . --out "${inventory}" \
                --positions "$(dirname "${inventory}")/positions.json"
        fi
        "$(dirname "$0")/api.sh" registry-check
        exec python3 benches/coverage_map.py \
            --tier "${tier}" --inventory "${inventory}" --scan "${scanner}" \
            --toolchain "${API_NIGHTLY}" "$@"
        ;;
    placement-check)
        python3 -m unittest discover -s benches -p 'test_placement.py'
        python3 -m unittest discover -s benches -p 'test_bench_pair.py'
        python3 -m unittest discover -s benches -p 'test_publish.py'
        ;;
    placement-build)
        tc="${PAIR_CALIBRATED_TOOLCHAIN}"
        RUSTFLAGS="${PAIR_ALIGN}" RUSTUP_TOOLCHAIN="${tc%%/*}" "$0" build operations
        ;;
    call-sites-update)
        exec "$(dirname "$0")/api.sh" call-sites-update
        ;;
    build)
        name="${1:?usage: just bench build <bench-name>}"
        mkdir -p "${target_dir}/fgf-bench"
        cargo bench --all-features --bench "${name}" --no-run --message-format=json-render-diagnostics |
            jq -ers --arg name "${name}" \
                '[.[] | select(.reason == "compiler-artifact" and .target.name == $name and .target.kind == ["bench"] and .executable != null)] | if length == 1 then .[0].executable else error("expected one benchmark executable") end' \
                >"${target_dir}/fgf-bench/${name}.path"
        ;;
    save|compare)
        core=$(resolve_bench_core)
        name="${1:-}"
        shift || true
        select=()
        [[ -n "${name}" ]] && select=(--bench "${name}")
        flag=$([[ "${mode}" == save ]] && echo "--save-baseline" || echo "--baseline")
        exec taskset -c "${core}" cargo bench --all-features "${select[@]}" -- "${flag}" before "$@"
        ;;
    *)
        printf 'bench.sh: unknown mode "%s" (run `just bench help`)\n' "${mode}" >&2
        exit 2
        ;;
esac
