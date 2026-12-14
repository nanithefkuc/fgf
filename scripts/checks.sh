#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

cmd="${1:-doctor}"
shift || true

run_miri_gfni() {
    (
        export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3 -C target-feature=+gfni,+vaes,+vpclmulqdq"
        export MIRIFLAGS="-Zmiri-disable-isolation"
        for args in "${MIRI_GFNI[@]}"; do
            echo "── cargo +nightly miri test ${args}"
            # shellcheck disable=SC2086
            cargo +nightly miri test ${args}
        done
    )
}

run_miri_v5() {
    (
        export MIRIFLAGS="-Zmiri-disable-isolation"
        for args in "${MIRI_V5[@]}"; do
            echo "── cargo +nightly miri test ${args}"
            # shellcheck disable=SC2086
            cargo +nightly miri test ${args}
        done
    )
}

case "${cmd}" in
    doctor)
        status=0
        check() {
            if "${@:2}" >/dev/null 2>&1; then
                printf '  ok      %s\n' "$1"
            else
                printf '  MISSING %s\n' "$1"
                status=1
            fi
        }
        echo "${CRATE} tooling:"
        check "just"                      just --version
        check "cargo"                     cargo --version
        check "rustfmt"                   cargo fmt --version
        check "clippy"                    cargo clippy --version
        check "cargo-llvm-cov"            cargo llvm-cov --version
        check "cargo-nextest"             cargo nextest --version
        check "msrv toolchain ${MSRV}"    rustup run "${MSRV}" cargo --version
        check "nightly miri"              cargo +nightly miri --version
        check "jq"                        jq --version
        check "python3"                   python3 --version
        check "taskset"                   taskset --version
        core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
        if [[ -n "${core}" ]]; then
            printf '  ok      ETALE_CORE=%s\n' "${core}"
        else
            printf '  unset   ETALE_CORE (set automatically on etale compute nodes)\n'
        fi
        exit "${status}"
        ;;
    deps)
        allowed=$(printf '%s\n' ${EXTERNAL} ${ECOSYSTEM} "${CRATE}" | sort -u)
        tree=$(cargo tree -e normal --all-features --depth 1 --prefix none 2>/dev/null) || {
            echo "cargo tree could not resolve --all-features" >&2
            exit 1
        }
        found=$(echo "${tree}" | awk 'NF {print $1}' | sed 's/^[^a-zA-Z0-9_-]*//' | sort -u)
        extra=$(comm -23 <(echo "${found}") <(echo "${allowed}"))
        if [[ -n "${extra}" ]]; then
            echo "unapproved runtime dependencies:" >&2
            echo "${extra}" >&2
            exit 1
        fi
        echo "runtime dependency set is within the allowlist"
        ;;
    miri)
        run_miri_gfni
        run_miri_v5
        ;;
    miri-gfni)
        run_miri_gfni
        ;;
    miri-v5)
        run_miri_v5
        ;;
    compile-fail)
        rlib_of() {
            cargo +"${MSRV}" build --lib "$@" --message-format=json |
                jq -rs '[.[] | select(.reason == "compiler-artifact" and .target.name == "fgf") | .filenames[]? | select(endswith(".rlib"))] | first // empty'
        }
        scratch=$(mktemp -d)
        trap 'rm -rf "${scratch}"' EXIT
        rlib_all_src=$(rlib_of --all-features)
        [[ -n "${rlib_all_src}" ]] || { echo "compile-fail: all-features fgf rlib not found" >&2; exit 1; }
        rlib_all="${scratch}/libfgf-all.rlib"
        cp "${rlib_all_src}" "${rlib_all}"

        rlib_stable_src=$(rlib_of --no-default-features --features "${API_STABLE_FEATURES}")
        [[ -n "${rlib_stable_src}" ]] || { echo "compile-fail: stable-maximal fgf rlib not found" >&2; exit 1; }
        rlib_stable="${scratch}/libfgf-stable.rlib"
        cp "${rlib_stable_src}" "${rlib_stable}"

        deps_dir="${CARGO_TARGET_DIR:-target}/debug/deps"
        failures=0
        run_case() {
            local idx="$1" config="$2" rlib="$3" snippet="$4"
            local out_dir="${scratch}/out_${idx}"
            local log_file="${scratch}/case_${idx}.log"
            local rc_file="${scratch}/case_${idx}.rc"
            mkdir -p "${out_dir}"
            local header fragment code="" reject="" err directive
            header=$(head -n 1 "${snippet}")
            case "${header}" in
                "// expect-rejection") fragment="" ;;
                "// expect: "*) fragment="${header##*expect: }" ;;
                *)
                    echo "compile-fail: ${snippet}: missing expectation header" >"${log_file}"
                    echo 2 >"${rc_file}"
                    return
                    ;;
            esac
            for directive in "$(sed -n '2p' "${snippet}")" "$(sed -n '3p' "${snippet}")"; do
                case "${directive}" in
                    "// expect-code: "*) code="${directive##*expect-code: }" ;;
                    "// reject: "*) reject="${directive##*reject: }" ;;
                esac
            done
            if err=$(rustc +"${MSRV}" --edition 2024 --crate-type lib --extern fgf="${rlib}" -L dependency="${deps_dir}" --out-dir "${out_dir}" "${snippet}" 2>&1); then
                echo "compile-fail: FAIL [${config}] ${snippet} compiled successfully" >"${log_file}"
                echo 1 >"${rc_file}"
            elif grep -qE -- 'error\[E0603\]: module `[^`]+` is private' <<<"${err}"; then
                echo "compile-fail: FAIL [${config}] ${snippet}: rejected for a private module path" >"${log_file}"
                echo 1 >"${rc_file}"
            elif [[ -n "${fragment}" ]] && ! grep -qF -- "${fragment}" <<<"${err}"; then
                echo "compile-fail: FAIL [${config}] ${snippet} expected fragment: ${fragment}" >"${log_file}"
                echo 1 >"${rc_file}"
            elif [[ -n "${code}" ]] && ! grep -qF -- "error[${code}]" <<<"${err}"; then
                echo "compile-fail: FAIL [${config}] ${snippet} expected code: ${code}" >"${log_file}"
                echo 1 >"${rc_file}"
            elif [[ -n "${reject}" ]] && grep -qF -- "${reject}" <<<"${err}"; then
                echo "compile-fail: FAIL [${config}] ${snippet} forbidden fragment present: ${reject}" >"${log_file}"
                echo 1 >"${rc_file}"
            elif [[ -z "${fragment}" ]] && grep -qE -- 'error\[E(0405|0412|0422|0423|0425|0432|0433)\]' <<<"${err}"; then
                echo "compile-fail: FAIL [${config}] ${snippet}: rejected for an unresolved name" >"${log_file}"
                echo 1 >"${rc_file}"
            else
                echo "compile-fail: ok [${config}] $(basename "${snippet}")" >"${log_file}"
                echo 0 >"${rc_file}"
            fi
        }
        jobs_limit=$(nproc 2>/dev/null || echo 4)
        idx=0
        running=0
        queue_case() {
            idx=$((idx + 1))
            run_case "${idx}" "$1" "$2" "$3" &
            running=$((running + 1))
            if (( running >= jobs_limit )); then
                wait -n || true
                running=$((running - 1))
            fi
        }
        for snippet in tests/compile_fail/*.rs; do
            queue_case all-features "${rlib_all}" "${snippet}"
        done
        for snippet in \
            tests/compile_fail/sealed_*.rs \
            tests/compile_fail/row_hook_*.rs \
            tests/compile_fail/raw_*_without_proof.rs \
            tests/compile_fail/field_buffer_*.rs \
            tests/compile_fail/field_kernels_*.rs \
            tests/compile_fail/embedding_*.rs \
            tests/compile_fail/isomorphism_*.rs \
            tests/compile_fail/map_*.rs \
            tests/compile_fail/maps_*.rs \
            tests/compile_fail/image_error_*.rs \
            tests/compile_fail/range_error_*.rs
        do
            [[ -e "${snippet}" ]] || continue
            queue_case stable-maximal "${rlib_stable}" "${snippet}"
        done
        wait
        for ((i = 1; i <= idx; i++)); do
            rc=$(cat "${scratch}/case_${i}.rc")
            if [[ "${rc}" -eq 0 ]]; then
                cat "${scratch}/case_${i}.log"
            elif [[ "${rc}" -eq 2 ]]; then
                cat "${scratch}/case_${i}.log" >&2
                exit 1
            else
                cat "${scratch}/case_${i}.log" >&2
                failures=$((failures + 1))
            fi
        done
        [[ "${failures}" -eq 0 ]] || { echo "compile-fail: ${failures} case(s) failed" >&2; exit 1; }
        ;;
    msrv)
        cargo +"${MSRV}" check --locked --all-features --all-targets
        "$0" compile-fail
        cargo +"${MSRV}" test --all-features --test consumers
        ;;
    workspace)
        cargo test -p fgf-core -p fgf-macros
        ;;
    cross)
        for target in aarch64-unknown-linux-gnu wasm32-unknown-unknown; do
            cargo check --target "${target}" --no-default-features --features "${API_STABLE_FEATURES},internals" --lib
            cargo check --target "${target}" --lib
            cargo check --target "${target}" --no-default-features --lib
        done
        ;;
    aarch64-neon)
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}"
        bin=$(cargo test --target aarch64-unknown-linux-gnu --no-default-features --features "${API_STABLE_FEATURES},internals" --test v5_aarch64_neon --no-run --message-format=json-render-diagnostics \
            | jq -rs '[.[] | select(.reason == "compiler-artifact" and .target.name == "v5_aarch64_neon" and .executable != null) | .executable] | last')
        [[ -n "${bin}" ]] || { echo "aarch64-neon: executable not found" >&2; exit 1; }
        qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max "${bin}"
        SIMD_BACKEND=neon qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max "${bin}"
        SIMD_BACKEND=scalar qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max "${bin}"
        ;;
    aarch64-sve2)
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}"
        bin=$(cargo +nightly test --target aarch64-unknown-linux-gnu --features sve2,internals --test v5_aarch64_sve2 --no-run --message-format=json-render-diagnostics \
            | jq -rs '[.[] | select(.reason == "compiler-artifact" and .target.name == "v5_aarch64_sve2" and .executable != null) | .executable] | last')
        [[ -n "${bin}" ]] || { echo "aarch64-sve2: executable not found" >&2; exit 1; }
        for vl in 128 256 512; do
            echo "── qemu-aarch64 -cpu max,sve${vl}=on"
            qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu "max,sve${vl}=on" "${bin}" --nocapture
        done
        for tier in neon_aes neon scalar; do
            echo "── SIMD_BACKEND=${tier}"
            SIMD_BACKEND="${tier}" qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max "${bin}" --nocapture
        done
        ;;
    examples)
        all=(field_arithmetic shard_recovery streaming_encode binary_syndrome extension_fields embeddings prime_vectors generic_prime custom_extensions basis_maps packed_no_alloc)
        portable=(field_arithmetic binary_syndrome extension_fields embeddings custom_extensions basis_maps packed_no_alloc)
        all_flags=()
        for name in "${all[@]}"; do all_flags+=(--example "${name}"); done
        portable_flags=()
        for name in "${portable[@]}"; do portable_flags+=(--example "${name}"); done
        cargo build "${all_flags[@]}"
        for name in "${all[@]}"; do cargo run --example "${name}"; done
        cargo build "${all_flags[@]}" --no-default-features --features alloc
        for name in "${all[@]}"; do cargo run --example "${name}" --no-default-features --features alloc; done
        cargo build "${portable_flags[@]}" --no-default-features
        for name in "${portable[@]}"; do cargo run --example "${name}" --no-default-features; done
        ;;
    gather32)
        rustup target add i686-unknown-linux-gnu
        export RUSTFLAGS="${RUSTFLAGS:-} -C overflow-checks=off"
        export FGF_REQUIRE_WRAPPING=1
        cargo check --release --target i686-unknown-linux-gnu --all-features --all-targets
        cargo check --release --target i686-unknown-linux-gnu --all-targets
        for args in "--no-default-features" "--features internals"; do
            echo "── i686 release gather_validation ${args}"
            # shellcheck disable=SC2086
            listed=$(cargo test --release --target i686-unknown-linux-gnu ${args} --test gather_validation -- --list)
            grep -Fxq 'overflowing_offset_rejects_before_mutation_on_32_bit: test' <<<"${listed}" || {
                printf 'i686_overflow_regression_missing features=%s\n' "${args}" >&2
                exit 1
            }
            # shellcheck disable=SC2086
            cargo test --release --target i686-unknown-linux-gnu ${args} --test gather_validation
            # shellcheck disable=SC2086
            cargo run --release --target i686-unknown-linux-gnu ${args} --example backend_report -- scalar
        done
        ;;
    comparisons)
        for manifest in benches/compare/*/Cargo.toml; do
            echo "comparisons-check: ${manifest%/Cargo.toml}"
            cargo check --manifest-path "${manifest}" --all-targets
        done
        ;;
    package)
        allow_dev_git=0
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --allow-dev-git)
                    allow_dev_git=1
                    shift
                    ;;
                *)
                    printf 'checks.sh package: unknown option "%s"\n' "$1" >&2
                    exit 2
                    ;;
            esac
        done
        scratch=$(mktemp -d /tmp/fgf-package-check.XXXXXXXX)
        trap 'rm -rf "${scratch}"' EXIT
        mkdir "${scratch}/source" "${scratch}/pkg-core" "${scratch}/pkg-macros" "${scratch}/pkg-fgf" "${scratch}/target"
        tar --exclude=.git --exclude=target --exclude=bench-records --exclude=__pycache__ --exclude=.lucid --exclude=.plans -cf - . \
            | tar -xf - -C "${scratch}/source"
        export CARGO_TARGET_DIR="${scratch}/target"
        (cd "${scratch}/source" && cargo package -p fgf-core --allow-dirty --no-verify)
        core_archives=("${scratch}/target/package"/fgf-core-*.crate)
        [[ "${#core_archives[@]}" -eq 1 ]] || { printf 'package_core_archive_count count=%s\n' "${#core_archives[@]}" >&2; exit 1; }
        if tar -tf "${core_archives[0]}" | grep -qE '(\.plans|\.lucid|/tests/)'; then
            echo "package-check: private directory leaked into fgf-core archive" >&2
            exit 1
        fi
        tar -xf "${core_archives[0]}" -C "${scratch}/pkg-core"
        core_dir=("${scratch}/pkg-core"/*)
        (cd "${core_dir[0]}" && cargo +"${MSRV}" check --all-features --all-targets)

        (cd "${scratch}/source" && cargo package -p fgf-macros --allow-dirty --no-verify --exclude-lockfile)
        macros_archives=("${scratch}/target/package"/fgf-macros-*.crate)
        [[ "${#macros_archives[@]}" -eq 1 ]] || { printf 'package_macros_archive_count count=%s\n' "${#macros_archives[@]}" >&2; exit 1; }
        if tar -tf "${macros_archives[0]}" | grep -qE '(\.plans|\.lucid|/tests/)'; then
            echo "package-check: private directory leaked into fgf-macros archive" >&2
            exit 1
        fi
        tar -xf "${macros_archives[0]}" -C "${scratch}/pkg-macros"
        macros_dir=("${scratch}/pkg-macros"/*)
        cat >"${scratch}/Cargo.toml" <<EOF
[workspace]
members = ["pkg-core/$(basename "${core_dir[0]}")", "pkg-macros/$(basename "${macros_dir[0]}")"]
resolver = "3"

[patch.crates-io]
fgf-core = { path = "${core_dir[0]}" }
EOF
        (cd "${scratch}" && cargo +"${MSRV}" check -p fgf-core -p fgf-macros --all-features --all-targets)

        if [[ "${allow_dev_git}" -eq 1 ]] && (cd "${scratch}/source" && python3 -c '
import sys, tomllib
with open("Cargo.toml", "rb") as f:
    data = tomllib.load(f)
version = data.get("package", {}).get("version", "")
deps = data.get("dependencies", {})
has_unversioned_git = any(
    isinstance(spec, dict) and bool(spec.get("git")) and not spec.get("version")
    for spec in deps.values()
)
sys.exit(0 if ("-alpha" in version and has_unversioned_git) else 1)
'); then
            echo "package-check: fgf .crate archival deferred while -alpha carries dev git dependencies"
            (
                cd "${scratch}/source"
                cargo +"${MSRV}" check -p fgf --all-features --all-targets
                for name in custom_extensions basis_maps packed_no_alloc; do
                    cargo +"${MSRV}" run -p fgf --example "${name}" --no-default-features
                done
            )
        else
            (cd "${scratch}/source" && cargo package -p fgf --allow-dirty --no-verify --exclude-lockfile)
            archives=("${scratch}/target/package"/fgf-[0-9]*.crate)
            [[ "${#archives[@]}" -eq 1 ]] || { printf 'package_archive_count count=%s\n' "${#archives[@]}" >&2; exit 1; }
            if tar -tf "${archives[0]}" | grep -qE '(/benches/compare/|\.plans|\.lucid|/tests/)'; then
                echo "package-check: excluded directory leaked into fgf archive" >&2
                exit 1
            fi
            tar -xf "${archives[0]}" -C "${scratch}/pkg-fgf"
            fgf_dir=("${scratch}/pkg-fgf"/*)
            cat >"${scratch}/Cargo.toml" <<EOF
[workspace]
members = ["pkg-core/$(basename "${core_dir[0]}")", "pkg-macros/$(basename "${macros_dir[0]}")", "pkg-fgf/$(basename "${fgf_dir[0]}")"]
resolver = "3"

[patch.crates-io]
fgf-core = { path = "${core_dir[0]}" }
fgf-macros = { path = "${macros_dir[0]}" }
EOF
            (
                cd "${scratch}"
                cargo +"${MSRV}" check -p fgf --all-features --all-targets
                for name in custom_extensions basis_maps packed_no_alloc; do
                    cargo +"${MSRV}" run -p fgf --example "${name}" --no-default-features
                done
            )
        fi
        ;;
    publish)
        mode="${1:-}"
        crate_dir="$(pwd)"
        dirty=$(git status --porcelain -- . ':(exclude)Cargo.lock' 2>/dev/null || true)
        if [[ -n "${dirty}" ]]; then
            printf 'refusing to publish: working tree has changes\n%s\n' "${dirty}" >&2
            exit 1
        fi
        staging=""
        cleanup() {
            [[ -n "${staging}" ]] && rm -rf "${staging}"
            git -C "${crate_dir}" checkout HEAD -- Cargo.lock 2>/dev/null || true
        }
        trap cleanup EXIT
        git -C "${crate_dir}" checkout HEAD -- Cargo.lock 2>/dev/null || true
        cargo package -p "${CRATE}" --allow-dirty
        archive=$(ls -t "${CARGO_TARGET_DIR:-target}/package"/*.crate | head -1)
        staging=$(mktemp -d)
        tar xf "${archive}" -C "${staging}"
        cd "${staging}"/*/
        rm -f Cargo.toml.orig
        # shellcheck disable=SC2086
        cargo publish ${mode} --allow-dirty
        ;;
    isa-accept)
        expected="${1:?usage: checks.sh isa-accept <TIER> [REGISTRY]}"
        registry="${2:-}"
        case "${expected}" in
            v4x|v3_gfni_crypto|v3|v2|scalar) ;;
            *) printf 'unsupported_acceptance_tier tier=%s\n' "${expected}" >&2; exit 2 ;;
        esac
        if [[ -n "${registry}" ]]; then
            [[ -f "${registry}" ]] || { printf 'isa-accept: registry artifact %s is missing\n' "${registry}" >&2; exit 1; }
            API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" \
                python3 api/kernel_registry.py check-identity "${registry}" --target "${KR_TARGET}"
            echo "isa-accept: registry artifact identity verified"
        else
            "$(dirname "$0")/api.sh" registry-check
            registry="${KR_DIR}/registry.json"
        fi
        export SIMD_BACKEND="${expected}"
        export FGF_REQUIRE_TIER="${expected}"
        bin=$(cargo build --all-features --example backend_report --message-format=json-render-diagnostics \
            | jq -rs '[.[] | select(.executable != null) | .executable] | last')
        reported=$("${bin}" "${expected}")
        printf '%s\n' "${reported}"
        for field in gf8b gf8d gf16b; do
            grep -Fxq "backend ${field}=${expected}" <<<"${reported}" || {
                printf 'isa_field_mismatch field=%s expected=%s\n' "${field}" "${expected}" >&2
                exit 1
            }
        done
        audit() {
            local resolved
            resolved=$(sed -n 's/^actual=//p' <<<"$1")
            [[ -n "${resolved}" ]] || { printf 'isa_accept_unresolved_backend report:\n%s\n' "$1" >&2; exit 1; }
            API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" \
                python3 api/kernel_registry.py audit "${registry}" \
                --floor "${expected}" --actual "${resolved}" --log "$2"
        }
        log=$(mktemp)
        trap 'rm -f "${log}"' EXIT
        cargo test --all-features --lib --tests -- --nocapture 2>&1 | tee "${log}"
        audit "${reported}" "${log}"
        for tier in ${TIERS}; do
            printf 'ISA_REQUEST\t%s\n' "${tier}"
            iter_report=$(SIMD_BACKEND="${tier}" "${bin}")
            printf '%s\n' "${iter_report}"
            SIMD_BACKEND="${tier}" cargo test --all-features --lib --tests -- --nocapture 2>&1 | tee "${log}"
            audit "${iter_report}" "${log}"
        done
        ;;
    benchmark-check)
        python3 -m unittest discover -s benches -p 'test_*.py'
        bin=$(cargo build --release --all-features --bench surfaces --message-format=json-render-diagnostics \
            | jq -rs '[.[] | select(.executable != null) | .executable] | last')
        scratch=$(mktemp -d)
        trap 'rm -rf "${scratch}"' EXIT
        "${bin}" --check | tee "${scratch}/check.log"
        cargo +"${API_NIGHTLY}" rustdoc --all-features --lib -- -Z unstable-options --output-format json
        python3 benches/check_surfaces.py --rustdoc "${CARGO_TARGET_DIR:-target}/doc/fgf.json" --check-log "${scratch}/check.log"
        ;;
    benchmark-check-native)
        cargo build --release --manifest-path benches/compare/gf16/Cargo.toml
        bin="${CARGO_TARGET_DIR:-benches/compare/gf16/target}/release/fgf-gf16-bench"
        "${bin}" --presentations --check
        "${bin}" --check
        ;;
    *)
        printf 'checks.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
