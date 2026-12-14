#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

target_dir="${CARGO_TARGET_DIR:-target}"
cov_scope_file="${target_dir}/cov-scope"
cov_target_dir="${target_dir}/llvm-cov-target"

# Coverage scope resolution. Provisioned opt-in selects the scope; the probe
# verifies eligibility; the scope never switches silently. $1 = a forced
# scope name for the CI-path commands, or "" to read FGF_COVERAGE_SCOPE
# (default full-isa). Sets COV_SCOPE_NAME/TIER/IGNORE/EXCLUDED/ROLE, prints
# the scope banner, and exits non-zero when the host cannot execute the
# scope's tier natively.
cov_resolve() {
    local forced="$1" scope actual
    if [[ -n "${SIMD_BACKEND:-}" ]]; then
        printf 'cover: SIMD_BACKEND is set; coverage runs manage SIMD_BACKEND per pass -- unset it\n' >&2
        exit 2
    fi
    scope="${forced:-${FGF_COVERAGE_SCOPE:-full-isa}}"
    case "${scope}" in
        full-isa)
            COV_SCOPE_NAME="full-isa"
            COV_SCOPE_TIER="${COV_TIER_FULL}"
            COV_SCOPE_IGNORE="${COV_IGNORE_FULL}"
            COV_SCOPE_EXCLUDED="dispatch"
            COV_SCOPE_ROLE="CI-scope (comparable)"
            ;;
        gfni-native)
            COV_SCOPE_NAME="gfni-native"
            COV_SCOPE_TIER="${COV_TIER_GFNI_NATIVE}"
            COV_SCOPE_IGNORE="${COV_IGNORE_GFNI_NATIVE}"
            COV_SCOPE_EXCLUDED="avx512,dispatch"
            COV_SCOPE_ROLE="local-only (not CI-comparable)"
            ;;
        *)
            printf 'cover: unknown scope %s (expected: full-isa, gfni-native)\n' "${scope}" >&2
            exit 2
            ;;
    esac
    # Native eligibility probe: bypass an inherited emulating runner and
    # SIMD_BACKEND so the reported tier is what this host executes natively.
    actual="$(env -u SIMD_BACKEND -u CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER \
        cargo run --quiet --example backend_report --all-features \
        | sed -n 's/^actual=//p')"
    if [[ "${actual}" != "${COV_SCOPE_TIER}" ]]; then
        if [[ -z "${actual}" ]]; then
            printf 'cover: scope=%s could not resolve a native host tier (no actual= line)\n' "${COV_SCOPE_NAME}" >&2
        else
            printf 'cover: scope=%s requires native %s, but this host resolves %s\n' \
                "${COV_SCOPE_NAME}" "${COV_SCOPE_TIER}" "${actual}" >&2
            if [[ "${scope}" == "gfni-native" && "${actual}" == "v4x" ]]; then
                printf 'cover: this host now executes v4x -- unset FGF_COVERAGE_SCOPE for the full-ISA scope\n' >&2
            elif [[ "${scope}" == "full-isa" && "${actual}" == "v3_gfni_crypto" ]]; then
                printf 'cover: set FGF_COVERAGE_SCOPE=gfni-native on this host for the GFNI-scope local gate, or use a v4x host / CI\n' >&2
            fi
        fi
        exit 1
    fi
    printf 'coverage: scope=%s runner=native highest=%s\n' "${COV_SCOPE_NAME}" "${COV_SCOPE_TIER}"
}

# Tiers from the gate tier downward (TIERS is ordered v4x..scalar),
# inclusive; fails on an unknown gate tier.
cov_walk_tiers() {
    local gate="$1" tier started=0
    for tier in ${TIERS}; do
        if [[ "${tier}" == "${gate}" ]]; then started=1; fi
        if [[ "${started}" == 1 ]]; then printf '%s\n' "${tier}"; fi
    done
    if [[ "${started}" == 0 ]]; then return 1; fi
}

cover_runs() {
    export CARGO_PROFILE_TEST_OPT_LEVEL=0
    local run=(cargo llvm-cov nextest --no-report --no-tests=warn) tier
    cargo llvm-cov clean --workspace
    printf 'coverage: excluded=%s threshold=%s%% role=%s\n' \
        "${COV_SCOPE_EXCLUDED}" "${COV_MIN}" "${COV_SCOPE_ROLE}"
    printf '── auto pass (SIMD_BACKEND unset)\n'
    env -u SIMD_BACKEND FGF_REQUIRE_TIER="${COV_SCOPE_TIER}" "${run[@]}" --all-features
    while read -r tier; do
        printf '── SIMD_BACKEND=%s\n' "${tier}"
        SIMD_BACKEND="${tier}" FGF_REQUIRE_TIER="${tier}" "${run[@]}" --all-features -E "${COV_TIER_FILTER}"
    done < <(cov_walk_tiers "${COV_SCOPE_TIER}")
    printf '── no-default-features pass\n'
    env -u SIMD_BACKEND "${run[@]}" --no-default-features
    # Record the scope the collected profiles belong to, so `lcov` can export
    # a scope-qualified snapshot instead of relabeling cached profiles.
    mkdir -p "${target_dir}"
    printf 'COV_SCOPE_NAME=%s\n' "${COV_SCOPE_NAME}" > "${cov_scope_file}"
}

cover_identity() {
    local shard="$1"
    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        printf 'cover: the tree has uncommitted changes\n' >&2
        exit 1
    fi
    printf 'shard %s\ntree %s\n' "${shard}" "$(git rev-parse 'HEAD^{tree}')"
    rustc -vV
    cargo llvm-cov --version
    cargo nextest --version | sed -n 1p
    printf 'rustflags %s\n' "${RUSTFLAGS:-}"
}

cover_groups() {
    local report="$1" label="$2" ignore="$3"
    # A group is excluded from the gate iff its pattern string is contained
    # in the active ignore filter (the gate scopes are built from these lists).
    local s_gfni s_avx512 s_dispatch
    if [[ "${ignore}" == *"${COV_REPORT_GFNI}"* ]]; then s_gfni=excluded; else s_gfni=gated; fi
    if [[ "${ignore}" == *"${COV_REPORT_AVX512}"* ]]; then s_avx512=excluded; else s_avx512=gated; fi
    if [[ "${ignore}" == *"${COV_REPORT_DISPATCH}"* ]]; then s_dispatch=excluded; else s_dispatch=gated; fi
    python3 - "${report}" "${label}" \
        gfni "${COV_REPORT_GFNI}" "$s_gfni" \
        avx512 "${COV_REPORT_AVX512}" "$s_avx512" \
        dispatch "${COV_REPORT_DISPATCH}" "$s_dispatch" <<'PY'
import re, sys

report, label = sys.argv[1], sys.argv[2]
groups = {name: re.compile(pat) for name, pat in zip(sys.argv[3::3], sys.argv[4::3])}
stats = {name: st for name, st in zip(sys.argv[3::3], sys.argv[5::3])}
lines = {name: [0, 0] for name in groups}
matched = {name: 0 for name in groups}
current = None
for raw in open(report, encoding="utf-8"):
    if raw.startswith("SF:"):
        path = raw[3:].strip()
        hits = [name for name, pat in groups.items() if pat.search(path)]
        if len(hits) > 1:
            sys.exit(f"{label}: {path} matches lists {hits}; keep the lists disjoint")
        current = hits[0] if hits else None
        if current:
            matched[current] += 1
    elif current and raw.startswith("LF:"):
        lines[current][0] += int(raw[3:])
    elif current and raw.startswith("LH:"):
        lines[current][1] += int(raw[3:])
for name, (found, hit) in lines.items():
    if matched[name] == 0:
        sys.exit(f"{label}: the {name} file list matched no report file")
    pct = 100.0 * hit / found if found else 100.0
    print(f"{label}: {name} [{stats[name]}] files {matched[name]}: lines {hit}/{found} ({pct:.2f}%)")
PY
}

cover_filter_lcov() {
    local src="$1" dst="$2" ignore="$3"
    python3 - "${src}" "${dst}" "${ignore}" <<'PY'
import re, sys

src, dst, ignore = sys.argv[1], sys.argv[2], sys.argv[3]
pat = re.compile(ignore)
keep = True
with open(src, encoding="utf-8") as inp, open(dst, "w", encoding="utf-8") as out:
    for line in inp:
        if line.startswith("SF:"):
            keep = not bool(pat.search(line[3:].strip()))
        if keep:
            out.write(line)
PY
}

cmd="${1:-run}"
shift || true

case "${cmd}" in
    run)
        cov_resolve ""
        cover_runs
        cargo llvm-cov report --summary-only --fail-under-lines "${COV_MIN}" --ignore-filename-regex "${COV_SCOPE_IGNORE}"
        ;;
    html)
        cov_resolve ""
        cover_runs
        cargo llvm-cov report --html --ignore-filename-regex "${COV_SCOPE_IGNORE}"
        echo "${target_dir}/llvm-cov/html/index.html"
        ;;
    lcov)
        if [[ ! -f "${cov_scope_file}" ]]; then
            printf 'cover-lcov: no recorded scope (%s missing); run `just validate coverage` first -- refusing to relabel cached profiles\n' "${cov_scope_file}" >&2
            exit 1
        fi
        recorded="$(sed -n 's/^COV_SCOPE_NAME=//p' "${cov_scope_file}")"
        case "${recorded}" in
            full-isa)    lcov_ignore="${COV_IGNORE_FULL}" ;;
            gfni-native) lcov_ignore="${COV_IGNORE_GFNI_NATIVE}" ;;
            *)
                printf 'cover-lcov: unknown recorded scope %s\n' "${recorded}" >&2
                exit 1
                ;;
        esac
        cargo llvm-cov report --lcov --output-path coverage.lcov --ignore-filename-regex "${lcov_ignore}"
        ;;
    shard)
        shard="${1:?usage: coverage.sh shard <native|v4x|v3_gfni_crypto>}"
        export CARGO_PROFILE_TEST_OPT_LEVEL=0
        run=(cargo llvm-cov nextest --locked --no-report --no-tests=fail)
        # shellcheck disable=SC2206
        emulated=(${COV_EMULATED_TIERS})
        forced() {
            echo "── SIMD_BACKEND=$1"
            SIMD_BACKEND="$1" FGF_REQUIRE_TIER="$1" "${run[@]}" --all-features -E "${COV_TIER_FILTER}"
        }
        cargo llvm-cov clean --workspace
        if [[ "${shard}" == native ]]; then
            "${run[@]}" --all-features
            for tier in ${TIERS}; do
                [[ " ${emulated[*]} " == *" ${tier} "* ]] || forced "${tier}"
            done
            "${run[@]}" --no-default-features
        elif [[ " ${emulated[*]} " == *" ${shard} "* ]]; then
            forced "${shard}"
        else
            printf 'cover-shard: unknown shard %s\n' "${shard}" >&2
            exit 2
        fi
        out="coverage-${shard}"
        rm -rf "${out}"
        mkdir "${out}"
        cp "${cov_target_dir}"/*.profraw "${out}/"
        cover_identity "${shard}" > "${out}/identity"
        ;;
    merge)
        export CARGO_PROFILE_TEST_OPT_LEVEL=0
        expected=$(printf '%s\n' native ${COV_EMULATED_TIERS} | sort)
        present=$(find . -maxdepth 1 -type d -name 'coverage-*' -printf '%f\n' | sed 's/^coverage-//' | sort)
        if [[ "${present}" != "${expected}" ]]; then
            printf 'cover-merge: shards present [%s], expected [%s]\n' \
                "$(echo "${present}")" "$(echo "${expected}")" >&2
            exit 1
        fi
        build=(cargo llvm-cov nextest --locked --no-report --no-tests=pass -E 'none()')
        tmpdir="$(mktemp -d)"
        trap 'rm -rf "${tmpdir}"' EXIT
        identity="${tmpdir}/identity"
        full_lcov="${tmpdir}/full.lcov"
        for shard in ${expected}; do
            cover_identity "${shard}" > "${identity}"
            if ! diff -u "coverage-${shard}/identity" "${identity}" >&2; then
                printf 'cover-merge: %s was built from another tree or toolchain\n' "${shard}" >&2
                exit 1
            fi
            compgen -G "coverage-${shard}/*.profraw" > /dev/null \
                || { printf 'cover-merge: %s holds no profiles\n' "${shard}" >&2; exit 1; }
        done
        cargo llvm-cov clean --workspace
        "${build[@]}" --all-features
        "${build[@]}" --no-default-features
        for shard in ${expected}; do
            dir="coverage-${shard}"
            files=("${dir}"/*.profraw)
            printf 'cover-merge: %s: %d profiles\n' "${shard}" "${#files[@]}"
            for file in "${files[@]}"; do
                [[ -s "${file}" ]] || { printf 'cover-merge: empty profile %s\n' "${file}" >&2; exit 1; }
                cp "${file}" "${cov_target_dir}/${shard}-$(basename "${file}")"
            done
        done
        cargo llvm-cov report --lcov --output-path "${full_lcov}"
        cp "${full_lcov}" lcov-unfiltered.lcov
        cover_groups "${full_lcov}" cover-merge "${COV_IGNORE_FULL}"
        cover_filter_lcov "${full_lcov}" coverage.lcov "${COV_IGNORE_FULL}"
        cargo llvm-cov report --summary-only --fail-under-lines "${COV_MIN}" --ignore-filename-regex "${COV_IGNORE_FULL}"
        ;;
    native)
        cov_resolve full-isa
        cover_runs
        report="${target_dir}/coverage-native.lcov"
        cargo llvm-cov report --lcov --output-path "${report}"
        cargo llvm-cov report --summary-only
        cover_groups "${report}" cover-native "${COV_IGNORE_FULL}"
        cargo llvm-cov report --ignore-filename-regex "${COV_IGNORE_FULL}" --fail-under-lines "${COV_MIN}"
        ;;
    *)
        printf 'coverage.sh: unknown command "%s" (expected: run, html, lcov, shard, merge, native)\n' "${cmd}" >&2
        exit 2
        ;;
esac
