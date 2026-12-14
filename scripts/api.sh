#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

api_dir="${CARGO_TARGET_DIR:-target}/api"

api_generate() {
    local have
    have=$(cargo public-api --version 2>/dev/null || true)
    [[ "${have}" == "cargo-public-api ${API_PUBLIC_API}" ]] || {
        printf 'api: need cargo-public-api %s, found "%s"; run: cargo binstall cargo-public-api@%s\n' \
            "${API_PUBLIC_API}" "${have}" "${API_PUBLIC_API}" >&2
        exit 2
    }
    have=$(cargo semver-checks --version 2>/dev/null || true)
    [[ "${have}" == "cargo-semver-checks ${API_SEMVER_CHECKS}" ]] || {
        printf 'api: need cargo-semver-checks %s, found "%s"; run: cargo binstall cargo-semver-checks@%s\n' \
            "${API_SEMVER_CHECKS}" "${have}" "${API_SEMVER_CHECKS}" >&2
        exit 2
    }
    API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" python3 -m unittest -q api/test_surface.py
    local declared pinned
    declared=$(cargo metadata --no-deps --format-version 1 \
        | jq -r --arg name "${CRATE}" '.packages[] | select(.name == $name) | .features | keys - ["default", "internals", "sve2"] | sort | join(",")')
    pinned=$(tr ',' '\n' <<<"${API_STABLE_FEATURES}" | sort | paste -sd,)
    [[ "${declared}" == "${pinned}" ]] || {
        printf 'api: API_STABLE_FEATURES is %s but the manifest declares %s\n' "${pinned}" "${declared}" >&2
        exit 2
    }
    local out="${api_dir}/generated"
    rm -rf "${out}"
    mkdir -p "${out}/inventory" "${out}/json"
    export RUSTDOCFLAGS="-Z unstable-options --document-hidden-items"
    local configs=(
        "portable|--no-default-features"
        "alloc|--no-default-features --features alloc"
        "default|"
        "all|--no-default-features --features ${API_STABLE_FEATURES}"
    )
    {
        printf 'nightly %s\n' "${API_NIGHTLY}"
        printf 'rustdoc-json-format %s\n' "${API_FORMAT}"
        printf 'cargo-public-api %s (-s: blanket impls omitted)\n' "${API_PUBLIC_API}"
        printf 'cargo-semver-checks %s\n' "${API_SEMVER_CHECKS}"
        printf 'rustdocflags %s\n' "${RUSTDOCFLAGS}"
        printf 'targets %s\n' "${API_TARGETS}"
        for entry in "${configs[@]}"; do
            local flags="${entry#*|}"
            printf 'config %s%s\n' "${entry%%|*}" "${flags:+ $flags}"
        done
    } >"${out}/metadata.txt"

    local failed=0
    for target in ${API_TARGETS}; do
        for entry in "${configs[@]}"; do
            local config="${entry%%|*}"
            # shellcheck disable=SC2206
            local flags=(${entry#*|})
            local doc="${api_dir}/${target}/doc/fgf.json"
            rm -f "${doc}"
            cargo +"${API_NIGHTLY}" public-api -s --color never --target "${target}" \
                --target-dir "${api_dir}" "${flags[@]}" >"${out}/inventory/${config}-${target}.txt" \
                2>"${out}/${config}-${target}.log" || {
                cat "${out}/${config}-${target}.log" >&2
                exit 1
            }
            [[ -f "${doc}" ]] || { printf 'api: %s %s: rustdoc JSON missing\n' "${config}" "${target}" >&2; exit 1; }
            cp "${doc}" "${out}/json/${config}-${target}.json"
            printf '# external re-exports\n' >>"${out}/inventory/${config}-${target}.txt"
            python3 api/surface.py reexports --format "${API_FORMAT}" \
                "${out}/json/${config}-${target}.json" >>"${out}/inventory/${config}-${target}.txt"
            local report
            if ! report=$(python3 api/surface.py paths --format "${API_FORMAT}" \
                "${out}/json/${config}-${target}.json" --mode "${API_PATHS_MODE}"); then
                printf '%s\n' "${report}"
                failed=1
            fi
            printf 'api: %-8s %-26s %s\n' "${config}" "${target}" "$(head -n 1 <<<"${report}" | sed 's/^surface: //')"
            [[ "${config}-${target}" == all-x86_64-unknown-linux-gnu ]] && printf '%s\n' "${report}" >"${out}/paths.txt"
        done
        local doc="${api_dir}/${target}/doc/fgf.json"
        rm -f "${doc}"
        cargo +"${API_NIGHTLY}" rustdoc --lib --all-features --target "${target}" \
            --target-dir "${api_dir}" -- -Z unstable-options --output-format json --document-hidden-items \
            2>"${out}/all-features-${target}.log" || {
            cat "${out}/all-features-${target}.log" >&2
            exit 1
        }
        [[ -f "${doc}" ]] || { printf 'api: all-features %s: rustdoc JSON missing\n' "${target}" >&2; exit 1; }
        cp "${doc}" "${out}/json/all-features-${target}.json"
        python3 api/surface.py stable-paths-equal --format "${API_FORMAT}" \
            "${out}/json/all-features-${target}.json" "${out}/json/all-${target}.json" || failed=1
    done

    local metadata
    metadata=$(cargo metadata --format-version 1)
    while IFS= read -r dep; do
        local versions
        versions=$(jq -r --arg name "${dep}" '
            .resolve.root as $root
            | (.resolve.nodes[] | select(.id == $root) | .deps[]
               | select(any(.dep_kinds[]; .kind == null)) | select(.name == $name) | .pkg) as $pkg
            | .packages[] | select(.id == $pkg) | .version' <<<"${metadata}" | sort -u)
        [[ -n "${versions}" && $(wc -l <<<"${versions}") -eq 1 ]] || {
            printf 'api: re-exported crate %s does not resolve to one normal dependency (found: %s)\n' \
                "${dep}" "${versions:-none}" >&2
            exit 1
        }
        printf 'dependency %s %s\n' "${dep}" "${versions}"
    done < <(grep -h '^reexport ' "${out}"/inventory/*.txt | sed 's/^reexport [^=]*= //' | cut -d: -f1 | sort -u) >>"${out}/metadata.txt"

    if [[ "${API_PATHS_MODE}" == report ]]; then cat "${out}/paths.txt"; else tail -n 1 "${out}/paths.txt"; fi
    for entry in "${configs[@]}"; do
        local config="${entry%%|*}"
        local files=()
        for target in ${API_TARGETS}; do files+=("${out}/inventory/${config}-${target}.txt"); done
        python3 api/surface.py same "${config}" "${files[@]}" || failed=1
    done
    return "${failed}"
}

kernel_registry_generate() {
    rm -rf "${KR_DIR}"
    mkdir -p "${KR_DIR}"
    export RUSTDOCFLAGS="-Z unstable-options --document-hidden-items"
    cargo +"${API_NIGHTLY}" rustdoc --lib --all-features --target "${KR_TARGET}" \
        --target-dir "${KR_DIR}/doc-public" \
        -- -Z unstable-options --output-format json --document-hidden-items
    local doc="${KR_DIR}/doc-public/${KR_TARGET}/doc/fgf.json"
    [[ -f "${doc}" ]] || { printf 'kernel-registry: public rustdoc JSON missing\n' >&2; exit 1; }
    mv "${doc}" "${KR_DIR}/public.json"

    export RUSTDOCFLAGS="-Z unstable-options --document-private-items"
    cargo +"${API_NIGHTLY}" rustdoc --lib --all-features --target "${KR_TARGET}" \
        --target-dir "${KR_DIR}/doc-private" \
        -- -Z unstable-options --output-format json --document-private-items
    doc="${KR_DIR}/doc-private/${KR_TARGET}/doc/fgf.json"
    [[ -f "${doc}" ]] || { printf 'kernel-registry: private rustdoc JSON missing\n' >&2; exit 1; }
    mv "${doc}" "${KR_DIR}/private.json"

    API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" python3 api/kernel_registry.py generate \
        --public-doc "${KR_DIR}/public.json" \
        --private-doc "${KR_DIR}/private.json" \
        --format "${API_FORMAT}" --channel "${API_NIGHTLY}" \
        --target "${KR_TARGET}" --features all-features \
        --out "${KR_DIR}/registry.json"
}

api_semver() {
    local baseline="${1:-}"
    local have
    have=$(cargo semver-checks --version 2>/dev/null || true)
    [[ "${have}" == "cargo-semver-checks ${API_SEMVER_CHECKS}" ]] || {
        printf 'api-semver: need cargo-semver-checks %s, found "%s"\n' "${API_SEMVER_CHECKS}" "${have}" >&2
        exit 2
    }
    if [[ -z "${baseline}" ]]; then
        local listing page="?per_page=100" body
        listing=$(mktemp)
        trap 'rm -f "${listing}"' RETURN
        while [[ -n "${page}" ]]; do
            body=$(curl -fsS -A "fgf-api-semver" "https://crates.io/api/v1/crates/${CRATE}/versions${page}") || {
                printf 'api-semver: could not query crates.io\n' >&2
                exit 1
            }
            jq -r '.versions[] | select(.yanked | not) | .num' <<<"${body}" >>"${listing}"
            page=$(jq -r '.meta.next_page // empty' <<<"${body}")
        done
        baseline=$(grep -E "^${API_MAJOR}\.[0-9]+\.[0-9]+$" "${listing}" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1 || true)
        [[ -n "${baseline}" ]] || {
            printf 'api-semver: no published non-prerelease %s.x release found\n' "${API_MAJOR}" >&2
            exit 1
        }
    fi
    local current
    current=$(cargo metadata --no-deps --format-version 1 | jq -r --arg name "${CRATE}" '.packages[] | select(.name == $name) | .version')
    printf 'api-semver: candidate %s against published %s\n' "${current}" "${baseline}"
    local configs=(
        "portable|--only-explicit-features"
        "alloc|--only-explicit-features --features alloc"
        "default|--default-features"
        "stable-max|--only-explicit-features --features ${API_STABLE_FEATURES}"
    )
    for entry in "${configs[@]}"; do
        # shellcheck disable=SC2206
        local flags=(${entry#*|})
        printf 'api-semver: %s\n' "${entry%%|*}"
        cargo +"${API_NIGHTLY}" semver-checks check-release --baseline-version "${baseline}" "${flags[@]}"
    done
}

cmd="${1:-check}"
shift || true

case "${cmd}" in
    check)
        api_generate
        out="${api_dir}/generated"
        if ! diff -u api/metadata.txt "${out}/metadata.txt" || ! diff -ru api/inventory "${out}/inventory"; then
            printf 'api: public surface differs from committed inventory; authorized changes run `just api-update`\n' >&2
            exit 1
        fi
        echo "api: stable surface matches the committed inventory"
        ;;
    update)
        api_generate
        rm -rf api/inventory
        cp -r "${api_dir}/generated/inventory" api/inventory
        cp "${api_dir}/generated/metadata.txt" api/metadata.txt
        echo "api: inventory rewritten; review git diff -- api/"
        ;;
    semver)
        api_semver "${1:-}"
        ;;
    semver-release)
        version="${1:-$(cargo metadata --no-deps --format-version 1 | jq -r --arg name "${CRATE}" '.packages[] | select(.name == $name) | .version')}"
        if [[ ! "${version}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$ ]]; then
            printf 'api-semver: cannot parse version %s\n' "${version}" >&2
            exit 2
        fi
        major="${BASH_REMATCH[1]}"
        minor="${BASH_REMATCH[2]}"
        patch="${BASH_REMATCH[3]}"
        if (( major > API_MAJOR )); then
            printf 'api-semver: %s is above API_MAJOR %s; raise API_MAJOR in scripts/common.sh\n' "${version}" "${API_MAJOR}" >&2
            exit 1
        fi
        if (( major < API_MAJOR || (minor == 0 && patch == 0) )); then
            printf 'api-semver: skipped for %s (no published %s.x baseline)\n' "${version}" "${API_MAJOR}"
        else
            api_semver
        fi
        ;;
    package-api)
        scratch=$(mktemp -d /tmp/fgf-package-api.XXXXXXXX)
        trap 'rm -rf "${scratch}"' EXIT
        mkdir "${scratch}/source" "${scratch}/package" "${scratch}/target"
        tar --exclude=.git --exclude=target --exclude=bench-records --exclude=__pycache__ --exclude=.lucid --exclude=.plans -cf - . \
            | tar -xf - -C "${scratch}/source"
        export CARGO_TARGET_DIR="${scratch}/target"
        (cd "${scratch}/source" && cargo package -p "${CRATE}" --allow-dirty --no-verify)
        archives=("${scratch}/target/package"/fgf-[0-9]*.crate)
        [[ "${#archives[@]}" -eq 1 ]] || { printf 'package_archive_count count=%s\n' "${#archives[@]}" >&2; exit 1; }
        if tar -tf "${archives[0]}" | grep -F '/benches/compare/'; then
            echo "package-api: standalone comparison package leaked into the archive" >&2
            exit 1
        fi
        tar -xf "${archives[0]}" -C "${scratch}/package"
        packaged=("${scratch}/package"/*)
        cp -r api justfile scripts "${packaged[0]}/"
        (cd "${packaged[0]}" && just validate api)
        printf 'package-api: %s exposes the committed inventory\n' "$(basename "${archives[0]}")"
        ;;
    registry-check)
        API_NIGHTLY="${API_NIGHTLY}" API_FORMAT="${API_FORMAT}" python3 -m unittest -q api/test_kernel_registry.py
        kernel_registry_generate
        python3 benches/coverage_map.py --call-sites-only check
        ;;
    call-sites-update)
        kernel_registry_generate
        python3 benches/coverage_map.py --call-sites-only update
        ;;
    *)
        printf 'api.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
