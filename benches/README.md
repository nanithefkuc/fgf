# `fgf` Benchmark Harness & Measurement Guide

Operational details for running, calibrating, and publishing `fgf` benchmarks.
Use `just bench help` (backed by `scripts/bench.sh`) and run all benchmarks under
`etale-bench` on a compute node with `ETALE_CORE` (or `FEC_GOLDEN_CORE`) pinned.

## Benchmarks

`just bench pair` is this crate's paired-measurement runner for the public
operations surface. A campaign checks out the base library revision and the
candidate library revision, overlays one measurement snapshot (a revision or
directory) on both — the snapshot's `benches/` tree (including the `operations`
bench and this runner), `Cargo.toml`, `Cargo.lock`, workspace member manifests
(`crates/fgf-core/`, `crates/fgf-macros/`, staged as one workspace), and any
`rust-toolchain` file, with `PAIR_FEATURES` and `PAIR_ALIGN` supplying the
feature set and pinned flags — and executes only the snapshot's bench target.
The snapshot digest, runner digest, placement digest, method version `fgf-pair/7`,
`drift_method`, both library SHAs, host facts, execution isolation, requested and
reported tiers, effective configuration, per-stratum environment digests and argv
lengths, unstable-cell entries, and every rejection are written to
`bench-records/pair/<UTC stamp>-<host>/session.json` beside the raw logs. The
runner rejects a snapshot whose `bench_pair.py` or `placement.py` differs from
the source bytes running.

```sh
ETALE_CORE=<cpu> just bench pair --base REV --candidate REV [--targets FILE]
ETALE_CORE=<cpu> just bench pair --mode calibration --base REV
ETALE_CORE=<cpu> just bench pair --mode calibration \
    --calibration-mode base_vs_layout_control --base REV
ETALE_CORE=<cpu> just bench pair --mode threshold \
    --base REV --candidate REV --threshold FILE --inventory FILE
ETALE_CORE=<cpu> just bench pair --reanalyze SESSION_JSON
ETALE_CORE=<cpu> just bench pair \
    --write-unstable benches/unstable_cells.json --unstable-session SESSION_JSON
```

### Descriptive baselines

`ETALE_CORE=<cpu> just bench baseline --revision REV` measures one library
revision without a comparison arm or an acceptance claim. The default
`surfaces` catalogue covers scalar arithmetic, binary bases, storage forms,
generic extensions, maps, preparation, and bulk operations. Its recorded
default scope selects every non-query case; controls bracket execution but
never become measurement rows. `--bench operations` selects the page-aligned
bulk catalogue instead. The harnesses retain separate measurement identities.

The default uses `BASELINE_RUNS` standalone processes with `BASELINE_ROUNDS`
rounds on the host's strongest resolved tier. `--tiers` selects an explicit
tier list, and `--cells FILE` selects exact cases. `surfaces` permits only a
single round per process. Publication requires at least three standalone
processes. Run summaries produce a median and a minimum–maximum range, not a
confidence interval. Drift is recorded rather than treated as paired acceptance
evidence. Calibration and owner-signed unstable-cell entries are not
prerequisites for descriptive measurement.

Both runners share build, snapshot, isolation, and campaign-lock policy. A
descriptive session records one clean library revision, its harness snapshot,
effective configuration, exact scope, actual process and field backends, full
correctness preflight, and raw measurements under `bench-records/baseline/`. It
cannot contain a candidate arm or acceptance decisions. A baseline runner must
match its measurement snapshot; a working-tree snapshot is selected explicitly
with `--snapshot .`.

### Paired measurement scope

`just bench pair --cells FILE` restricts timing, never the full inventory or
cross-arm correctness preflight. The declaration is an object with a `cells`
array and a nonempty `rationale`; text or array selections supply the rationale
through `--scope-rationale`. Selected cells retain inventory order. Empty,
duplicate, unknown, or unexplained selections fail, as do superiority targets or
threshold-declared cells outside the selected scope. Omitting the selection
measures the full catalogue.

The scope covers every measured specialization affected by the change,
including shared kernels, prepared forms, relevant routing boundaries, and
controls. `just bench coverage-map` supplies execution evidence where available;
review records the reasoning where mappings cannot establish it. Changes to
shared dispatch, validation, or allocation paths require a full scope. Paired
bounds apply only to the declared scope. Calibrated run counts, rounds, margins,
and same-session pairing remain unchanged. Calibration rejects selected scopes
because its policy and unstable list cover the full inventory.

Every requested tier is measured by executing each built arm under
`SIMD_BACKEND=<tier>`, in the requested order, which defaults to strongest
first. A reported process backend that differs from the requested tier rejects
the session; the per-field backends of both arms are recorded, and their
equality is part of the tier record. `v4x` requires the snapshot feature set to
include `simd512` or `all`. The ladder is the x86 ladder: `scalar` executes the
portable bodies and stands in for portable targets.

Before any timing, both arms must expose the same cell inventory, their
`--check` output digests must agree cell for cell, their normal dependency sets
must match the snapshot's, and the effective flags must carry the required
alignment tokens.

A separate instrumented artifact is built per arm on `API_NIGHTLY` with the
snapshot's features. Before timing, the optional diagnostic checks each selected
row and records compiler-mapped kernel function counts after subtracting the
inventory-only startup counts. These observations are not complete traces of
the timed artifacts. An unmapped row does not imply a scalar route; a
diagnostic failure is recorded without entering a rule.
`just bench route-probe TIER --out FILE` runs the same diagnostic independently.

The runners take one exclusive `bench-records/.campaign.lock` in the crate
root for the whole session, regardless of capture destination, then re-probe the
host before the preflight, before every measured run, and at the midpoint of
each placement sweep (before stratum 4): `ETALE_CORE` must name an online CPU,
that CPU must run under the `performance` scaling governor, and, where SMT is
active, its siblings must stay below `PAIR_SMT_BUSY_THRESHOLD` over
`PAIR_SMT_WINDOW`. `setarch` must be available; every check and timing process
runs under `taskset` on the pinned core and under `setarch -R`, which disables
ASLR for the child. Both arms of a stratum receive one identical environment
block, and their argv lengths must match; a mismatch rejects the session. A
failed precondition rejects the session and is recorded. Both
`benches/bench_pair.py` and `benches/placement.py` must match the pinned
measurement snapshot verbatim (`placement.py` is compiled and executed directly
from its hashed source bytes, and snapshots must not contain symlinks);
missing, symlinked, or differing copies reject the session.

Under `fgf-pair/7` (`page-sparse/1`), each independent paired run measures a
fixed 8-stratum sparse placement design (`benches/placement.py`,
`PAIR_ROUNDS = 1`) without exact placement replay across consecutive runs:
within each run, destination offsets, source offsets, and stack padding each
cover all eight 512-byte page segments, relative `(src - dst) mod 4096` phases
cover four values twice (balanced 1/1 across arm orders), all four mod-64 stack
classes run twice (1/1 across arm orders), and arm order splits 4/4 overall
(2/2 per 4-stratum half). Across every aligned 8-run block, destination and
source offsets cover all 64 cache-line offsets once; across every 16-run cycle,
destination, source, and relative phases cover all 64 offsets twice (with 1/1
destination order balance); across 32 runs, stack padding covers all 256
16-byte offsets. Paired run counts must be multiples of 8. Each stratum records
per-arm round medians, start/end controls, observed fixture/stack page offsets,
environment digest, and argv lengths; the arm's run summary is the median across
the 8 stratum medians, and its session summary is the median of main-stage run
summaries. Only independent run summaries enter the paired bound. In acceptance
and threshold modes, drift is the interquartile range divided by the median of
every arm's per-stratum start controls within each tier and stage. The recorded
`drift_method` is `iqr_over_median`; drift must not exceed the configured cap.
Historical `fgf-pair/6` (`page-stratified/1`, 256 strata) and older
single-placement sessions (`fgf-pair/3`, `fgf-pair/4`, `fgf-pair/5`) retain
their own frozen validation rules and cannot substitute for `fgf-pair/7`
bindings.

The estimator is the per-run log ratio `log(candidate / base)` for every cell.
Each cell's location estimate is the Hodges–Lehmann estimate of its ratios, and
its upper bound is the one-sided Wilcoxon signed-rank bound, an order statistic
of the Walsh averages, with nominal confidence 95%. Its coverage assumes
independent log ratios symmetric about a common location. The exact null
distribution supplies the order statistic up to the enumeration limit; larger run
counts use a continuity-corrected normal approximation with approximate
coverage. A cell needs at least the estimator's minimum paired-run count before
a bound is defined. Noninferiority compares the upper bound with
`log(1 + PAIR_DELTA)`. Acceptance and threshold sessions confirm eligible
main-stage failures in fresh processes within the same session, using the built
arms and the host's calibrated `PAIR_RUNS` budget. Confirmation measures exactly
the failed non-target cells, preserves signed-unstable exclusions, alternates arm
order, and applies the same controls, host probes, isolation, environment and
argv equality, and drift cap. Confirmation bounds use confirmation runs alone;
stages are never pooled. A confirmed cell fails only when both stages fail.
Superiority targets use main-stage bounds alone: a missed target bound fails
without confirmation. Superiority requires each declared target's upper bound
below `log(1 - PAIR_GAMMA)` and every non-target cell noninferior after
confirmation. The target declaration is digested into the session.

The session config records `confirmation`, each run records its `stage`, and
each decided cell retains its `main` and optional `confirmation` estimate, upper
bound, and pass result. Per-tier `confirmed_failures` remain failed decisions in
a non-rejected session and produce an unsuccessful exit. Publication labels
these rows `confirmed_regression`; main-stage failures that pass confirmation
remain visible as `unconfirmed_main_failure` diagnostics. Reanalysis recomputes
each stage independently from stored runs and reports failed staged decisions
through an unsuccessful exit.

Calibration is the same recipe in `--mode calibration`: base against base, or
base against a layout control rebuilt from the same revision with a different
Cargo metadata seed. A calibration session reports, per tier, every cell whose
Hodges–Lehmann upper bound at the full calibration budget exceeds
`log(1 + PAIR_DELTA / 2)` as unstable, and recommends a stable-cell run count:
the smallest common prefix, at or above the estimator's minimum, that puts
every stable cell's bound at or below that limit across all measured tiers.
Unstable cells do not make the session fail; no common passing prefix within the
collected samples is reported as insufficient. An insufficient recommendation
reports the bounds and estimates at the largest common prefix, rather than a
different full budget for each tier. Recorded prior-calibration drift is retained
by reanalysis; older captures without that provenance explicitly report it
unavailable. The recommendation also reports the largest observed drift times
`PAIR_DRIFT_SAFETY_FACTOR` as a diagnostic; the configured `PAIR_DRIFT_CAP` is
half the noninferiority margin (`PAIR_DELTA / 2`) on every host as a policy
budget, not a guarantee that drift cannot affect decisions.
`PAIR_CALIBRATION_RUNS` bounds how many runs it collects. The recommendation
binds the exact public host labels, measured tiers, toolchain identity, and
effective flags, which `scripts/common.sh` carries as `PAIR_CALIBRATED_HOSTS`,
`PAIR_CALIBRATED_TIERS`, `PAIR_CALIBRATED_TOOLCHAIN`, and
`PAIR_CALIBRATED_FLAGS`. `PAIR_RUNS` and `PAIR_DRIFT_CAP` are per-host
`host:value` bindings for the exact public host label; a single numeric value is
accepted for a single-host campaign, and a host without an entry is refused.
Live-host resolution checks `--host-label` / `FGF_HOST_LABEL`, then `--host-map`
/ `FGF_HOST_MAP`, then untracked `bench-records/hosts.json`, and fails closed
when no public host label resolves. Acceptance and threshold sessions refuse an
uncalibrated placeholder or a run count below the estimator's minimum, and
refuse a binding that does not match the live host and tree. A calibration
session is marked non-acceptance and is never reused as acceptance evidence.

The signed unstable-cell list is `benches/unstable_cells.json`, the default
`--unstable-file`. Each entry binds an exact host, tier, `method_version`
(`fgf-pair/7`), toolchain, effective flags, and measured inventory digest to its
cell list, calibration sources, and owner signature. Acceptance and threshold
sessions load the file, require exactly one matching signed entry for every
measured host, tier, and method version, and reject a missing, stale,
legacy-method, duplicate, or unsigned entry. A listed cell is measured and
published with the Unstable marker, is excluded from noninferiority, and is
excluded from the superiority rule's other-cell check. A listed cell declared as
a superiority target is evaluated as a target only when the session runs at
least a calibrated `PAIR_UNSTABLE_TARGET_RUNS`; otherwise the session is
rejected as underpowered. Calibration sessions report their unstable cells per
tier, and `--write-unstable FILE --unstable-session SESSION_JSON` merges one or
more calibration sessions into the file; every updated entry loses its
signature until the owner signs it again.

Each signed entry's inventory is retained as ordered cell metadata in
`benches/calibrated_inventories/<digest>.json`; its content must reproduce that
digest. Selected cells present in that catalogue must retain identical
metadata. New cells absent from it are recorded as uncalibrated and face the
paired gate without an unstable-cell exclusion. Adding a target does not
invalidate unrelated calibrated cells or require repeating calibration.
`--write-unstable` exports the matching catalogue beside the list, under
`calibrated_inventories/`. Recalibrating a host/tier/configuration replaces its
older inventory binding; conflicting inventories in one import fail.

`--layout-only` handles cells that fail noninferiority. It reads the largest
layout-control Hodges–Lehmann upper bound from matching non-rejected
calibration sessions with a defined bound and re-measures the failing cells
against a fresh layout-control arm in the same session; the larger bound becomes
the cell's spread. The record is `spread_unavailable`,
`regression_exceeds_spread`, or `owner_exception_required`, and an owner signs the
exception in the published layout table. The procedure never records a pass for
a failed cell. Layout spreads bind the entire immutable measurement snapshot.
Signing an unstable list or exporting its catalogue does not require changing
that snapshot: the live policy files are separate runner inputs. A changed
harness snapshot invalidates the spread even when existing cell metadata is
unchanged; the signed cell exclusions and measured binary-layout spreads have
distinct invalidation rules.

`--mode threshold` measures threshold evidence. Its declaration names one
inventory item, the old and new cutoff values, and the cells with their axis
value and the routes the old and new gates select. The grid is in the cutoff's
unit: the endpoints, the doublings of the low cutoff that stay inside the span
for byte, lane, and element cutoffs (every integer for count, row, and term
cutoffs), and the integral midpoints between adjacent grid values. A
declaration with no cell strictly between the old and new cutoff is rejected, as
is a declared route that disagrees with the cutoff comparison. The measured
target set is every declared cell whose route changes. The inventory records the
source-derived low-side predicate (`<`, `<=`, or `==`); ambiguous or missing
comparisons are refused. Cutoffs are integers and at least one declared cell
must change route.

Threshold publication retains unsuccessful comparisons as evidence, not as
adopted current results. Each capture supplies its comparison; a capture without
one needs an explicit, source-checked `threshold_comparison` annotation in the
session manifest. The publisher re-derives targets and rejects a missing,
conflicting, or inconsistent predicate. Supplemental evidence does not rewrite
a captured file or its digest. Historical item keys identify their measured
source revision rather than a later file layout.

`--reanalyze SESSION_JSON` recomputes a stored session's rule outcomes from its
per-run summaries under the current estimator and drift method, without measuring.
It writes a sidecar `<source stem>.reanalysis-<UTC stamp>.json` beside the
source, records the source method version and drift method, and marks the result
non-publishable and non-acceptance. Source validation and publication use the
drift method associated with each record's method version.

Policy values live in `scripts/common.sh` (`PAIR_DELTA`, `PAIR_GAMMA`,
`PAIR_RUNS`, `PAIR_DRIFT_CAP`, `PAIR_ROUNDS`, `PAIR_CALIBRATION_RUNS`,
`PAIR_DRIFT_SAFETY_FACTOR`, `PAIR_SMT_WINDOW`, `PAIR_SMT_BUSY_THRESHOLD`,
`PAIR_CHRT`, `PAIR_UNSTABLE_TARGET_RUNS`). `PAIR_RUNS` and `PAIR_DRIFT_CAP`
are per-host `host:value` bindings; `PAIR_CHRT` optionally prepends `chrt`
arguments to every harness invocation; `PAIR_UNSTABLE_TARGET_RUNS` is the
minimum session run count when a listed unstable cell is declared as a
superiority target. `--policy-json` carries the recipe's snapshot of the
acceptance policy values, and acceptance rejects an argument that differs;
`--exploratory` allows the override for a run that is not publishable.

### The operations bench

The `operations` bench is the stable-API measurement `just bench pair` drives.
A cell is one public `fgf::ops` or `fgf::ops::bits` call shape over
deterministic fixtures; the target names no `fgf::internals`, and every cell is
checked against an independent element-wise oracle before it is timed. A cell id
is `{field}/{operation}/{prep}/{row_len}x{rows}x{sources}/{alignment}`, where
`alignment` is `aligned` or `offsetN`. Registration order is fixed, so the
inventory is byte-identical across runs, hosts, and arms. Fixture storage is
page-aligned: destination, first source, second source, and the gather region
take fixed, distinct intra-page offsets; buffers at or above the streaming-store
size use huge-page alignment, and library-owned prepared coefficient tables
start at the page origin. `offsetN` shifts the destination only.

The harness prints `BACKEND`, one `FIELD_BACKEND` line per registered field
label, and then `CELL` records for `--inventory`, `OUTPUT` digests for
`--check`, or a `CONTROL`-bracketed stream of `ROUND` records for
`--time --rounds N`. `--cells FILE` restricts a run to named cells; `--family`
selects one family panel, and omitting it runs every family. Setup, allocation,
and coefficient construction stay outside the timed region; a round is the
median of an adaptive inner batch.

### Coverage map

`just bench coverage-map TIER` rebuilds the `operations` bench on the pinned
nightly with branch coverage, runs `--check` once per cell under
`SIMD_BACKEND=<TIER>`, and merges the per-cell profiles into one map. The map
relates every kernel-registry entry and threshold-inventory branch to the cells
that execute it, and it exits non-zero for an unexecuted required entry or a
one-sided required branch unless `benches/coverage_exceptions.json` records the
item with a reason. Exception classes are `unreachable`, `unmapped_arcane`, and
`unmapped_branch`; invalid declarations fail, while exceptions unnecessary at a
particular tier remain diagnostic. By default, the recipe generates the
threshold inventory into `target/threshold-inventory/inventory.json` using the
versioned in-tree `benches/threshold_scan.py` (an explicit
`FGF_THRESHOLD_INVENTORY` overrides the path and honors an adjacent `scan.py`
when present), and regenerates the kernel registry and private rustdoc document
from the tree on every run; the script reads them, and the call-site table, only
from its own checkout. Ambiguous attribution is never excused. Exception
declarations may key `straddling_cells` by tier; the keys must then match the
entry's `tiers` scope exactly, so a witness set cannot be reused at a tier whose
routes differ. An `unmapped_arcane` entry may additionally declare a `via_entry`
proof per tier: a measured caller entry plus SHA-256 fingerprints of the
caller's and the site owners' sources. The proof witnesses that the named caller
executed with the declared geometry; it grants the opaque callee no execution
credit and fails closed on fingerprint drift, entries that are not direct source
callers, and incomplete scopes. The pinned compiler emits little or no mapping
for `#[archmage::arcane]` kernel bodies. Entry evidence uses a wrapper counter or
an attributed call-site counter, not an unrelated nearby region. Call-site
attribution is lexical and cannot be sound against arbitrary Rust, so the
discovered sites must equal the reviewed `benches/call_sites.json` table byte
for byte (checked by `just validate registry` and before every coverage map,
against the tree's own registry). Reports record the table's SHA-256 and
`--aggregate` rejects any report gated by another table. After a source change
alters them, `just bench call-sites-update` rewrites the table; review every
added row against rustc's resolution. Scalar public operations also supply exact
compiler function counters. An inventory-only run records startup counts;
operation and helper counters must exceed that footprint and have a uniquely
resolved public operation matching the cell's operation and preparation mode.
These counters are direct evidence, not roots for inferred callee execution.
Resolved calls from registry entries identify potential serving routes, not
missing dynamic branch counts. Each declared exception cell must belong to its
source owner's route and satisfy the operation's geometry. Boundary declarations
cover both source-predicate outcomes; schedule declarations execute a complete
group or block. Element schedules use compiler-owned `FIELD_ELEMENT_BYTES`
records rather than treating bytes as elements. The packed-bit row has no
byte-sized element record. Short-gather alignment exceptions use the remainder's
trailing-zero count, only for cells that pass the preceding length and
source-count guards. `just bench threshold-scan` tests `benches/threshold_scan.py`
(or an explicit external scanner beside `FGF_THRESHOLD_INVENTORY`) and
regenerates the inventory, markdown summary, source positions, and scanner
checksum beside `--out`. Compound constant expressions retain comparison sites
but do not claim that the parameter alone is a scalar cutoff.

An entry is required at its declared tier. A tier-specific site with no observed
execution at another tier is deferred to its own tier session and listed as a
mapping limitation, never as covered. Stronger-tier execution requires a direct
measured witness, not a potential call through an untaken dispatch arm. A
fallback with observed entry or site execution remains required at the
requesting tier. Unknown site owners remain required. Closed strategy-enum
inequalities and immutable early-return guards constrain applicability; those
facts propagate only through fully enumerable helper chains. Continuation proofs
require immutable, unshadowed bindings and exclude else-if bypasses. Unknown
enum variants, disjunctions, aliases, glob imports, and generic contexts do not
establish a capability floor. Complete acceptance includes the native tier
matrix, rather than treating one zero-gap map as complete coverage. Aggregation
requires every required input row to pass or have a valid exception; a passing
host or tier cannot hide another input's failure.

### Publication

`just bench publish` renders the committed record; `--verify` regenerates every
page in memory and fails on a manifest digest or byte mismatch without writing.
When retained historical captures still carry legacy machine hostnames inside
their digested `session.json` files, `--verify` requires the untracked local host
map (`bench-records/hosts.json`, `FGF_HOST_MAP`, or `--host-map`) and fails
closed without it. `benchmarks/sessions.json` is the committed manifest: it fixes
the host order and availability, lists every published `session.json` with its
SHA-256 digest, and lists the captured competitor logs. Operations rows retain
their `{host}/{tier}/{cell id}` anchors; surface rows use a separate
harness-qualified namespace and table. History appends in publication order.
Latest measurements retain the latest row per anchor with its measured revision
and session, not an assertion that every row describes the newest release.
Descriptive rows identify their standalone method, scope, repetition budget, and
observed range. Accepted sessions publish the candidate arm; same-revision
paired sessions retain their `baseline` label, and layout-control arms retain
`layout_control`. Calibration, threshold, layout exceptions, and competitor
captures have dedicated tables. Feature sets and effective flags must agree
within each published harness record.

The digit rule applies to every generated table: the table uses the fewest
digits that give its smallest value three significant figures, capped at the
harness's recorded resolution; trailing zeros are printed, integer parts are
never rounded, and values never use scientific notation. Ratios keep five digits.
Rounding is half-up from the unrounded recorded values. Unavailable numbers are
`-`, units live in the table header, and caveats below a table state host
context, aggregation, and warm-up.

A publication refreshes only the anchors it measures. Other rows retain their
original provenance; they are neither relabelled nor compared across sessions.
Speedup, regression, crossover, and competitor claims require matched
same-session measurements of the relevant cases and implementations, not a
refresh of unrelated panels. Broad audits are explicit campaigns for milestones
or shared changes, not a prerequisite for every new number. Raw captures remain
in git-ignored `bench-records/`; only public-API timings and the competitor
matrix publish.

### Competitor campaigns

Competitor campaigns run `ETALE_CORE=<cpu> just bench comp FAMILY`: `gf` for
the binary tower fields, `gdl` for Goldilocks, `m31` for Mersenne31 and
QuadMersenne31, and `gf16` for the native GF16 harness alone. A campaign runs
five complete rounds and shuffles the unit order within each round, printing the
realized order. The `self` unit runs the matching `operations` family panel, plus
`compare` for `gf`; the other units run the family's external harness.
Bit-packed GF(2) has no competitor harness. `gf16` runs under `chrt --idle 0` in
addition to the core pin.

Every standalone competitor harness is a separate unpublished package under
`benches/compare/`, outside the workspace package allowlist so it never enters
`cargo package`. `benches/compare/gf8/` and `benches/compare/gf16/` carry a
`build.rs` because they link native competitor code; `benches/compare/prime/`
has no build script and builds with `-C target-cpu=native`, which is how Plonky3
selects its packed kernels.

`benches/compare/gf8/` links the system Intel ISA-L and klauspost/reedsolomon as
a Go C archive and interleaves `fgf`, ISA-L, and klauspost over one
GF(2^8)/`0x11D` fixture set, rotating through all six arm orders. The klauspost
coding matrix arrives through `WithCustomMatrix`. Every arm is validated against
the competitor's own output before timing, and the control row reports the
harness's noise floor. ISA-L needs `libisal` through pkg-config and the
klauspost arm needs the Go toolchain in `PATH`; the build fails rather than
dropping an arm.

`benches/compare/prime/` compares `fgf` against Plonky3 (`p3-goldilocks`,
`p3-mersenne-31`, and the packed quadratic extension of `p3-mersenne-31`) over
Mersenne31, Goldilocks, and QuadMersenne31 on each library's native layout.
Every arm is validated against the other library's output before timing, and the
control row reports the harness's noise floor. Layout conversion is excluded
from every timed region, and throughput counts one operand pair per element. It
runs through `just bench comp gdl` and `just bench comp m31`; a single rerun is
`RUSTFLAGS="-C target-cpu=native" cargo run --release -- [gdl|m31]` from its
directory. The banner reports packing widths; the captured log states the flag
and widths beside the resolved `fgf` backends.

`benches/compare/gf16/` compares native GF16 field operations against pinned
GF-Complete, reed-solomon-erasure, reed-solomon-simd, and Leopard-RS 1.x
(pre-Leopard2); Leopard2 exposes no public field-region primitive, only codec
operations, so the harness pins the 1.x field kernels. Its representation maps
are bijective and preserve every basis product, and independent scalar arithmetic
validates every native scalar and timed region. Single-row cases cover fixed and
cycling coefficients; multi-row competitors compose native region operations,
and unsupported primitives remain absent. The duplicate `fgf` arm measures bias.
Arm orders follow a Williams balanced Latin square: within one cycle every arm
takes every position and directly follows every other arm equally often. Each
arm warms immediately before its timed batch, and sampling stops only at a cycle
boundary. `just bench comp gf16` runs the targeted campaign;
`just bench comp gf` includes the same harness in its shuffled binary-field
rounds. `just validate benchmarks-native` validates every geometry without timing.
The native build requires Git, C/C++ compilers, and an x86-64 AVX2/GFNI/crypto
host; missing inputs fail rather than remove an arm.

### Other bench targets

`just bench save NAME` and `just bench compare NAME` add Criterion's baseline
flags and apply only to the Criterion harness `prime_ntt`; every other bench
target is a `harness = false` binary with its own argument parser and ignores
those flags. `prime_ntt` is also declared `harness = false` and drives Criterion
through `criterion_main`. It interleaves the public QuadMersenne31 scalar
control, a duplicate control, and the direct AVX2 kernels per row length,
validates every output byte for byte before timing, and reports the process and
field backends. `just bench build NAME` builds a named bench target without
running it for interleaved remote comparisons.

`just bench kernels` / `cargo bench --all-features --bench kernels` runs the
internals-only direct prime-kernel panels (`--blocked-diagnostic` replaces them
with the blocked-versus-AXPY probe). `cargo bench --all-features --bench
compare` reports `fgf` self-numbers over the competitor-harness fixture family,
and `--peel-diagnostic` isolates matched source and destination offsets around
the AVX-512 peel floors. `cargo bench --all-features --bench field_maps` measures
the compact-map surface. `surfaces` covers the stable scalar, representation,
packing, bit-buffer, prepared-coefficient, row-operation, capability-query, and
map callables; `just validate benchmarks` checks its inventory against
compiler-derived rustdoc JSON, `--check` exercises every fixture without
timing, and `--smoke` shortens sampling without removing cases. `--cases FILE`
filters execution while retaining full inventory output and automatic entry/exit
controls. Selected checks use a distinct completion marker; only an unfiltered
check earns full-check completion. The standalone baseline measures `surfaces` by
default; paired campaigns measure `operations`.

Benchmark setup, allocation, coefficient construction, and input generation
stay outside the timed region. Captured output records the CPU, OS, Rust
version, selected backend, geometry, command, and aggregation rule. A
performance change requires an unchanged callable control, differential
correctness, and a paired campaign in one session over its declared scope;
dispatch and crossover changes are never made from reasoning alone.
