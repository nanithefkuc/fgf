# UOW-01: `fgf-core` — Const Limb Math, Validators, Fingerprints & Reference Oracle

**Spec coverage:** Requirements 2, 3, 10, 12, 15, 16, 27, 28
**Depends on:** `UOW-00`
**Blocks:** `UOW-04`, `UOW-11`

## Goal

Build the dependency-free `#![no_std]` `fgf-core` crate holding all shared mathematical validation, derived-constant computation, fingerprinting, and the slice-based reference evaluator used natively by `fgf-macros` at expansion time and by `fgf` tests as the differential oracle.

## Deliverables

1. **Const/slice multi-precision unsigned limb arithmetic:**
   - Fixed-capacity limb slices (`&[u64]`, `&mut [u64]`) supporting up to the target design ceiling: **1024-bit prime characteristic (`L <= 16`)** and **4096-bit field order (`L <= 64`)** (Req 15).
   - Operations: normalize, compare, add, sub, shift, mul (schoolbook / Comba), div/rem (Knuth or binary long division), Montgomery parameter computation (`R mod p`, `R^2 mod p`, `-p^{-1} mod 2^64`), Montgomery mul/pow, modular inversion (binary extended GCD / safegcd — non-exponentiation), binary polynomial carry-less mul/mod/gcd/pow, two-adicity extraction (`trailing_zeros` on `ORDER - 1`), and canonical decimal/hex formatting helpers for diagnostics.
   - Completely deterministic; zero heap allocation, zero I/O, zero env/RNG access (Req 16).
2. **Tiered primality validator (Req 10):**
   - Return structured `Primality { Composite, Deterministic, Proven, Probable }`:
     - `< 2^64`: port 4.x deterministic Miller–Rabin base set → `Deterministic`.
     - `2^64 <= p < 3_317_044_064_679_887_385_961_981` (endpoint excluded): Miller–Rabin over the first 13 prime bases `{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41}` → `Deterministic`.
     - `p >= 3_317_044_064_679_887_385_961_981`: Baillie–PSW (base-2 strong probable-prime test + **reject perfect squares before parameter search** + strong Lucas test with Selfridge's Method A parameters) PLUS fixed extra Miller–Rabin bases `{3, 5, 7, 11, 13, 17, 19, 23}` → `Probable`.
   - **Lucas primality upgrade (`Probable` → `Proven`):** Given a complete factorization of `p - 1` where every prime factor is itself `Deterministic` or `Proven` (never `Probable`) and a witness `g` of exact order `p - 1` mod `p` (verified via `g^(p-1) == 1` and `g^((p-1)/q) != 1` for each distinct prime factor `q`), upgrade `p` to `Proven`.
   - Reject `p == 2` at the prime-family validator boundary with a structured error pointing to `binary::Gf1` (Req 7).
3. **Binary presentation & extension irreducibility validators (Req 9, 15):**
   - Flat binary polynomial irreducibility for degrees `2..=64` (Ben-Or / Rabin over GF(2)).
   - Normal basis (`normal(E)`) validator for degrees `2, 4, 8`: verify linear independence of Frobenius orbit and emit basis-change matrices.
   - Cantor basis (`cantor(SEED)`) validator for degrees `2, 4, 8`: reject non-power-of-two degrees explicitly, validate Artin–Schreier / trace conditions, and emit basis-change matrices.
   - Extension relation irreducibility over arbitrary base towers (absolute degree `<= 64`, descriptor depth `<= 8`, prime characteristic up to design ceiling): Rabin/Ben-Or irreducibility using the slice-based reference evaluator (porting and generalizing 4.x's `src/field/extension/irreducibility/` cleanly into `fgf-core` so `fgf` contains zero primality/irreducibility validators of its own, per Req 3).
4. **Generator, group-order factorization & two-adic root validators (Req 9, 10, 15, 27, 28):**
   - Validate user-supplied `group_order_factors`: every entry passes Req 10, divides `ORDER - 1`, and full product with multiplicity equals `ORDER - 1`.
   - Deterministic trial-division factoring of `ORDER - 1` under a fixed deterministic work budget (Req 15) when `group_order_factors` is omitted.
   - Verify stated `generator` has exact order `ORDER - 1` against the complete factorization; never search for a generator (Req 27).
   - Verify stated `two_adic_root` for `s = TWO_ADICITY`: reject when `s == 0`; require `== -ONE` when `s == 1`; verify `r^(2^(s-1)) != 1` and `r^(2^s) == 1` when `s >= 2`; verify agreement with `generator^((ORDER - 1) / 2^s)` when both are stated (Req 28).
5. **Descriptor validator & fingerprint computation (Req 3, 12):**
   - Validate descriptor tree invariants: `<= 8` nodes (leaf included), `1 <= total_degree <= 64`, characteristic agreement, relative degree `D >= 2`, storage admissibility (reject packed odd extensions, validate packed binary widths).
   - Compute deterministic domain-separated fingerprint (e.g., 128-bit or 256-bit fixed hash) covering: validator version constant, all declared parameters, and every derived literal emitted by `fgf-macros` (Montgomery constants, basis matrices, relation coefficients, `TWO_ADICITY`, generator/root literals, descriptor nodes).
   - Provide a `const fn` fingerprint verifier (or matching `const fn` hash function shared/mirrored into `fgf` without runtime `fgf-core` dependency — carefully verify Req 3: `fgf` runtime arithmetic MUST NOT call `fgf-core`; const-eval fingerprint check in `fgf` can use a tiny standalone const hash helper in `fgf` matching `fgf-core`'s exact algorithm and version constant).
6. **Slice-based reference evaluator (Req 3):**
   - Field descriptor-driven reference arithmetic (`add`, `sub`, `neg`, `mul`, `square`, `inv`, `div`, `pow`, `frobenius`, `trace`, `norm`, `from_index`, `to_index`, `decode`, `encode`, `embed`, `restrict`, coordinate conversion) operating on plain limb slices.
   - Used by `fgf-macros` during expansion (relation validation, generator/two-adic root checks, `elem!` validation) and by `fgf` test suites as the independent differential oracle.

## Acceptance Criteria

- `fgf-core` compiles `#![no_std]` with zero dependencies on `x86_64`, `aarch64`, and `wasm32`.
- Unit tests cover:
  - Primality edge cases: Carmichael numbers (`561`, `1105`, `1729`, strong pseudoprimes to 12 bases `318_665_857_834_031_151_167_461` and 13 bases `3_317_044_064_679_887_385_961_981`), perfect squares of large primes (triggering square rejection before Selfridge search), Lucas upgrade success & rejection of `Probable` factors.
  - Irreducibility across flat binary degrees `2..=64`, normal/Cantor bases, odd-prime extensions, and multi-level towers up to degree 64 / 8 nodes.
  - Wide primes up to 1024-bit and field orders up to 4096-bit.
  - Reference evaluator field axioms (associativity, distributivity, multiplicative inverse, Frobenius `x^(p^n) == x`, trace/norm transitivity) against hand-computed small and wide fixtures.

## Risks & Notes

- Watch `opt-level = 0` performance of `fgf-core` algorithms (especially Lucas test, Ben-Or irreducibility, and wide Montgomery mul) because `proc-macro` crates often run unoptimized in consumer debug builds unless `profile.dev.package.fgf-core.opt-level` is tuned — `UOW-04` will measure exact `opt-level = 0` expansion latencies to pick launch caps (Req 15).
- Verify that `fgf`'s const-assertion fingerprint verification does NOT require `fgf` to depend on `fgf-core` at runtime (Req 3: `fgf` runtime arithmetic MUST NOT call `fgf-core`, and `fgf` has no `[dependencies]` entry for `fgf-core`). Keeping the ~30-line `const fn` fingerprint mixer in `fgf`'s private expansion module and mirroring it in `fgf-core` with a versioned test guarantees zero coupling.
