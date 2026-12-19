# gemini-decision-1 A/B: titles-only vs titles + 3-digit subsectors

Date: 2026-12-17

## Question

Does giving the decision model the 3-digit NAICS subsector classes (as extra
description text under each 2-digit sector criterion) improve its 2-digit
sector choice, compared with titles-only?

## Method

- **Gold set:** employers already labeled by `gemini-4-argon` with top-1
  probability > 0.8 (n = 3,643; 3,636 have usable
  `analytical_filings` details).
- **Sample:** 500 employers drawn randomly (seed 42) from the gold set.
- **Model / endpoint:** `gemini-decision-1` on the System One decisions endpoint
  (`POST https://opencode.ai/inference/go/systemone/v1/systemone`), one `choice`
  question over the 20 2-digit sectors; the task prompt (`state`) is the same
  employer block as the pipeline (name, filing year, city/state, unit
  description).
- **Baseline criteria:** sector title only (e.g. `54: Professional, Scientific, and Technical Services`).
- **Enriched criteria:** sector title + its 3-digit subsector titles from
  `naics_subsectors.json` (e.g. `54: ... — Subsectors: ...; ...`).
  Criteria text: baseline 588 chars vs
  enriched 4,485 chars.
- **Paired results:** 500 of 500 sampled employers succeeded on both variants.
- Ran live on 2026-12-17; no labels were written to `llm_naics_labels`.

## Headline metrics (paired, n = 500)

| Metric | Baseline (titles) | Enriched (+3-digit subsectors) | Δ |
|---|---|---|---|
| Agreement with gold (top-1) | 97.20% (486/500) | 97.00% (485/500) | -0.20 pp |
| Gold in top-2 | 98.80% | 99.20% | +0.40 pp |
| MRR of gold sector | 0.983 | 0.982 | -0.000 |
| Mean P(gold) | 0.914 | 0.915 | +0.001 |
| Mean top-1 probability | 0.923 | 0.926 | +0.002 |
| Mean margin (p1 − p2) | 0.873 | 0.879 | +0.006 |
| Median margin (p1 − p2) | 0.965 | 0.971 | +0.006 |
| Agreement when top-1 > 0.8 | 99.8% of 441 | 100.0% of 437 |  |

## Paired flips

| Outcome | Employers |
|---|---|
| right → right | 480 |
| wrong → wrong | 9 |
| wrong → right (fixed) | 5 |
| right → wrong (regressed) | 6 |

- both-wrong cases: 9 (same wrong guess: 8; different wrong guess: 1)

### Fixes (baseline wrong → enriched right)

| Employer | Gold | Baseline top-1 (p1) | Enriched top-1 (p1) |
|---|---|---|---|
| Alsco, Inc. | 81 | 56 (0.46) | 81 (0.39) |
| 9W Halo OpCo LP d/b/a Angelica | 81 | 56 (0.34) | 81 (0.42) |
| Westhampton Free Library | 51 | 81 (0.42) | 51 (0.95) |
| ALSCO | 81 | 56 (0.51) | 81 (0.57) |
| All Creatures Animal Hospital | 54 | 81 (0.37) | 54 (0.54) |

### Regressions (baseline right → enriched wrong)

| Employer | Gold | Baseline top-1 (p1) | Enriched top-1 (p1) |
|---|---|---|---|
| Brinks, Inc. | 56 | 56 (0.66) | 48-49 (0.73) |
| Brock Services, LLC | 23 | 23 (0.49) | 56 (0.44) |
| BRINKS GLOBAL SERVICES USA, INC. | 56 | 56 (0.53) | 48-49 (0.73) |
| GATEWAY SECURITY, INC. | 56 | 56 (0.71) | 48-49 (0.56) |
| GARDA CL ATLANTIC, INC. | 56 | 56 (0.64) | 48-49 (0.74) |
| GARDA CL Central, Inc. | 56 | 56 (0.53) | 48-49 (0.55) |

## Per-sector agreement (gold sectors with n ≥ 10)

| Sector | n | Baseline | Enriched | Δ |
|---|---|---|---|---|
| 62 | 106 | 99.1% | 99.1% | +0.0 pp |
| 31-33 | 75 | 98.7% | 98.7% | +0.0 pp |
| 56 | 63 | 100.0% | 92.1% | -7.9 pp |
| 23 | 41 | 95.1% | 92.7% | -2.4 pp |
| 44-45 | 36 | 100.0% | 100.0% | +0.0 pp |
| 48-49 | 34 | 100.0% | 100.0% | +0.0 pp |
| 72 | 31 | 100.0% | 100.0% | +0.0 pp |
| 42 | 23 | 100.0% | 100.0% | +0.0 pp |
| 22 | 17 | 100.0% | 100.0% | +0.0 pp |
| 51 | 17 | 94.1% | 100.0% | +5.9 pp |
| 81 | 16 | 75.0% | 93.8% | +18.8 pp |
| 61 | 12 | 91.7% | 91.7% | +0.0 pp |
| 53 | 11 | 90.9% | 90.9% | +0.0 pp |

## Token usage (paired results)

| Variant | Prompt tokens | Completion tokens | Avg prompt / employer |
|---|---:|---:|---:|
| Baseline | 228,703 | 0 | 457 |
| Enriched | 553,203 | 0 | 1,106 |

Decision models bill input tokens only ($0.10 per 1M tokens on Go), so the
paired test cost roughly $0.08 in total.

## Takeaway

Giving the decision model the 3-digit subsector names made **no meaningful
difference** to its 2-digit choice: top-1 agreement moved from 97.20% to 97.00%
(5 fixes vs 6 regressions out of 500), while top-2 coverage, mean P(gold), and
margins were essentially unchanged (+0.001 to +0.006). Gains were concentrated
in 81 (+18.8 pp) and 51 (+5.9 pp); the main regression was five security firms
(Brinks, Garda, Gateway Security) flipping from 56 → 48-49, plus one
construction firm flipping 23 → 56. Enriched criteria used ~2.4× the input
tokens (457 → 1,106 prompt tokens per employer) for no net accuracy gain.

**Recommendation:** keep titles-only criteria for the 2-digit decision model.
If 3-digit subsectors are wanted, ask a separate `choice` question over the
subsectors under the chosen sector rather than expanding the 2-digit criteria.

## Gold audit of the 11 flipped employers

All 11 flipped employers were checked manually against the argon rationale and
the NAICS hierarchy. **Argon is correct on all 11**, so none of the flips
corrected an argon error. "Fix" below means the variant moved from wrong to
matching argon; "regression" means it moved away from a correct argon label.

| Outcome | Employer | Argon top-1 (p) | Argon top-2 | Baseline | Enriched | Audit |
|---|---|---|---|---|---|---|
| fix | Alsco, Inc. | **81** (0.90) | 48-49 (0.10) | 56 (0.46) | 81 (0.39) | Argon correct: linen/uniform rental → NAICS 81233 Linen Supply (81) |
| fix | 9W Halo OpCo LP d/b/a Angelica | **81** (0.90) | 48-49 (0.10) | 56 (0.34) | 81 (0.42) | Argon correct: healthcare/industrial linen laundry (81) |
| fix | Westhampton Free Library | **51** (0.90) | 61 (0.10) | 81 (0.42) | 51 (0.95) | Argon correct: libraries/archives → NAICS 5192 (51) |
| fix | ALSCO | **81** (0.90) | 56 (0.10) | 56 (0.51) | 81 (0.57) | Argon correct: linen/uniform rental → 81233 (81) |
| fix | All Creatures Animal Hospital | **54** (0.95) | 81 (0.05) | 81 (0.37) | 54 (0.54) | Argon correct: veterinary services → NAICS 541940 (54) |
| regression | Brinks, Inc. | **56** (0.90) | 48-49 (0.10) | 56 (0.66) | 48-49 (0.73) | Argon correct: armored car/security → NAICS 5616 (56) |
| regression | BRINKS GLOBAL SERVICES USA, INC. | **56** (0.90) | 48-49 (0.10) | 56 (0.53) | 48-49 (0.73) | Argon correct: 5616 (56) |
| regression | GATEWAY SECURITY, INC. | **56** (0.90) | 48-49 (0.10) | 56 (0.71) | 48-49 (0.56) | Argon correct: security guard/patrol → 5616 (56) |
| regression | GARDA CL ATLANTIC, INC. | **56** (0.92) | 52 (0.08) | 56 (0.64) | 48-49 (0.74) | Argon correct: armored car/cash logistics → 561613/5616 (56) |
| regression | GARDA CL Central, Inc. | **56** (0.90) | 48-49 (0.10) | 56 (0.53) | 48-49 (0.55) | Argon correct: armored car/cash transport → 561613/5616 (56) |
| regression | Brock Services, LLC | **23** (0.90) | 56 (0.10) | 23 (0.49) | 56 (0.44) | Argon correct: mechanical insulation/specialty trade contractor → 2382 (23) |

### Why the enriched regressions happened

The enriched criteria under 48-49 include "488 Support Activities for
Transportation" and "492 Couriers and Messengers". The bargaining-unit text for
the five armored-car firms is full of "drivers" and "messengers", so the model
latched onto those job titles and moved the employer from 56 to 48-49 —
even though the employer's actual business is security (5616), not
transportation. The titles-only baseline just saw "Transportation and
Warehousing" and did not trigger this. This confirms that the 6 regressions are
real errors introduced by the enriched criteria, not measurement noise.

**Audit conclusion:** 0 of 11 flips corrected an argon error. The 5 "fixes"
were baseline catching up to argon; the 6 "regressions" were genuine mistakes
induced by the subsector descriptions. This strengthens the recommendation to
keep titles-only criteria for the 2-digit decision model.

## Raw detail

Per-employer probabilities for both variants:
`/tmp/opencode/ab_decision_results.json`.
