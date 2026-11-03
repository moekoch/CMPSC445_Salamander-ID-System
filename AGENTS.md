# AGENTS.md

Guidance for any human or AI agent working in this repository. Read this before writing code, touching data, or making modeling decisions.

---

## 1. Project Objective

Build a computer vision system that, given a photograph of a captured salamander, can:

1. Determine whether the salamander has likely been captured and documented before.
2. If so, predict which previously identified salamander it most likely represents.
3. Return the most likely Salamander ID, with a similarity/confidence score.
4. If no sufficiently confident match exists, flag the photo as a potential new individual for human verification.

Salamanders are distinguished primarily by unique dorsal (back) spot patterns. The system assists biologists by reducing manual visual comparison across thousands of archived photographs.

This is a **half-semester academic project**. Scope, data, and compute are limited — prioritize a working, defensible pipeline over an ambitious one.

---

## 2. Chosen Approach (and why)

**Retrieval + similarity ranking using a frozen pretrained ResNet18 — not a trained classifier.**

Rationale:
- ~600 unique known IDs is too many classes to classify from scratch, and too few images per class to train reliably.
- Dorsal spot patterns are fine-grained and domain-specific; ImageNet pretraining won't be perfect, but fine-tuning on noisy, unverified ID labels risks overfitting and eats the timeline.
- A nearest-neighbor similarity pipeline is interpretable, fast to build, and matches how biologists already work (visual comparison against a gallery).

Pipeline stages: **Preprocess → Embed (ResNet18, frozen) → Compare (cosine similarity) → Threshold/flag → Evaluate (rank-1, mAP) by held-out individual.**

Do **not** replace this with an end-to-end trained CNN classifier unless the dataset and label quality materially improve. Do not propose training ResNet18 from scratch.

---

## 3. Confidence Tiers (agreed thresholds)

| Top-1 cosine similarity | Action |
|---|---|
| > 0.85 | Suggest that ID as the match, with confidence band |
| 0.75 – 0.85 | Return top 3 candidates for biologist review |
| < 0.75 | Flag as "potentially new individual" |

These thresholds are starting points, not final — they must be tuned against the evaluation set (Section 6) before being trusted.

---

## 4. Spreadsheet Structure (source of truth: `SalamanderSizeData`)

The source workbook contains **annual capture/measurement logs**, not a clean identity-label table. Treat it as raw field data requiring cleaning before any modeling use.

### Original tabs
One tab per year, **2019–2025**. Row count ≈ 5,045 total. Each row is a capture/measurement record, not necessarily a unique individual — the same ID can and does appear multiple times within and across years.

Typical fields per row: `SalamanderID`, capture `Date`, image `Filename`, size/measurement fields, and free-text `Notes`.

### Derived/cleaned tabs (added during this project)
- **Project Data** — consolidated records across all years, with cleaned/canonical IDs.
- **CNN_Clean_Data** — records flagged usable for the vision pipeline, with data-quality flags applied.
- **Balanced_Candidates** — a 1:1 candidate set for training/evaluation experiments: 636 "first-observed" records and 636 "later-year" (candidate repeat) records per ID, max one of each per ID. **These are ID-based candidates, not verified biological recaptures.**
- **Ratio_Check / Repeat-New Ratio** — breakdown of records by repeat/new status:
  - ~1,756 records whose cleaned ID matches an ID from an earlier year (~35% of ID'd records)
  - ~1,297 additional same-year duplicate records
  - ~1,964 first-listed ID records
  - ~28 records with no ID
  - Only 135 rows have "Repeat" explicitly noted in the original Notes field — far fewer than the ID-match count, confirming Notes is not a reliable repeat label on its own.
- **DateYearConflict** — rows where the recorded `Date` year disagrees with the worksheet year (e.g., 2022-sheet rows dated 2026; one 2024 row dated 3024). This is a flag list for manual review, not a correction — chronology errors directly corrupt new/repeat labeling, so these rows should not be trusted for ordering until verified.
- **MetaData** — original field documentation; only covers 2019–2021 and needs updating to reflect 2019–2025 scope.

### Known data-quality issues (do not silently "fix" — flag and route to human review)
- **ID formatting inconsistency**: same animal can appear as `GC2-01`, `GC2-1`, `GC2 #1`, `GC2 -1`. IDs were matched after trimming whitespace and case-insensitive comparison, but punctuation/leading zeros were deliberately **not** auto-collapsed — some differences may represent genuinely distinct animals. A manually reviewed ID crosswalk is required before trusting matches further.
- **Date/year conflicts**: see DateYearConflict tab above (1,308 flagged rows).
- **Missing IDs**: 14 rows (2022), 14 rows (2025).
- **Duplicate filenames**: one each in 2020 and 2025 — check whether these are duplicate records, alternate images, or reused filenames.
- **No image quality/orientation metadata**: the spreadsheet has filenames but nothing about blur, lighting, angle, or whether the dorsal surface is even visible in frame. This must be assessed from the actual images during preprocessing (see Section 5), not assumed from the spreadsheet.
- **Row ≠ individual, row ≠ capture event**: multiple rows can be multiple photos of one encounter, or multiple encounters of one individual. Don't treat row counts as individual counts.

### Golden rule for any agent touching this data
Never assume an exact or fuzzy ID match equals a confirmed biological recapture, and never assume a non-match means a new individual. Both must ultimately be reconciled against actual image similarity and, ideally, biologist sign-off. The spreadsheet gives candidates and flags, not ground truth.

---

## 5. Preprocessing Requirements

- Filter out blurry (Laplacian variance threshold), poorly lit (brightness/contrast threshold), or non-dorsal images.
- Thresholds must be set via **manual review of ~100 first-listed IDs** before applying at scale — don't guess default thresholds and apply them to the full dataset.
- Crop to the dorsal region where feasible. Full-image alignment is not required or expected within the project timeline; cropping is a lighter-weight, achievable substitute.
- Log every filtering decision (kept/excluded + reason) — don't silently drop images.

---

## 6. Evaluation Strategy

- Hold out **50–100 IDs entirely** (not individual images) for validation/test.
- Split **by individual**, never randomly by image — random image splits leak near-duplicate photos of the same animal across train/test and inflate accuracy.
- Metrics: **rank-1 retrieval accuracy** and **mean average precision (mAP)** on held-out IDs.
- Use held-out performance to tune the confidence thresholds in Section 3 — don't ship default thresholds without this step.

---

## 7. Explicit Non-Goals / Guardrails for Agents

- Do not train a CNN from scratch on salamander images.
- Do not fine-tune ResNet18 end-to-end on the ~600 noisy ID labels as a first approach — it will overfit and consume timeline budget disproportionate to expected gain.
- Do not treat similarity scores as calibrated probabilities; they are relative ranking signals, tuned empirically against the held-out set.
- Do not auto-correct ID formatting, dates, or missing values in source data without flagging them for human review in a dedicated review tab/log.
- Do not rely on the Notes "Repeat" field as ground truth — it undercounts true repeats substantially (135 flagged vs. ~1,756+ ID-based candidates).

---

## 8. Repository Reference

Pipeline code lives under `src/` (`preprocess.py`, `feature_extractor.py`, `matcher.py`, `evaluate.py`, `utils.py`), configuration in `configs/config.yaml`, and data stages in `data/raw → processed → embeddings → splits`. See `docs/WORKFLOW.md` for the week-by-week execution plan and `docs/DATA_FORMAT.md` for expected file/directory conventions.
