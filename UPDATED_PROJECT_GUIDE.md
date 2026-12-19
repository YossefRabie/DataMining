# Updated Project Guide — Personalized Course Recommendation System

**Date:** 19 December 2026 · **Status:** All checks passing (see `TEST_REPORT.md`) ·
**Dataset:** Canvas Network Person-Course (DOI `10.7910/DVN/1XORAL`) · **Interface:** Streamlit

> This guide supersedes the earlier project documents. It describes the **current** system —
> including the latest additions (SVD, sequential mining, in-app evaluation, saved profiles,
> unit tests) — and the updated division of work for the team of four.
> Older documents listed in §7 are proposed for cleanup after your approval.

---

## 1. What the project does

For each student, the system ranks suitable **next-term courses** from four signals —
**previous grades, interests, completed (viewed) courses, and learning behaviour** — and explains
every suggestion. It also builds multi-term learning plans. Everything runs from a data pipeline
of three CSV tables through `recsys.py` into a Streamlit app and an executable notebook.

**Current verified performance** (student-wise 5-fold CV, hide last term, k = 5):

| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---|---|---|---|
| Random | 0.013 | 0.031 | 0.062 | 0.023 |
| Popularity | 0.083 | 0.230 | 0.363 | 0.181 |
| Association rules | 0.089 | 0.251 | 0.390 | 0.203 |
| Item-based CF | 0.077 | 0.215 | 0.336 | 0.176 |
| User-based CF | 0.092 | 0.263 | 0.399 | 0.221 |
| SVD | 0.061 | 0.172 | 0.278 | 0.147 |
| **Sequential mining** | **0.130** | **0.367** | **0.521** | **0.309** |
| Grade prediction alone | 0.017 | 0.047 | 0.082 | 0.038 |
| **Hybrid (current)** | **0.120** | **0.339** | **0.480** | **0.287** |

Headline: the sequential miner is the strongest single method; the hybrid is second and best-or-tied
on robustness/explanations. Apriori ≡ FP-Growth (identical itemsets/metrics, verified).

## 2. Data (unchanged pipeline, current numbers)

- Raw: 325,199 person-course rows · 224,914 users · 238 courses (`prepare_canvas.py`)
- Cleaned cohort: **2,313 students · 185 courses · 10,112 viewed enrollments**
- Recorded grades: 3,994 rows (`grade_known=1`, 39.5%); ungraded viewed courses are completions
  weighted `ungraded_weight=0.5` in the CF/SVD matrix (recorded grades use grade/100)
- Terms = course-start quarters (2014Q1–2015Q3); interests = top-2 disciplines;
  behaviour = attendance proxy (days-active/course-length) + survey expected-hours (1,064 users)
- Full audit: `data/cleaning_log.csv` + `TEST_REPORT.md` §2

## 3. What's new in the latest version

| Addition | Where | What it does |
|---|---|---|
| **Sequential pattern mining** | `SequenceMiner` in `recsys.py` | Mines directed transitions A (earlier term) → B (later term) with count/confidence/lift; scores candidates by best predecessor transition (`conf × log1p(count)`); infers learning paths when no prerequisites exist. **Strongest single method (NDCG 0.309), hybrid weight 0.45** |
| **SVD recommender** | `SVDRecommender` (TruncatedSVD, 32 components) | Latent-factor reconstruction scores from the student×course matrix (NDCG 0.147) |
| **Beta-shrunk CF** | `UserCF(beta=5.0)`, `ItemCF(k=15, beta=5.0)` | Similarities shrunk by co-rated support `min(common,β)/β` — small overlaps trusted less (ItemCF improved 0.117 → 0.176) |
| **Ungraded-weight matrix** | `build_matrix(..., ungraded_weight=0.5)` | Recorded grades contribute grade/100; ungraded completions contribute 0.5 — evidence strength now matches data quality |
| **In-app Apriori vs FP-Growth benchmark** | `compare_rule_miners()` in `app.py` (Rules tab, cached) | Live timing/itemset/rule comparison at current thresholds |
| **In-app evaluation tab** | `app.py` Evaluation tab | Sampled last-term holdout (50–500 students) with per-method P/R/Hit/NDCG table + chart, on demand |
| **Saved profiles + feedback** | `data/saved_profiles.json`, `data/feedback.csv` (gitignored runtime files) | Save/load student presets in the sidebar; bookmark buttons on recommendation cards record feedback |
| **Course search + track filter** | New-student sidebar | Find courses by code/name; restrict picker by discipline |
| **Unit tests** | `tests/test_recsys.py` (7 tests) | Split-list, profile advance, prerequisites/paths, no-leakage `upto`, matrix ungraded separation, all models incl. SVD/seq, fit/plan/evaluate — **all passing** |
| **Pinned requirements + portable VS Code settings** | `requirements.txt`, `.vscode/settings.json` | Exact versions (pandas 3.1.2, streamlit 1.68.0, …); no machine-specific interpreter path |

Current hybrid weights (`DEFAULT_WEIGHTS` in `recsys.py`):
`seq 0.45 · rules 0.20 · user 0.15 · item 0.05 · svd 0.05 · interest 0.05 · affinity 0.025 · grade 0.025`.

## 4. Updated division of work (team of four)

### Person 1 — Data & Cleaning
- **Owns:** `prepare_canvas.py`, `data/raw/canvas/` (read-only), `data/cleaning_log.csv`, Notebook §1, EDA figures.
- **Must explain:** structural grade missingness (`grade_known`), viewed-as-completed definition,
  catalog/cohort filters (500 registrations; ≥3 viewed across ≥2 quarters), ungraded-weight semantics,
  behaviour-proxy formulas, anonymization.
- **Deliverables:** cleaning audit table, cohort counts (2,313/185/10,112), grade-distribution chart.

### Person 2 — Association Rules & Sequential Mining
- **Owns:** `mine_rules`, `RuleRecommender`, `SequenceMiner` in `recsys.py`; Notebook §3 + sequential results; Rules-tab benchmark logic (`compare_rule_miners` in `app.py`).
- **Must explain:** support/confidence/lift and Apriori≡FP-Growth verification; temporal transitions
  A→B across terms, `conf × log1p(count)` scoring, inferred `path_to` without prerequisites;
  why seq is the strongest single method (0.309).
- **Deliverables:** timing table, top rules, transition examples, Apriori-vs-FP-Growth demo.

### Person 3 — CF, SVD, Grade Model & Hybrid
- **Owns:** `build_matrix`, `UserCF`/`ItemCF` (beta), `SVDRecommender`, `GradeModel`, `HybridRecommender`, `plan_semesters`; Notebook §4–§6, §8.
- **Must explain:** cosine CF + shrinkage, TruncatedSVD reconstruction, grade features with
  leakage-free `prior_gpa` (recorded grades only), hybrid normalization/weights and why grade keeps
  a small weight (predicts performance, not enrollment).
- **Deliverables:** matrix heatmap, similar-courses list, grade-model RMSE vs baseline (30.4 vs 33.2),
  recommendation cards with reasons, learning plan.

### Person 4 — Evaluation, UI, Tests & Integration
- **Owns:** `evaluate_canvas.py`, `evaluate()` usage, `app.py` (all tabs incl. Evaluation, saved profiles,
  feedback, search/filter), `tests/` suite stewardship, `TEST_REPORT.md`, repo/submission assembly.
- **Must explain:** student-wise CV protocol (hide last term, attempted excluded from truth),
  all metrics + seq-vs-hybrid reading, AppTest/live demo flow, how to reproduce every number.
- **Deliverables:** CV table, NDCG chart, live app demo, test report, clean git history.

**Shared:** everyone reads §1–§3 of this guide + the glossary in the (superseded) common doc's terms
below; each person re-runs their section and keeps screenshots; Person 4 integrates.
**Cross-coverage:** P1↔P2 (baskets), P2↔P3 (seq is a hybrid component), P3→P4 (app component chart).

## 5. How to run / verify (current)

```bash
pip install -r requirements.txt
python prepare_canvas.py                 # 2313 / 185 / 10112
python -m unittest discover -s tests -v  # Ran 7 tests, OK
python evaluate_canvas.py                # hybrid NDCG@5 ≈ 0.287; seq ≈ 0.309
streamlit run app.py --server.port 8502  # 5 tabs; use 8502 if 8501 is busy
```

## 6. Documents to show the TA now

1. **This guide** (`UPDATED_PROJECT_GUIDE.md`) — current overview + division
2. **`TEST_REPORT.md`** — proof everything was actually run (tests, CV, notebook, AppTest)
3. **Executed notebook** — live walkthrough of each algorithm section
4. **Live Streamlit app** — recommendations, reasons, predicted grades, evaluation tab

## 7. Old-document cleanup — awaiting your approval (nothing deleted yet)

Superseded by the sections above (stale results/weights, pre-SVD/sequence content):

| Candidate for deletion | Why it's superseded |
|---|---|
| `DOCUMENTATION.md` | Pre-SVD/sequence numbers (hybrid 0.240, old weights/features) — replaced by §1–§3 here |
| `REPORT_FOR_TA.md` | Same stale results/weights — replaced by §1–§6 here |
| `REQUIREMENTS_CHECK.md` | Same stale evaluation/weights — replaced by §1/§3 here |
| `team_docs/00…05` (6 files) | Pre-SVD division/results — replaced by §4 here |
| `Course Recommendation System - Documentation.pdf` | PDF export of the superseded `DOCUMENTATION.md` |
| `README.md` | Quick-start still works, but its numbers/feature list are stale — keep only if you want a GitHub landing page (recommend: rename this guide to `README.md` instead) |

**Keep regardless:** `TEST_REPORT.md`, the notebook, code, `data/`, the brief PDF,
`.vscode/`, `requirements.txt`.

*No files were changed or deleted to create this guide. Reply with your approval choice
(e.g. “delete superseded” / “keep all” / “delete team_docs only”) and the cleanup will be executed then.*
