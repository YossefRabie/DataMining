# Person 4 — Evaluation, UI & Integration Owner

**Your mission:** Prove the system works (student-wise CV), ship the Streamlit app, and be able to
assemble + verify the entire submission from a clean state.

**You own:** `evaluate_canvas.py`, `evaluate()` usage, `app.py` · Notebook §7, §9 ·
Report sections: *Evaluation & Results*, *Interface* · Graphs: NDCG-by-method chart, weight ablation ·
Final integration & submission checklist.

---

## 1. Theory you must understand

### Offline evaluation, leak-free
Hide each test student's **last term** (course-start quarter), predict from earlier terms only.
Truth = last-term courses **not already attempted** earlier. Training uses other students' full
histories (past cohorts — legitimately known at prediction time; the test student's own last term
is never seen).

### Why student-wise 5-fold CV (not a single split, not "train on early terms only")
- Canvas courses repeat across quarters, but a model must still generalise to *new students* —
  the deployment case. Student folds measure exactly that; every student is tested once.
- Seed fixed (42). Report mean metrics over folds — code in `evaluate_canvas.py::cv_evaluate`.

### Metrics @ k=5 (memorize the plain-English versions)
- **Precision@5** = hits/5 — *of our suggestions, how many were right?* (Ceiling is low: truth averages ~2 courses.)
- **Recall@5** = hits/|truth| — *of what they actually took next, how much did we find?*
- **HitRate@5** = % students with ≥1 hit.
- **NDCG@5** — rank-aware quality, 1.0 = perfect ordering. Our headline metric.

### Results to recite (5-fold CV, FP-Growth ≡ Apriori, min_support 0.01, tuned weights)

| Method | P@5 | R@5 | Hit@5 | NDCG@5 |
|---|---|---|---|---|
| random | 0.013 | 0.031 | 0.062 | 0.023 |
| popularity | 0.083 | 0.230 | 0.363 | 0.181 |
| rules | 0.095 | 0.272 | 0.420 | 0.227 |
| item-CF | 0.054 | 0.153 | 0.248 | 0.117 |
| user-CF | 0.091 | 0.255 | 0.387 | 0.215 |
| grade alone | 0.017 | 0.048 | 0.086 | 0.040 |
| **hybrid (tuned)** | **0.096** | **0.276** | **0.421** | **0.240** |

Weight ablation (CV NDCG): grade-heavy default 0.204 → grade-light 0.227 → no-grade 0.233 →
**rules-heavy 0.240 (adopted)**: rules .50, user .20, item .10, interest .10, affinity .05, grade .05.
Honest reading: hybrid best overall; rules close second; grade component is a *readiness* signal
(predicts performance, not enrollment) — small weight by design.

### The Streamlit app (`app.py`)
- `load()` cached (`@st.cache_resource`): reads the 3 CSVs (codes as strings!), trains the hybrid on all
  2,313 students once per (algorithm, thresholds) selection.
- Sidebar: Apriori/FP-Growth, thresholds (default support 0.02), hybrid-weight sliders, Top-k, student mode.
- *Existing student*: pick ID + history horizon (term index). *New student*: completed courses **with grades**,
  interests, expected study hours/week, attendance/activity ratio.
- Tabs: **Recommendations** (cards: course, discipline, reason, **predicted grade**, component breakdown chart) ·
  **Learning path** (multi-term plan with predicted grades + goal view) ·
  **Association rules** (mined table) · **Transcript** (courses with grades + pass status).

## 2. Your code, step by step

| Piece | What it does |
|---|---|
| `recsys.evaluate(rec, ds, test_ids, methods, k)` | hides last term; truth excludes already-attempted; returns P/R/Hit/NDCG per method |
| `evaluate_canvas.py` | 5-fold CV × {FP-Growth, Apriori} × supports {0.01, 0.02}; prints rules/fold (341–362 @0.01) |
| Notebook §7 | same CV in notebook + NDCG chart + weight ablation + Apriori-vs-FP-Growth CV check |
| `app.py` | cached production training on all students; `grade_known`-aware grade model inside |
| `build_notebook.py` | regenerates the .ipynb embedding current `recsys.py`/`app.py` — rerun after any code change, then re-execute |

## 3. Your tasks (checklist)

- [ ] Run `python evaluate_canvas.py`; reproduce the table above exactly. Screenshot NDCG chart + ablation.
- [ ] App tour rehearsal: existing student (hide last term) → new student (3 courses with grades + hours/attendance) → move weight sliders → rules tab. Capture 3–4 screenshots.
- [ ] VS Code: `F5` → Streamlit app on http://localhost:8501 works; notebook kernel = Python 3.12; Run All clean.
- [ ] Final integration pass (§4) from a clean run, in order, without skipping steps.

## 4. Final integration checklist (submission day)

```bash
pip install -r requirements.txt
python prepare_canvas.py      # expect: 2313 / 185 / 10112, graded rows 3994
python evaluate_canvas.py     # expect: hybrid NDCG@5 ≈ 0.240, Apriori ≡ FP-Growth
# Notebook: Run All (expect: compile OK cell; rules count printed from full training)
streamlit run app.py          # existing + new student flows; predicted grades shown
```

Also verify: `data/cleaning_log.csv` exists · `data/raw/canvas/` untouched · no Georgia/Harvard/synthetic
folders remain (removed at the Canvas switch) · numbers in `DOCUMENTATION.md`/`REQUIREMENTS_CHECK.md`
match fresh outputs — if they drift, fix the docs, never the reverse.

## 5. Your 3-minute presentation script

> "Evaluation uses student-wise five-fold cross-validation: train on past cohorts, hide each held-out
> student's last term, and try to recover the new courses they actually viewed. The hybrid reaches
> precision@5 of 0.096 and NDCG of 0.240, against 0.181 for popularity and 0.023 for random; every
> learned method beats both baselines. Ablation shows the grade component ranks poorly alone — it
> predicts performance, not enrollment — so cross-validation tunes its weight down to five percent
> while keeping it for predicted-grade readiness. I also run the deployed Streamlit app live:
> existing-student replay, a new student entered with grades and study behaviour, recommendations
> with reasons, and the mined-rules table."

## 6. Viva Q&A (your part)

1. **Why student folds instead of a time split?** → Deployment predicts for students whose future terms are unknown but whose *peers'* histories are known; student CV matches that and uses all 2,313 students as tests.
2. **Is training on other students' later terms leakage?** → No — past-cohort data is available at prediction time. Leakage would be the test student's own last term, which is always hidden.
3. **Why exclude already-attempted courses from truth?** → Eligible recommendations can never include them; counting them would penalise every method for impossible predictions.
4. **Precision@5 is only ~0.10 — is the model bad?** → Random is 0.013 and popularity 0.083; with ~185 courses and ~2 truth courses per student, 0.096 is a 7× lift over random. Judge relative to baselines, and by NDCG.
5. **Why keep a grade component that ranks at 0.040 alone?** → It answers a different question — "likely to do well?" — shown as predicted grade and used at small weight after ablation (0.05). In CV ablation the tuned hybrid with it (0.240) still edges the no-grade variant (0.233), and it provides the readiness explanation rules/CF cannot.
6. **How do you know the app is correct?** → Cached training keyed by (algorithm, thresholds); headless AppTest + manual tour of both student flows; notebook and app share `recsys.py` verbatim via the `%%writefile` cells.
