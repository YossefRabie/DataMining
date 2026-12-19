# Project Test Report — Personalized Course Recommendation System

**Date:** 19 December 2026 · **Codebase tested:** commit `8ad921b` ("Add SVD + sequential mining, in-app evaluation and saved profiles")
**Verdict: ✅ PASS — the project runs end-to-end** (data rebuild → unit tests → CV evaluation → notebook → Streamlit app), with three minor warnings listed in §5.

## 1. Environment

| Component | Version |
|---|---|
| Python | 3.12.10 |
| pandas / numpy | 3.1.2 / 2.5.5 |
| scikit-learn / mlxtend | 1.10.0 / 0.25.0 |
| streamlit / matplotlib | 1.68.0 / 3.11.2 |

All versions match the pinned `requirements.txt`.

## 2. Checks run and results

| # | Check | Command | Result |
|---|---|---|---|
| 1 | Data rebuild from raw | `python prepare_canvas.py` | ✅ 325,199 raw rows → **2,313 students · 185 courses · 10,112 enrollments · 3,994 recorded grades**; log ends with the expected final-counts line |
| 2 | Syntax/compile | AST-parse all 6 Python files | ✅ `recsys.py`, `app.py`, `prepare_canvas.py`, `evaluate_canvas.py`, `build_notebook.py`, `tests/test_recsys.py` all parse |
| 3 | Unit tests | `python -m unittest discover -s tests -v` | ✅ **7/7 passed in 0.68 s** (split_list, profile advance, prerequisites/path, no-leakage `upto`, matrix ungraded-weight separation, models incl. SVD/SequenceMiner with no FutureWarning, fit/plan/evaluate with seq+svd present) |
| 4 | Cross-validation | `python evaluate_canvas.py` | ✅ Completed all 4 configurations (see §3) |
| 5 | Notebook execution | all code cells executed in order (writefile cells compared, not overwritten) | ✅ Exit 0, all cells ran (see §4) |
| 6 | Streamlit app | headless `AppTest.from_file('app.py').run()` | ✅ 0 exceptions, 0 errors, 5 tabs rendered (see §4) |

## 3. Evaluation results (student-wise 5-fold CV, hide last term, k = 5)

FP-Growth and Apriori gave **identical** rules/metrics at both supports (0.01: 341–376 rules/fold; 0.02: 122–147/fold):

| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---|---|---|---|
| Random | 0.013 | 0.031 | 0.062 | 0.023 |
| Popularity | 0.083 | 0.230 | 0.363 | 0.181 |
| Rules | 0.089 | 0.251 | 0.390 | 0.203 |
| Item-based CF | 0.077 | 0.215 | 0.336 | 0.176 |
| User-based CF | 0.092 | 0.263 | 0.399 | 0.221 |
| SVD | 0.061 | 0.172 | 0.278 | 0.147 |
| **Sequential mining (seq)** | **0.130** | **0.367** | **0.521** | **0.309** |
| Grade prediction alone | 0.017 | 0.047 | 0.082 | 0.038 |
| **Hybrid** | **0.120** | **0.339** | **0.480** | **0.287** |

Reading: every learned method beats random by ~10× and popularity clearly. The sequential miner is the
strongest single method (NDCG 0.309); the hybrid (0.287) is second. Since the current hybrid weights
were tuned before the sequential component was added, re-tuning weights toward `seq` is the obvious
next step (expected to close or reverse the 0.022 gap) — intentionally **not** changed during this test pass.

## 4. Notebook and app evidence

- **Notebook:** all code cells executed (exit 0). Rule-mining timing: identical itemsets for Apriori vs
  FP-Growth at every support (0.01: 571 itemsets/338 rules; 0.02: 222/137; 0.10: 14/3).
  Matrix density 0.0178 (2,313×185). Grade-model split: RMSE **30.40** vs course-average baseline
  **33.23** (n = 444 graded rows). CV cell reproduced the §3 table exactly. Embedded `recsys.py`
  copy is byte-identical to the current file.
- **Streamlit (headless):** 0 exceptions/errors; 5 tabs present. Default profile rendered:
  next term 8, 3 passed, prior recorded GPA 45, interests *Mathematics & Statistics; Professions and
  Applied Sciences*; recommendation cards showed predicted grades 56, 68, 61, 54, 65.

## 5. Warnings / follow-ups (none blocking)

1. **Stale embedded app copy in the notebook.** The notebook's `%%writefile app.py` cell content differs
   byte-wise from the current `app.py` (the `recsys.py` copy matches exactly). Running *Run All* in
   Jupyter would overwrite `app.py` with the embedded copy. **Action before submission:** regenerate
   the notebook from the current files (or sync that one cell), then re-run §2 checks 5–6.
2. **Hybrid weight re-tuning.** `seq` alone (0.309) beats the hybrid (0.287) because the weights predate
   the sequential component; a CV re-tune including a larger `seq` weight is recommended.
3. **Library warning in one unit test.** mlxtend emits a `RuntimeWarning: invalid value encountered in
   divide` when mining rules from a single basket with `min_support=0.99` (empty-rules edge case).
   The test passes; the warning originates inside mlxtend's certainty metric, not project code.
4. **Interest-sensitivity demo (notebook §6).** For student S0001 the Top-5 is unchanged across
   interest settings (sequential/rules signals dominate for this profile). Pick another student or
   raise the interest weight when demonstrating that control.

## 6. How to reproduce

```bash
pip install -r requirements.txt
python prepare_canvas.py                 # expect final line: 2313 / 185 / 10112
python -m unittest discover -s tests -v  # expect: Ran 7 tests, OK
python evaluate_canvas.py                # expect: hybrid NDCG@5 ≈ 0.287, Apriori ≡ FP-Growth
streamlit run app.py --server.port 8502  # expect: 5 tabs, recommendation cards with predicted grades
# Notebook: open in VS Code (Python 3.12 kernel) → Run All (see warning 5.1 before submitting)
```

## 7. Conclusion

All automated checks pass: the data pipeline rebuilds deterministically, unit tests pass, CV
evaluation completes with the hybrid at NDCG@5 0.287, the notebook executes end-to-end, and the
Streamlit app renders without errors. The two substantive follow-ups (notebook app-copy sync and
hybrid re-weighting toward the sequential component) are documented above and do not block a demo.
