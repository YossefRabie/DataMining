# Project 2 — Requirements Compliance Check

Brief (Data Mining Final Project Ideas 2026/2027, Project 2: Personalized Course Recommendation Application):

> *Suggests suitable courses based on previous grades, interests, completed courses, and learning behavior.
> Can use association rule mining or collaborative filtering. Algorithms: Association Rule Mining, Apriori,
> FP-Growth, Collaborative Filtering. Outcome: personalized courses or learning paths. Interface: Streamlit/Flask/Django.*

**Verdict: every brief item is met on the current Canvas Network dataset** (real grades + learning
behaviour + completed courses + interests, all used by the model). Coverage caveats (grades recorded
for 39.5% of cohort enrollments; survey behaviour for a subset) are documented in `DOCUMENTATION.md` §1/§6.

| # | Brief requirement | Status | Evidence in this project |
|---|---|---|---|
| 1 | Recommendation system suggesting suitable courses | ✅ Met | `HybridRecommender.recommend()` returns Top-k eligible courses with scores, predicted grade, and `why` reasons (verified live in notebook §6/app) |
| 2 | Based on **previous grades** | ✅ Met | Recorded grades (`grade_known=1`, 3,994 cohort rows) feed the grade-weighted CF matrix and the gradient-boosting grade predictor (`prior_gpa` from earlier terms only, no leakage). Ungraded viewed courses use the documented 100 completion sentinel |
| 3 | Based on **interests** | ✅ Met | Course `discipline` tracks: derived top-2 interests per student, `INT:` basket tags, hybrid interest component; selectable for new students in `app.py`. Survey `primary_reason` additionally profiled in the data audit |
| 4 | Based on **completed courses** | ✅ Met | Viewed courses (documentation definition: >1 interaction) form baskets, the student×course matrix, and eligibility (not yet viewed). Cohort: 2,313 students × 185 courses, 10,112 enrollments |
| 5 | Based on **learning behavior** | ✅ Met | Behaviour proxies derived from real activity: `attendance` = days-active/course-length, `study_hours` = survey expected-hours midpoint (1,064 cohort users; train-median imputation otherwise). Both are features of the grade predictor, and attendance/study-hours are user inputs in the app's new-student form |
| 6 | Association Rule Mining | ✅ Met | `mine_rules()` + `RuleRecommender` (mlxtend), support/confidence/lift filtering, course-consequent scoring |
| 7 | Apriori | ✅ Met | Selectable in notebook/app; verified identical itemsets/rules/metrics to FP-Growth (341–362 rules/fold at min_support 0.01) |
| 8 | FP-Growth | ✅ Met (default in evals) | Same verified output as Apriori; notebook §3 timing comparison |
| 9 | Collaborative Filtering | ✅ Met | `UserCF` (k=25) and `ItemCF` (k=10), cosine similarity; individually evaluated (NDCG@5 0.215 / 0.117) |
| 10 | Outcome: personalized courses | ✅ Met | Per-student Top-5 from the student's own history, grades, interests and behaviour — different profiles produce different lists (notebook §6) |
| 11 | Outcome: learning paths | ✅ Met (sequential) | `plan_semesters()` builds multi-term plans using predicted grades (notebook §8, app Learning path tab). Caveat: no prerequisite graph in source, so paths are sequential recommendations |
| 12 | Interface: Streamlit / Flask / Django | ✅ Met (Streamlit) | `app.py`: sidebar (algorithm, thresholds, weights, existing/new student with grades+behaviour inputs), tabs = Recommendations / Learning path / Association rules / Transcript |

## Evaluation evidence

Student-wise 5-fold CV (train on past cohorts → predict each test student's last-term new courses):
hybrid Precision@5 **0.096**, Recall@5 **0.276**, HitRate@5 **0.421**, NDCG@5 **0.240**
vs popularity 0.083/0.230/0.363/0.181 and random 0.013/0.031/0.062/0.023
(`python evaluate_canvas.py`; notebook §7). Weights were CV-tuned (rules-heavy best; grade component
kept at 0.05 — it predicts performance/readiness, not enrollment, so it ranks weakly alone, NDCG 0.040).

## Why Canvas (dataset-choice evidence)

Profiled candidates: Georgia Tech transcripts (43 courses, **no grades/behaviour**), HarvardX 2013
(grades/behaviour but only **5 courses**, 489 users explored ≥2), Canvas Network (238 courses,
grades + behaviour + disciplines + survey interests — **all four brief signals**). Canvas was adopted
and the earlier datasets removed from the project; see `DOCUMENTATION.md` §1.

## How to re-verify in 2 minutes

```bash
python evaluate_canvas.py     # CV table (rows 6–10)
streamlit run app.py          # UI (row 12): existing-student replay + new-student grades/behaviour form
# Notebook §3 verifies Apriori ≡ FP-Growth itemsets (rows 7–8); §6 shows per-profile personalization (row 10)
```
