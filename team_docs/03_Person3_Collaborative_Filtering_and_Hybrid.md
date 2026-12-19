# Person 3 — Collaborative Filtering, Grade Model & Hybrid Owner

**Your mission:** Build the two similarity recommenders, the grade predictor (now with *real* grades
and behaviour), and the final hybrid — with an explanation attached to every suggestion.

**You own:** `build_matrix()`, `UserCF`, `ItemCF`, `GradeModel`, `HybridRecommender`, `plan_semesters` in `recsys.py` ·
Notebook §4–§6, §8 · Report sections: *Collaborative Filtering*, *Grade Prediction*, *Hybrid Recommender* ·
Graphs: matrix heatmap, similar-courses chart, grade-model feature importances.

---

## 1. Theory you must understand

### The student × course matrix (grade-weighted implicit feedback)
Rows = 2,313 students, columns = 185 courses. Cell = recorded grade/100 if passed (≥50), 1.0 for
viewed-but-ungraded (completion sentinel), else 0. Viewed density ≈ 10,112/(2,313×185) ≈ 2.4%.
A 0 means "not viewed" — implicit feedback, never a dislike.

### Cosine similarity
`sim(a,b) = (a·b)/(‖a‖‖b‖)` — overlap pattern regardless of activity volume.

### User-based CF ("students like you")
Cosine to all training students (self explicitly excluded), keep **k=25** neighbours with sim>0,
score each course by similarity-weighted neighbour grades/completions.
**CV result: NDCG@5 0.215** — strong on Canvas.

### Item-based CF ("courses like the ones you completed")
Course–course cosine (k=10 neighbours kept, diagonal zeroed). Score = similarity-weighted share of
neighbour courses already completed. **CV: NDCG@5 0.117** — weakest learner here; say so honestly
(popularity structure dominates this catalog).

### Grade prediction — the component that uses grades + behaviour
Gradient boosting trained **only on recorded-grade rows** (`grade_known=1`, 3,994 cohort rows).
Features known *before* the term (no leakage):
- `prior_gpa` — mean of the student's *recorded* grades in earlier terms only (sentinels excluded)
- `study_hours` — survey expected hours (train-median imputed where unanswered)
- `attendance` — days-active/course-length proxy
- `course_mean` — train-set mean grade of the course (difficulty proxy)
- `interest_match`, `semester`, `popularity`

Smoke-split result: RMSE ≈31.8 vs course-average baseline 34.5 (notebook §5 prints its own split).
**Key insight for viva:** grade-alone NDCG@5 is only 0.040 — because it predicts *performance*,
not *enrollment*. Students enrol in hard and easy courses alike. So its hybrid weight is small
(0.05) but it powers the predicted-grade display and readiness explanations.

### Hybrid blending (CV-tuned)
Min-max normalize each component per student, then weight:
**rules 0.50 · user-CF 0.20 · item-CF 0.10 · interest 0.10 · affinity 0.05 · grade 0.05**
(CV variants: grade-heavy 0.204 → grade-light 0.227 → no-grade 0.233 → rules-heavy **0.240** NDCG@5, adopted).
Every recommendation's `why` cites the firing rule, interest match, similar students, or predicted grade
("predicted grade 82 from your prior grades & learning behaviour").

### Cold start
New student: app collects completed courses *with grades* + expected hours + attendance → grade model and
interest still score everything; CF/rules need shared history. New course: only popularity/grade-mean signals.

## 2. Your code, step by step (`recsys.py`)

| Piece | What it does |
|---|---|
| `build_matrix()` | grade/100 for passed (recorded grades weight by performance; sentinels = 1.0) |
| `UserCF(k=25)` | cosine neighbours excluding self; weighted-average scores |
| `ItemCF(k=10)` | trimmed course–course cosine (`sim_full` for charts); neighbour-share scores |
| `grade_frame()` | recorded-grade rows with pre-term features; `prior_gpa` cumulative over earlier terms only |
| `GradeModel` | gradient boosting; course/popularity means + behavior medians stored at fit; `predict()` clips 0–100 |
| `HybridRecommender.components()` | per eligible course: `rules, user, item, interest, affinity, pred_grade, grade, popularity, hybrid` |
| `recommend()` | Top-k + reasons + `predicted_grade` + `track_affinity` |
| `plan_semesters()` | recommend → advance with predicted grades → repeat |

## 3. Your tasks (checklist)

- [ ] Notebook §4: matrix heatmap (first 400 students) + ItemCF most-similar to the most popular course. Screenshot.
- [ ] Notebook §5: grade-model held-out RMSE/MAE vs baseline + feature-importance chart. Explain the top features in plain English.
- [ ] Notebook §6: Top-5 for `S0001` hidden-last-term profile; read the `why`/`predicted_grade` columns aloud.
- [ ] Interest sensitivity (§6): `()` vs Computer Science vs Education — say which component moved the ranking.
- [ ] Learning plan (§8): 3-term plan with predicted grades; explain the advance loop.
- [ ] Report sections: implicit feedback → cosine → UserCF → ItemCF → grade model (features/no-leakage) → hybrid weights (CV tuning table) → cold start.

## 4. Your 3-minute presentation script

> "Collaborative filtering uses cosine similarity on the student-by-course matrix, where recorded grades
> weight the entries and ungraded completions count as one. User-based CF scores courses by the 25 most
> similar students; item-based CF by similarity to courses already completed. On Canvas, user-CF reaches
> NDCG 0.215 while item-CF is weaker at 0.117. The grade model is gradient boosting trained only on the
> 3,994 recorded grades, using prior GPA from earlier terms only — no leakage — plus attendance and
> expected study hours, and it beats a course-average baseline. But predicting grades is not predicting
> enrollment, so cross-validation tunes its hybrid weight down to 0.05, rules up to 0.50, giving the final
> hybrid NDCG of 0.240 — with a reason and a predicted grade attached to every suggestion."

## 5. Viva Q&A (your part)

1. **Why cosine, not Euclidean?** → Measures overlap pattern independent of how many courses each student viewed.
2. **Why exclude self from neighbours?** → Self-similarity 1.0 would echo the student's own history (leakage).
3. **Why does the grade component rank so badly alone (0.040)?** → It predicts performance, not choice. Enrollment follows interest/popularity/curriculum; predicted-easy courses are often unpopular. Hence small weight + readiness role.
4. **How is leakage prevented in `prior_gpa`?** → Cumulative mean shifted by term: only earlier terms' recorded grades count for a given term's row.
5. **Why min-max normalize?** → Components live on different scales (confidence×lift vs 0–1); without it, scale silently dictates rank.
6. **Rules (0.227) nearly tie the hybrid (0.240) — is CF/grade pointless?** → Hybrid wins every metric vs each single method (P@5 .096 vs rules .095, R@5 .276 vs .272) and is robust for cold-start profiles where rules don't fire; margins are honestly small at this scale.
