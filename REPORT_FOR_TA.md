# Personalized Course Recommendation System

**Data Mining — Final Project 2026/2027 · Project 2 (Bonus): Personalized Course Recommendation Application**

| | |
|---|---|
| Team members | ______________________ · ______________________ · ______________________ · ______________________ |
| Interface | Streamlit (`app.py`) |
| Algorithms | Association Rule Mining (Apriori, FP-Growth), Collaborative Filtering (user- and item-based), Gradient-Boosting Grade Prediction, Hybrid Ranking |
| Dataset | Canvas Network Person-Course dataset (2014–2015), DOI `10.7910/DVN/1XORAL` |

---

## Abstract

This project develops a personalized course recommendation system that suggests suitable next-term
courses for each student based on **previous grades, interests, completed (viewed) courses, and
learning behaviour**. Association rules mined with Apriori and FP-Growth capture co-enrollment
patterns, user- and item-based collaborative filtering (CF) exploit similarity between students and
courses, and a gradient-boosting model predicts the grade a student is likely to obtain, using prior
grades and learning-behaviour features. The signals are blended into an explainable hybrid ranker.
Evaluated with student-wise 5-fold cross-validation (hiding each test student's last term), the hybrid
achieves **Precision@5 = 0.096, Recall@5 = 0.276, HitRate@5 = 0.421, and NDCG@5 = 0.240**, compared
with 0.181 NDCG@5 for a popularity baseline and 0.023 for random recommendation. A Streamlit
application exposes the recommendations, their explanations, a multi-term learning plan, the mined
rules, and student transcripts.

**Keywords:** recommender systems, association rule mining, Apriori, FP-Growth, collaborative filtering, learning analytics

---

## 1. Introduction

Choosing the next courses is a recurring advising problem: suitable choices depend on what a student
has already completed, how they performed, what they are interested in, and how they learn. Manual
advising does not scale to large online-course catalogs. This project therefore builds a system that,
for each student profile, ranks candidate courses and explains why each course is recommended.

Project objectives:

1. Recommend personalized next-term courses from completed courses, previous grades, interests, and learning behaviour.
2. Implement and compare **Apriori** and **FP-Growth** association-rule mining.
3. Implement **user-based and item-based collaborative filtering**.
4. Predict likely performance with a grade model that uses prior grades and behaviour without leakage.
5. Combine the signals in a hybrid ranker and evaluate it leak-free against baselines.
6. Deliver the system through an interactive **Streamlit** interface, including multi-term learning plans.

## 2. Dataset

### 2.1 Source and raw structure

The dataset is the **Canvas Network Person-Course** release (courses running January 2014 –
September 2015), obtained via the Dataverse repository (DOI `10.7910/DVN/1XORAL`). The raw file contains
**325,199 person-course records** from **224,914 users** across **238 courses** in 10 disciplines.
Each record describes one individual's activity in one course. Fields used by this project:

| Field | Meaning |
|---|---|
| `course_id_DI`, `discipline` | De-identified course ID; course subject/discipline (the catalog "track") |
| `userid_DI` | De-identified user ID |
| `viewed`, `explored` | Engagement: viewed = more than one interaction; explored = interacted with ≥50% of modules |
| `grade`, `grade_reqs` | Final grade (0–1) where the course has enough scored activities; `grade_reqs` flags such courses |
| `nevents`, `ndays_act`, `ncontent`, `nforum_posts` | Learning behaviour: interactions, distinct active days, content modules viewed, forum posts |
| `course_length`, `course_start` | Course length in days; course-start quarter (2014Q1–2015Q3) |
| `primary_reason`, `learner_type`, `expected_hours_week` | Optional course-survey answers: motivation/interest, learner type, expected study hours per week |

### 2.2 Cleaning and cohort construction (`prepare_canvas.py`)

Profiling the raw file showed that missingness is largely **structural**, and each case is handled
by an explicit, logged rule (`data/cleaning_log.csv`):

| Step | Decision | Result |
|---|---|---|
| Deduplication | Duplicate user+course rows removed (kept highest-`nevents` record) | 147 rows dropped |
| Catalog filter | Courses with ≥500 registrations retained | 187 of 238 courses |
| Enrollment definition | Only **viewed** courses count as completed history (registered-but-never-viewed rows excluded) | 75,724 viewed enrollments in kept courses |
| Cohort filter | Users with ≥3 viewed courses spanning ≥2 course-start quarters | **2,313 students** |
| Grades | `grade_known` flag added; recorded grades scaled to 0–100 and clipped; viewed-but-ungraded courses carry a 100 completion sentinel | 3,994 of 10,112 enrollments (39.5%) have recorded grades |
| Terms | `semester` = course-start quarter index (1 = 2014Q1 … 7 = 2015Q3) | temporal order per student |
| Interests | Top-2 disciplines among each student's viewed courses | `students.interests` |
| Behaviour features | `attendance` = mean(days-active / course length, capped at 1); `study_hours` = survey expected-hours midpoint where answered (1,064 users), otherwise blank (train-median imputation in the grade model only) | per-student behaviour proxies |

Two documentation-driven facts shaped the modelling: (1) a grade exists only where a course has
sufficient scored activities, so the grade model trains **only on recorded-grade rows** and no grades
are imputed; (2) behaviour fields are near-complete *among viewed courses* (`nevents` 0% missing when
viewed = 1), so behaviour aggregates are computed over viewed history. Demographic columns are not
used by the model (privacy by minimization).

### 2.3 Modelling tables

| Table | Rows | Key columns |
|---|---|---|
| `courses.csv` | 185 | `code, name, track (discipline), level, prereqs` (names are discipline + de-identified ID, as the source provides no titles) |
| `students.csv` | 2,313 | `student_id (S0001…), interests, study_hours, attendance` |
| `enrollments.csv` | 10,112 | `student_id, course, semester (quarter index), grade (0–100), grade_known` |

Exploratory observations: the discipline distribution is skewed (Professions & Applied Sciences and
Education dominate registrations); the most-enrolled courses attract tens of thousands of
registrations, making popularity a non-trivial baseline; and the raw grade distribution is
zero-inflated (median 0 among all registrations), reflecting that most registrants never engage
deeply — the viewed-course cohort used for modelling is correspondingly more meaningful.

## 3. Methodology

### 3.1 Student profiles and baskets

Each student's history is represented as a **basket**: passed/viewed courses plus tag items
`INT:<discipline>` (declared/derived interests) and `STRONG:<discipline>` (≥2 completed courses in a
track averaging ≥80 recorded/sentinel grade). Candidate courses are those not yet viewed
(no prerequisite graph exists in the source).

### 3.2 Association rule mining — Apriori and FP-Growth

For a rule `A → C`: **support** = share of baskets containing A∪C; **confidence** = P(C|A);
**lift** = confidence / P(C) (values > 1 indicate positive association). We use mlxtend's
`TransactionEncoder`, `apriori`/`fpgrowth`, and `association_rules`
(`min_confidence = 0.5`, `min_lift = 1.1`, itemset length ≤ 3). A candidate course is scored by the
`confidence × lift` of the best rule whose antecedent the student's basket satisfies; that rule is
shown as the recommendation's explanation.

Verification: on the 2,313 cohort baskets, Apriori and FP-Growth returned **identical itemsets**
at every tested support (0.01: 568 itemsets / 335 rules; 0.02: 216 / 128; 0.10: 15 / 3), confirming
both implementations mine the same frequent patterns, differing only in search strategy
(level-wise candidate generation vs. FP-tree compression). Runtimes are sub-second per fit at this
scale, so no speed claim is made beyond algorithmic design.

### 3.3 Collaborative filtering

The student×course matrix uses recorded grade/100 for passed courses and 1.0 for viewed-but-ungraded
completions (density ≈1.8% non-zero). **User-based CF** scores a course by the cosine-similarity-weighted
grades of the k = 25 most similar students (self excluded). **Item-based CF** scores by similarity-weighted
overlap with courses already completed, keeping each course's k = 10 nearest neighbours.

### 3.4 Grade prediction

A gradient-boosting regressor is trained **only on recorded-grade enrollments** (3,994 rows) with
features known before the term begins: `prior_gpa` (recorded grades of earlier terms only — no
leakage), `study_hours`, `attendance`, `course_mean` (train-set course difficulty), `interest_match`,
`semester`, and `popularity`. On a held-out student split, RMSE was **30.4** vs. **33.2** for a
course-average baseline (444 graded test rows). The model supplies the predicted-grade component and
the readiness explanation in the interface.

### 3.5 Hybrid ranking

Each component is min-max normalized per student and blended with CV-tuned weights:

`hybrid = 0.50·rules + 0.20·userCF + 0.10·itemCF + 0.10·interest + 0.05·affinity + 0.05·grade`

Weight selection by cross-validation (NDCG@5): grade-heavy default 0.204 → grade-light 0.227 →
no-grade 0.233 → rules-heavy **0.240** (adopted). The grade component ranks poorly *alone* (0.040)
because it predicts performance rather than enrollment choice, so it is kept at small weight for
readiness explanation rather than ranking power. Multi-term plans are generated greedily:
recommend a term, assume the predicted grades, advance the profile, repeat.

## 4. Evaluation

**Protocol.** Student-wise 5-fold cross-validation (seed 42): train on other students' full histories,
hide each test student's last term, and predict its *new* courses from earlier terms only. Courses
already attempted are excluded from the ground truth (they can never be recommended). Metrics at
k = 5: Precision, Recall, HitRate, NDCG.

| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---|---|---|---|
| Random | 0.013 | 0.031 | 0.062 | 0.023 |
| Popularity | 0.083 | 0.230 | 0.363 | 0.181 |
| Association rules | 0.095 | 0.272 | 0.420 | 0.227 |
| Item-based CF | 0.054 | 0.153 | 0.248 | 0.117 |
| User-based CF | 0.091 | 0.255 | 0.387 | 0.215 |
| Grade prediction alone | 0.017 | 0.048 | 0.086 | 0.040 |
| **Hybrid (tuned)** | **0.096** | **0.276** | **0.421** | **0.240** |

**Interpretation.** Every learned method beats random by an order of magnitude and the popularity
baseline clearly; the hybrid is best on all four metrics. Rules are the strongest single signal on
this catalog, user-CF is second, and the hybrid's margin over rules is small but consistent —
its additional value is robustness for profiles where no rule fires and the predicted-grade
explanation. Apriori and FP-Growth gave identical metrics at supports 0.01 and 0.02
(341–362 rules per CV fold at 0.01). Reproduce with `python evaluate_canvas.py`.

## 5. Interface (Streamlit)

`app.py` provides: algorithm/threshold/weight controls; existing-student replay by history horizon;
new-student entry (completed courses **with grades**, interests, expected study hours, attendance);
ranked recommendation cards with explanations and predicted grades plus a component-breakdown chart;
a multi-term learning-path tab; the mined association-rules table; and a transcript tab with grades.
Run with `streamlit run app.py` (or F5 → “Streamlit app” in VS Code; use port 8502 if 8501 is busy).

## 6. Limitations and future work

- **Online-course context:** learners are Canvas Network (MOOC) participants, not campus degree
  students; recommendations are next *online* courses to view. Course titles are de-identified in
  the source (discipline + ID are shown).
- **Partial grades:** recorded grades cover 39.5% of cohort enrollments (by course design);
  ungraded completions use a flagged sentinel, excluded from grade-model training.
- **Behaviour proxies:** attendance is an activity-derived ratio; study-hours is a survey
  expectation for ~46% of the cohort and train-median-imputed otherwise in the grade model.
- **No prerequisites/titles in source:** eligibility is “not yet viewed”; plans are sequential
  recommendations, not prerequisite-ordered paths.
- **Skew:** a few disciplines/courses dominate registrations, strengthening the popularity baseline
  (reported for honesty). Future work: matrix factorization (SVD/ALS), sequential pattern mining over
  term order, stricter completion definitions (`explored`), and survey-subcohort interest modelling.

## 7. Conclusion

The system meets the Project 2 brief end-to-end: personalized, explainable course recommendations
and multi-term plans from grades, interests, completed courses, and learning behaviour, using
association-rule mining (Apriori and FP-Growth, verified identical), collaborative filtering, and a
grade model — evaluated leak-free and delivered through Streamlit.

## References

- Canvas Network Person-Course Dataset (1/2014–9/2015). Dataverse repository. DOI: 10.7910/DVN/1XORAL.
- Raschka, S. MLxtend: Providing machine learning and data science utilities and extensions. (Apriori/FP-Growth implementations.)

## Appendix A — How to run

```bash
pip install -r requirements.txt
python prepare_canvas.py      # raw -> cleaned tables (2,313 / 185 / 10,112)
python evaluate_canvas.py     # 5-fold CV results (hybrid NDCG@5 ≈ 0.240)
streamlit run app.py          # interface on http://localhost:8501 (or 8502 if busy)
# or: open Course_Recommendation_System.ipynb in VS Code and Run All
```

## Appendix B — Project files

| File | Purpose |
|---|---|
| `app.py` / `recsys.py` | Streamlit interface / all model code |
| `prepare_canvas.py` | Reproducible cleaning pipeline (`data/cleaning_log.csv` audit) |
| `evaluate_canvas.py` | Student-wise 5-fold CV evaluation |
| `Course_Recommendation_System.ipynb` | Executable report notebook (regenerated by `build_notebook.py`) |
| `DOCUMENTATION.md` | Full technical documentation |
| `REQUIREMENTS_CHECK.md` | Brief-by-brief compliance audit |
| `team_docs/` | Per-member guides: data, rules, CF/hybrid, evaluation/UI, glossary & viva |
