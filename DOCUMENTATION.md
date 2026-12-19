# Course Recommendation System — Documentation

**Project 2 (Bonus): Personalized Course Recommendation Application** — Data Mining, 2026/2027.

The system recommends suitable next-term courses, and a multi-term plan, to each student, based on
**previous grades, interests, completed courses, and learning behaviour**. It combines
**association rule mining (Apriori / FP-Growth)**, **collaborative filtering (user- and item-based)**,
and a **grade-prediction model**, blended into a hybrid recommender with human-readable reasons.
Interface: **Streamlit** (`app.py`). Notebook: `Course_Recommendation_System.ipynb`.
Compliance mapping against the brief: see `REQUIREMENTS_CHECK.md`.

---

## 1. Dataset — real Canvas Network data, cleaned

| Item | Detail |
|---|---|
| Source | Canvas Network Person-Course dataset (Jan 2014–Sep 2015), Harvard Dataverse DOI `10.7910/DVN/1XORAL`; raw files in `data/raw/canvas/` (incl. the dataset documentation PDFs) |
| Raw shape | 325,199 person-course records, 224,914 users, 238 courses, 10 disciplines; one row per person per course |
| Cleaned shape | **2,313 students × 185 courses, 10,112 viewed enrollments** in `data/courses.csv`, `data/students.csv`, `data/enrollments.csv` (the latter has an extra `grade_known` column) |
| Cleaning code | `prepare_canvas.py` → also writes `data/cleaning_log.csv` |
| Privacy | Source IDs are already de-identified (`userid_DI`, `course_id_DI`); we additionally map users to `S0001…` and never store a mapping |

### Why Canvas (and why the earlier datasets were removed)

We profiled three real candidates. **Georgia Tech** (54 students, 43 courses) has clean semester
transcripts but *no grades and no behaviour data*. **HarvardX 2013** has grades/behaviour but only
**5 courses** (301,609 users, most taking a single course — a Top-5 recommender over 5 items is trivial).
**Canvas** is the only candidate with all four brief signals *and* a rich catalog (238 courses),
so the project switched to it; the Georgia, HarvardX, and earlier synthetic files were then removed
from the project (the synthetic prototype and Georgia tables survive only in the git-less history of
the docs that describe them — see §6 limitations for what changed).

### Nulls and data-quality audit (from profiling the raw file)

| # | Issue | Count (raw → cohort) | Action |
|---|---|---|---|
| 1 | Duplicate user+course rows | 147 | dropped (kept highest-`nevents` record) |
| 2 | `grade` missing | 74.8% of raw rows; **55% of viewed rows** | structural: grade exists only for courses with sufficient scored activities. Viewed-but-ungraded courses keep the 100 completion sentinel with `grade_known=0`; the grade model trains only on `grade_known=1` rows (3,994 of 10,112) |
| 3 | Behaviour missingness | `nevents` 73.5% missing overall but **0% among viewed=1**; `ndays_act` 7.3% missing among viewed; `ncontent` 56.6% among viewed | behaviour aggregates computed over viewed courses; `completed_%` (91.8% missing, computed only when a course has enough required modules) not used as a feature |
| 4 | Survey fields (`primary_reason`, `learner_type`, `expected_hours_week`) | ~88% missing (optional course survey; 32,719 raw users answered) | used where present (expected-hours → `study_hours` midpoint for 1,064 cohort users); otherwise blank + train-median imputation in the grade model, with the surveyed subset documented |
| 5 | Demographics (`LoE_DI` 13.0%, `YoB` 11.4%, `gender` 9.7% missing; withheld tokens `"{}"`, `"*"`) | — | not used by the model (privacy/minimization); excluded from modelling tables |
| 6 | Long-tail courses | 51 of 238 courses have <500 registrations | dropped from the recommendable catalog (187 kept; 185 appear in the cohort) |
| 7 | Single-course users | most of 224,914 raw users took 1 course | cohort = users with ≥3 viewed courses spanning ≥2 quarters → **2,313 users** (next-course prediction needs history + future) |
| 8 | Grade anomalies | max grade in cohort source ≤1.0 after scaling checks; certified/pass thresholds vary by course (documentation) | grades scaled ×100 and clipped to [0,100]; pass = grade ≥50 for recorded grades, viewed-sentinel 100 otherwise |

The student×course matrix sparsity (2,313 × 185 cells, 10,112 viewed) is *structural* implicit
feedback (not taken ≠ disliked), handled as 1/0 + grade weighting — never imputed.

### Schema mapping (raw → modelling tables)

| Modelling table | From | Mapping |
|---|---|---|
| `courses.code` | `course_id_DI` | de-identified numeric ID as string |
| `courses.name` | — (source provides no titles) | `"{discipline} course {code}"` — honest labelling of de-identified IDs |
| `courses.track` | `discipline` | 10 disciplines (Professions & Applied Sciences, Education, Humanities, Business, Interdisciplinary, Computer Science, Social Sciences, Medical, Mathematics & Statistics, Physical Sciences) |
| `courses.level` | — | 1 for all (source has no level); not used as a model feature |
| `courses.prereqs` | — | blank (none in source; eligibility = not yet viewed) |
| `students.student_id` | `userid_DI` | anonymized `S0001…` in sorted order (mapping never stored) |
| `students.interests` | derived | top-2 disciplines among the student's viewed courses |
| `students.study_hours` | survey `expected_hours_week` | band midpoint for the 1,064 cohort users who answered; else blank |
| `students.attendance` | behaviour proxy | mean over viewed courses of `ndays_act / course_length` capped at 1 (2,238 users have ≥1 usable value) |
| `enrollments.student_id/course` | `userid_DI` / `course_id_DI` | viewed courses only |
| `enrollments.semester` | `course_start` quarter | term index 1 = 2014Q1 … 7 = 2015Q3 |
| `enrollments.grade` | `grade` ×100 | recorded grade where present (`grade_known=1`); 100 completion sentinel where viewed-but-ungraded (`grade_known=0`) |

## 2. Files in this project

| File | What it is |
|---|---|
| `Course_Recommendation_System.ipynb` | Report notebook: data audit → rules → CF → grade model → hybrid → CV evaluation → paths → Streamlit (regenerate with `python build_notebook.py`) |
| `prepare_canvas.py` | Cleaning pipeline: raw Canvas CSV → cleaned tables + `data/cleaning_log.csv` |
| `recsys.py` | All reusable model code (written by a notebook cell; imported by notebook + app) |
| `app.py` | Streamlit interface (written by a notebook cell) |
| `evaluate_canvas.py` | Standalone student-wise 5-fold CV evaluation |
| `build_notebook.py` | Regenerates the notebook embedding current `recsys.py`/`app.py` |
| `data/courses.csv`, `students.csv`, `enrollments.csv`, `cleaning_log.csv` | Cleaned modelling tables (185 / 2,313 / 10,112 rows) |
| `data/raw/canvas/` | Raw Canvas files + documentation PDFs, untouched |
| `team_docs/` | Per-teammate guides (4 owners + common glossary/viva) |
| `REQUIREMENTS_CHECK.md` | Brief-by-brief compliance audit |

### How to run

```bash
pip install -r requirements.txt
python prepare_canvas.py        # rebuild cleaned tables from raw (optional; files already present)
python evaluate_canvas.py       # 5-fold student-CV results table
jupyter notebook Course_Recommendation_System.ipynb   # Run All
streamlit run app.py            # web UI (or F5 → "Streamlit app" in VS Code)
```

## 3. How the recommender works (`recsys.py`)

```
courses.csv  students.csv  enrollments.csv (grade, grade_known)
        \         |                    /
             Dataset / Catalog / Profile (grades, prior_gpa of recorded grades,
                                          interests, study_hours, attendance)
   +-------------------+--------------------+-------------------+--------------------+
   | baskets           | grade/completion   | recorded-grade    | behaviour proxies  |
   v                   v matrix             v rows              v                    |
RuleRecommender    UserCF, ItemCF      GradeModel          (survey + activity)     |
(Apriori/FP-Growth)                                                          |
   \______________________________|______________________________________________/
                                  v
                         HybridRecommender ---> Top-k courses + reasons (+ predicted grade)
                                  |
                         plan_semesters -----> multi-term plan
                                  |
                               app.py (Streamlit)
```

* **`Profile`** — completed/viewed courses with grades (100 sentinel where ungraded), recorded-grade
  `prior_gpa`, interest disciplines, behaviour (`study_hours`, `attendance`), next term index.
* **`Catalog.eligible()`** — courses not yet viewed (no prerequisites in source).
* **`profile_items()`** — basket: passed courses + `INT:<discipline>` + `STRONG:<discipline>` tags.
* **Association rules** — Apriori/FP-Growth (mlxtend); candidates scored by best firing rule's
  `confidence × lift`; only course consequents are recommendable.
* **CF** — cosine similarity on the student×course matrix (recorded grade/100, sentinel 100→1.0):
  UserCF (k=25 neighbours) and ItemCF (k=10 similar courses).
* **GradeModel** — gradient boosting trained **only on recorded-grade rows** (3,994), features known
  before the term: `prior_gpa` (earlier terms only — no leakage), `study_hours`, `attendance`,
  `course_mean`, `interest_match`, `semester`, `popularity`. In a smoke split it beat the
  course-average baseline (RMSE ≈31.8 vs 34.5); the notebook prints its own held-out numbers.
* **Hybrid** — min-max-normalized weighted sum. **CV-tuned defaults:**
  `rules 0.50, user 0.20, item 0.10, interest 0.10, affinity 0.05, grade 0.05`
  (the grade component predicts *performance*, not enrollment, so CV favours a small weight —
  it remains in the hybrid for readiness explanation and the predicted-grade display).
* **`plan_semesters()`** — recommend → assume predicted grades → repeat (sequential plan; no prereq graph).

## 4. Evaluation protocol and results

**Student-wise 5-fold CV** (`recsys.evaluate()` + `evaluate_canvas.py`): train on other students'
full histories (past cohorts); predict each test student's **last-term new courses** from earlier
terms only; repeats already attempted are excluded from truth. Metrics @5 vs random/popularity.

### Results (5-fold CV, FP-Growth ≡ Apriori, min_support 0.01, CV-tuned hybrid weights)

| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---|---|---|---|
| random | 0.013 | 0.031 | 0.062 | 0.023 |
| popularity | 0.083 | 0.230 | 0.363 | 0.181 |
| rules (association) | 0.095 | 0.272 | 0.420 | 0.227 |
| item-based CF | 0.054 | 0.153 | 0.248 | 0.117 |
| user-based CF | 0.091 | 0.255 | 0.387 | 0.215 |
| grade prediction alone | 0.017 | 0.048 | 0.086 | 0.040 |
| **hybrid (tuned)** | **0.096** | **0.276** | **0.421** | **0.240** |

Reading: every behavioural method beats random/popularity; the hybrid is best overall.
Two honest caveats: (1) rules alone (0.227) are close — the hybrid's margin is robustness +
explanations, not a huge ranking gap; (2) the grade component alone ranks poorly (0.040) because
students enroll regardless of predicted performance — hence its small tuned weight (0.05) while
still providing the predicted-grade readiness signal. Weight variants tested by CV:
default(grade .20) NDCG 0.204 · grade-light 0.227 · no-grade 0.233 · rules-heavy **0.240** (adopted).
Apriori and FP-Growth produced identical rules/metrics at both supports tested (0.01/0.02).

## 5. Streamlit app (`app.py`)

Sidebar: algorithm, rule thresholds, hybrid weights, Top-k, student mode.
*Existing student*: pick an ID + history horizon (terms). *New student*: completed courses
**with grades**, interests, expected study hours/week, attendance/activity ratio.
Tabs: **Recommendations** (ranked cards with reasons + predicted grade + component breakdown),
**Learning path** (multi-term plan + goal view), **Association rules**, **Transcript** (with grades).

## 6. Limitations and honest caveats

* **MOOC context:** Canvas Network open-course learners, not campus degree students; course titles are
  de-identified (discipline + ID in UI). Recommendations are *next online courses to view*.
* **Grades are partial:** only 39.5% of cohort enrollments have recorded grades (structural — courses
  without enough scored activities). The grade model trains on that subset; matrix weighting mixes
  recorded grades with the 100 completion sentinel for ungraded viewed courses.
* **Behaviour proxies:** `attendance` is days-active/course-length; `study_hours` is a survey
  expectation for ~46% of the cohort and train-median-imputed otherwise in the grade model.
  Neither is a literal registrar attendance record.
* **No prerequisites/titles in source:** eligibility = not yet viewed; paths are sequential,
  not prerequisite-ordered; catalog names are discipline + de-identified ID.
* **Skew:** a few disciplines/courses dominate enrollments; popularity is a strong baseline (hence reported).
* **No user-level survey for most:** interests are behaviour-derived (top disciplines) except where the
  course survey was answered.
* Previous datasets (Georgia Tech transcripts; synthetic prototype) were profiled and removed after
  the Canvas switch; their documented trade-offs live in `REQUIREMENTS_CHECK.md` history and team docs
  should be read with §1 above as the current truth.

## 7. Complexity rating

**8.5 / 10** (Bonus-project tier). Data cleaning & cohort construction 5/5 (325k rows, structural
missingness by design, grade/behaviour derivation, leakage-free sequencing); algorithms 3/5
(library implementations, tuning on real skew); domain logic 3/5 (no prereqs, but grade/behaviour
component design); evaluation 4/5 (student-wise CV + ablation + cold-start reasoning); UI 2/5.
For comparison: P1 ≈ 9, P4 ≈ 8.5, P8/P9 ≈ 8, P3/P10 ≈ 7, P5 ≈ 6, P6 ≈ 6, P7 ≈ 5.

## 8. Extension ideas

* Matrix factorisation (SVD/ALS); sequential pattern mining over term order; using `completed_%`/
  `course_reqs` subsets for stricter completion definitions; survey-answer sub-cohort analysis
  (`primary_reason`/`learner_type` as interest features).
* A registrar export in the same 3-table schema (real titles + prerequisites) drops in with only the
  `prepare_canvas.py` adapter changed — the model code already handles real grades end-to-end.
