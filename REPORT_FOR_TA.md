# Course Recommendation & Learning Path System — Project Report for TA

## 1. Project Overview
This project implements a personalized **Course Recommendation & Learning Path System** for university/MOOC students based on completed courses, recorded grades, academic interests, and learning behaviour.

- **Core Engine:** `recsys.py`
- **Data Preparation:** `prepare_canvas.py`
- **Offline Evaluation:** `evaluate_canvas.py`
- **Interactive Interface:** `app.py` (Streamlit)
- **Notebook:** `Course_Recommendation_System.ipynb` (generated from `recsys.py` and `app.py` via `build_notebook.py`)
- **Automated Tests:** `tests/test_recsys.py`

---

## 2. Dataset & Preprocessing (`prepare_canvas.py`)
We use the **Canvas Network Person-Course Dataset (2014–2015, DOI `10.7910/DVN/1XORAL`)**, originally containing **325,199** person-course rows across **238** courses.

`prepare_canvas.py` cleans and transforms the raw data into a 3-table schema (`data/courses.csv`, `data/students.csv`, `data/enrollments.csv`) and logs every step in `data/cleaning_log.csv`:

1. **Deduplication:** Duplicate `(userid_DI, course_id_DI)` rows are deduplicated by keeping the record with the highest `nevents`.
2. **Catalog Filter:** Courses with `< 500` registrations are dropped, keeping **185** active catalog courses in the final cohort.
3. **Viewed History Filter:** Only courses with `viewed == 1` (`> 1` interaction) are kept as enrollment history.
4. **Modelling Cohort:** Users with `>= 3` viewed courses across `>= 2` distinct calendar quarters (`semester` 1–7, corresponding to 2014 Q1 – 2015 Q3) are retained, yielding **2,313 students** and **10,112 viewed enrollments**.
5. **Grades & Sentinels:** **3,994** enrollments have a recorded grade (`grade_known = 1`, scaled `0–100`); viewed-but-ungraded courses carry a `100` completion sentinel with `grade_known = 0`.
6. **Learning Behaviour Proxies:** `study_hours` (from survey `expected_hours_week` midpoints) and `attendance` (`ndays_act / course_length`, capped at `1.0`) are stored in `data/students.csv`.

---

## 3. Methodology & Algorithms (`recsys.py`)

### 3.1 Student Representation & Zero-Leakage Profiles
- `Profile` tracks `grades`, `interests`, `study_hours`, `attendance`, `prior_gpa`, `semester`, `student_id`, and `ungraded` (`grade_known == 0`).
- `Dataset.profile(sid, upto=...)` computes `interests` (top-2 tracks) strictly from enrollments with `semester <= upto` so future-term disciplines never leak into offline cross-validation.
- `build_matrix(ds, student_ids, ungraded_weight=0.5)` builds the student × course matrix using `grade / 100.0` for recorded grades (`grade_known == 1`) and `0.5` for ungraded completions (`grade_known == 0`), avoiding conflating ungraded views with 100% exam scores.

### 3.2 Recommendation Models
1. **Association Rule Mining (`RuleRecommender`)**
   - Supports both **FP-Growth** (`fpgrowth`) and **Apriori** (`apriori`) via `mlxtend`.
   - `profile_items()` encodes each student's passed courses, `INT:<track>` interest tags, and `STRONG:<track>` tags (mean grade `>= 80` across `>= 2` courses).
   - Scores eligible candidate courses by `confidence * lift` of the strongest firing rule.
2. **User-Based Collaborative Filtering (`UserCF`)**
   - Cosine similarity over `_profile_vector()` with significance weighting (`beta = 5.0` on co-taken courses) across the top `k = 25` neighbours.
3. **Item-Based Collaborative Filtering (`ItemCF`)**
   - Blends raw cosine similarity (`0.7`) and user-mean-centered adjusted cosine (`0.3`) with significance weighting (`beta = 5.0`) and active-neighbour normalization across `k = 15` nearest courses.
4. **Latent Factor Model (`SVDRecommender`)**
   - `TruncatedSVD(n_components=32)` trained on the weighted student × course matrix to capture latent course relationships in sparse (~1.8% density) data.
5. **Sequential Pattern Mining (`SequenceMiner`)**
   - Mines directed cross-term transitions $A \text{ (term } s_1\text{)} \to B \text{ (term } s_2 > s_1\text{)}$ from training histories.
   - Provides both next-term ranking scores (`seq`) and data-driven prerequisite-like learning paths (`SequenceMiner.path_to()`) when explicit `prereqs` are empty.
6. **Grade & Behaviour Prediction (`GradeModel`)**
   - `GradientBoostingRegressor` trained on `grade_known == 1` rows using `prior_gpa`, `study_hours`, `attendance`, `course_mean`, `interest_match`, `semester`, and `popularity`.
7. **Hybrid Recommender & Multi-Term Planner (`HybridRecommender`, `plan_semesters`)**
   - Min-max normalizes and combines all signals using `DEFAULT_WEIGHTS`:
     `seq=0.45, rules=0.20, user=0.15, item=0.05, svd=0.05, interest=0.05, affinity=0.025, grade=0.025`.
   - Generates human-readable explanations (`why`) per recommendation.
   - `plan_semesters()` plans multiple future terms while respecting prerequisite eligibility and `max_per_track` track balance.

---

## 4. Offline Evaluation Results (`evaluate_canvas.py`)
**Protocol:** Student-wise **5-fold cross-validation** (`KFold(5, shuffle=True, random_state=42)`). For each test student, their final quarter is hidden and predicted strictly from earlier quarters (`upto = last - 1`).

**5-Fold CV Results (`fpgrowth`, `min_support=0.01`, `k=5`):**

| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---:|---:|---:|---:|
| `random` | 0.013 | 0.031 | 0.062 | 0.023 |
| `popularity` | 0.083 | 0.230 | 0.363 | 0.181 |
| `grade` | 0.017 | 0.047 | 0.082 | 0.038 |
| `svd` | 0.061 | 0.172 | 0.278 | 0.147 |
| `item_cf` | 0.077 | 0.215 | 0.336 | 0.176 |
| `rules` | 0.089 | 0.251 | 0.390 | 0.203 |
| `user_cf` | 0.092 | 0.263 | 0.399 | 0.221 |
| `hybrid` | **0.120** | **0.339** | **0.480** | **0.287** |
| `seq` | **0.130** | **0.367** | **0.521** | **0.309** |

---

## 5. Interactive Streamlit Application (`app.py`)
`app.py` provides 6 tabs and supports both **Existing student** (with term-history slider) and **New student** (with track filter, course search, profile save/load to `data/saved_profiles.json`, and recommendation bookmark feedback to `data/feedback.csv`):

1. **Recommendations:** Ranked course cards with predicted grades, explanations, bookmark buttons, and a normalized score breakdown bar chart.
2. **Learning path:** Multi-term planner with `max_per_track` balance + **Path to a goal course** powered by `SequenceMiner.path_to()`.
3. **Association rules:** Filterable table of mined itemsets and rules (`fpgrowth` or `apriori`).
4. **Model evaluation:** Live **Apriori vs FP-Growth** runtime & rule-count comparison plus sampled last-term holdout evaluation.
5. **Project visuals:** 7 explanatory visualizations of the project and data:
   - **Pie Chart:** Enrollment share by discipline.
   - **Bar Chart:** Top 10 most enrolled courses.
   - **Line Chart:** Enrollment & mean recorded grade trend across quarters.
   - **Histogram:** Recorded grade distribution (`grade_known = 1`) with `PASS_GRADE` & `STRONG_GRADE` thresholds.
   - **Box Plot:** Grade spread across top 6 disciplines.
   - **Scatter Plot:** Student `attendance` vs mean recorded grade colored by `study_hours`.
   - **Heatmap:** Cross-term sequential track-to-track transition probability matrix.
6. **Transcript:** Complete course history and pass/attempt status for the active profile.

---

## 6. Verification & How to Run
- **Unit & Integration Tests:** `python -m unittest discover -s tests -v` (**7 tests passing** covering `split_list`, `Profile`, `Catalog`, zero-leakage `upto` profiles, `build_matrix`, `UserCF`/`ItemCF`/`SVDRecommender`/`SequenceMiner`, `FutureWarning`-free `HybridRecommender`, `plan_semesters`, and `evaluate`).
- **UI Smoke Test:** `streamlit.testing.v1.AppTest` verified all 6 tabs and 7 charts execute with **0 exceptions**.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python evaluate_canvas.py
streamlit run app.py
```
