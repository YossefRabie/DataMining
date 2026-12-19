# Person 1 — Data & Cleaning Owner (Canvas)

**Your mission:** Turn 325,199 raw person-course rows into the clean modelling cohort
(**2,313 students · 185 courses · 10,112 viewed enrollments**, 3,994 with recorded grades)
that everyone else builds on — with a logged, defensible decision for every row you drop or transform.

**You own:** `prepare_canvas.py` · `data/raw/canvas/` (read-only) · `data/cleaning_log.csv` ·
Notebook §1 · Report chapter: *Dataset & Data Cleaning* · EDA graphs (enrollments per term, top courses, grade distribution).

---

## 1. Theory you must understand

### Why Canvas (memorize — examiners ask "why this dataset?")
We profiled three real candidates. **Georgia Tech**: clean transcripts, 43 courses — but *no grades,
no behaviour*. **HarvardX 2013**: grades + behaviour, DOI-citable — but only **5 courses** and just
489 users explored ≥2 courses (a Top-5 recommender over 5 items is trivial). **Canvas Network**:
238 courses, recorded grades, LMS behaviour (`nevents`, days-active), explicit `discipline` tracks,
and survey fields (`primary_reason`, `expected_hours_week`) — the only dataset with **all four**
brief signals (grades, interests, completed courses, behaviour) *and* a rich catalog.

### Missing-data vocabulary (use these exact distinctions)
- **Structural missingness**: grade exists only for courses with enough scored activities
  (`grade_reqs`) — 74.8% missing raw, 55% among viewed. Not a data error; never blind-impute.
- **Not-applicable blanks**: `completed_%` is blank unless a course has enough required modules (91.8% blank).
- **Optional-survey missingness**: `primary_reason`/`expected_hours_week` answered by ~12% of raw rows
  (32,719 users) — self-selected subset, ~46% of our cohort.
- **Inconsistent-source missingness** (HarvardX lesson; Canvas is cleaner): among *viewed* Canvas rows,
  `nevents` is 0% missing and `ndays_act` only 7.3% — behaviour is trustworthy exactly where history exists.
- **Structural zeros**: the student×course matrix is mostly 0 = "not viewed", implicit feedback — not missing data.

### Definitions that matter (from the dataset documentation PDF in `data/raw/canvas/`)
- `viewed` = more than 1 interaction in the course → **our "completed course" item definition**
- `explored` = interacted with ≥50% of modules (only 3.0% of rows — too strict for baskets)
- `grade` = estimated/actual final grade 0–1, only where sufficient scored activities exist
- `grade_reqs` = course has ≥3 assignments · `course_reqs` = ≥3 required content modules

## 2. Your code, step by step (`prepare_canvas.py`)

| Step | What happens | Count |
|---|---|---|
| 1. Load + profile | 325,199 rows, 238 courses, 224,914 users | raw |
| 2. Dedupe | duplicate user+course rows → keep highest-`nevents` record | 147 dropped |
| 3. Catalog filter | courses with ≥500 registrations kept | 187 of 238 |
| 4. History filter | keep only `viewed=1` enrollments (registered-but-never-viewed excluded) | 75,724 rows in kept courses |
| 5. Cohort filter | users with ≥3 viewed courses spanning ≥2 course-start quarters | **2,313 users** |
| 6. Grades | `grade_known` flag; grade×100 clipped where recorded; 100 sentinel where viewed-but-ungraded | 3,994 / 10,112 recorded (39.5%) |
| 7. Terms | `semester` = `course_start` quarter index (2014Q1=1 … 2015Q3=7) | 7 terms |
| 8. Courses table | code = de-identified ID, name = `"{discipline} course {code}"` (no titles in source), track = discipline | 185 courses |
| 9. Students table | interests = top-2 disciplines; `study_hours` = survey expected-hours midpoint (1,064 users, else blank); `attendance` = mean(`ndays_act`/`course_length` capped at 1) | 2,313 students |
| 10. Outputs | `courses.csv`, `students.csv`, `enrollments.csv` (+`grade_known`), `cleaning_log.csv` | 185 / 2,313 / 10,112 |

**Assumptions to defend:** viewed (not explored/certified) as the completion item — explored≥2 would leave
~500 users; ≥500-registration catalog filter (long tail has no learnable signal); sentinel 100 for ungraded
viewed courses *flagged* by `grade_known=0` so the grade model never trains on fake grades;
attendance proxy formula; survey-midpoint mapping for expected hours.

## 3. Your tasks (checklist)

- [ ] Rerun `python prepare_canvas.py`; confirm `2313 / 185 / 10112`.
- [ ] Walk through `data/cleaning_log.csv` row by row; capture screenshots (raw head, log, grade-missing chart, top-courses chart).
- [ ] Notebook §1 outputs reproduced (shapes, graded rows = 3,994, grade distribution).
- [ ] Write the report Dataset chapter: source/DOI → audit table → cohort filters → schema mapping → assumptions. Use `DOCUMENTATION.md` §1 as backbone, in your own words.
- [ ] Robustness test: delete `data/enrollments.csv`, rerun, confirm identical rebuild.

## 4. Your 3-minute presentation script

> "Our dataset is the real Canvas Network person-course data: 325,199 enrollments across 238 courses.
> We chose it after profiling Georgia Tech — no grades or behaviour — and HarvardX — grades and behaviour
> but only five courses. The raw Canvas file has structural missingness by design: grades exist only for
> courses with enough scored activities, so we flag recorded grades and never impute them; behaviour is
> complete exactly on viewed courses; the optional survey covers a subset. After deduplication, a
> 500-registration catalog filter, and keeping users with at least three viewed courses across two quarters,
> the modelling cohort is 2,313 students, 185 courses and 10,112 viewed enrollments, 39.5% with recorded
> grades — every decision logged with counts in `cleaning_log.csv`."

## 5. Viva Q&A (your part)

1. **Why Canvas over HarvardX/Georgia?** → Only candidate with grades + behaviour + interests + completed courses *and* a 238-course catalog (Harvard: 5 courses; Georgia: no grades/behaviour).
2. **75% of grades are missing — is the dataset broken?** → No: by design (documentation) — grades require sufficient scored activities. We model with `grade_known` and train the grade model only on recorded rows.
3. **Why "viewed" as completed, not explored/certified?** → Explored (≥50% modules) occurs for only 524 users ≥2 courses — too sparse. Viewed (>1 interaction) is the documented engagement threshold and yields 8,792 users with ≥2.
4. **Why drop 51 courses and 220k users?** → Courses below 500 registrations carry no learnable signal; single-course users provide no history→future pair. Both filters are selection decisions, logged — not silent deletions.
5. **Your study-hours are survey answers for only half the cohort?** → Correct and disclosed: midpoint where answered, blank otherwise (train-median imputation inside the grade model), plus the activity-derived attendance proxy available for 2,238 users.
6. **Course names are just IDs — problem?** → Source is de-identified; we label honestly as discipline + ID and use discipline as the track. A registrar export would drop in with real titles (schema already supports it).
