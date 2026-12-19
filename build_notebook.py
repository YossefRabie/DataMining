"""Regenerate Course_Recommendation_System.ipynb for the Canvas Network dataset.
The %%writefile cells embed the current recsys.py / app.py verbatim.
Run:  python build_notebook.py   (then open the notebook top-to-bottom)
"""
import json
from pathlib import Path

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}

recsys_src = Path("recsys.py").read_text(encoding="utf-8")
app_src = Path("app.py").read_text(encoding="utf-8")

cells = [
md(r"""
# Course Recommendation System — Canvas Network data

### Association Rule Mining (Apriori, FP-Growth) + Collaborative Filtering + Grade/Behaviour Model

**Goal.** Recommend suitable next-term courses (and a multi-term plan) to each student.

**Dataset (real).** Canvas Network Person-Course data (2014–2015, DOI `10.7910/DVN/1XORAL`):
325,199 person-course records over **238 courses**, cleaned by `prepare_canvas.py`
into 2,313 students × 185 courses × 10,112 viewed enrollments. Every cleaning decision
with its count is in `data/cleaning_log.csv` (section 1). The earlier Georgia Tech and
synthetic datasets were removed after this switch (see `DOCUMENTATION.md`).

| Student signal | How it is used |
|---|---|
| Previous grades | `grade` (0–100 where recorded) feeds the CF matrix and a gradient-boosting grade predictor (`grade_known` flags recorded grades) |
| Completed courses | viewed courses are the baskets for association rules and rows of the student×course matrix |
| Interests | course `discipline` tracks — derived top-2 per student, `INT:` rule tags, hybrid interest component |
| Learning behaviour | `nevents`/`ndays_act` activity aggregates (attendance proxy) + survey expected-hours → grade-predictor features |

**Pipeline**

1. Clean the raw Canvas files (dedupe, cohort filters, grade/behaviour derivation, anonymization)
2. Mine association rules with **Apriori** and **FP-Growth** and compare them
3. **Collaborative filtering**: user-based and item-based on the grade/completion matrix
4. **Grade prediction** from prior grades + learning behaviour + course history
5. Combine rules + CF + interest + affinity + predicted grade into a **hybrid** with explanations
6. Evaluate with **student-wise 5-fold CV**: hide each test student's last term (Precision/Recall/HitRate/NDCG @ 5)
7. Generate **learning paths**; Streamlit interface (`app.py`)

The reusable model code lives in `recsys.py` (written by a cell below) so notebook and app share one logic.
"""),
code(r"""
# If a package is missing, uncomment:
# !pip install pandas numpy scikit-learn mlxtend matplotlib streamlit

import subprocess, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)
SEED = 42
"""),
md(r"""
## 1. Data — real Canvas Network enrollments, cleaned

Raw-file audit (full detail in `data/cleaning_log.csv`, produced by `prepare_canvas.py`):

| Issue | Count | Cleaning action |
|---|---|---|
| Raw person-course rows (238 courses, 224,914 users) | 325,199 | starting point |
| Duplicate user+course rows | 147 | dropped (kept highest-`nevents` record) |
| Courses with ≥500 registrations | 187 of 238 | catalog kept; long tail dropped (no learnable signal) |
| Viewed enrollments in kept courses | 75,724 | registered-but-never-viewed excluded from history |
| Modelling cohort: ≥3 viewed courses across ≥2 quarters | **2,313 users** | kept (single-course users cannot support next-course prediction) |
| Recorded grades in cohort (`grade_known=1`) | 3,994 of 10,112 | grade exists only where a course has enough scored activities; ungraded viewed courses keep the 100 completion sentinel with `grade_known=0` |
| Survey behaviour (`expected_hours_week`) answered | 1,064 users | study-hours midpoint where answered, else blank (train-median imputation in the grade model) |
| Behaviour aggregates (`nevents`, `ndays_act`) | among viewed rows: ~0–7% missing | attendance proxy = mean(days-active / course length, capped 1) |

Final tables: **2,313 students × 185 courses, 10,112 enrollments** (terms = course-start quarters 2014Q1–2015Q3),
user IDs already de-identified in the source. Why Canvas over the alternatives we profiled:
HarvardX 2013 has grades/behaviour but only **5 courses**; Georgia Tech has 43 courses but **no grades or behaviour**.
Canvas is the only candidate with all four signals *and* a rich catalog.
"""),
code(r"""
# Rebuild the cleaned tables from the raw files (idempotent), then load them.
subprocess.run([sys.executable, "prepare_canvas.py"], check=True)

cleaning_log = pd.read_csv("data/cleaning_log.csv")
courses = pd.read_csv("data/courses.csv", dtype={"code": str})
students = pd.read_csv("data/students.csv", dtype={"student_id": str})
enrollments = pd.read_csv("data/enrollments.csv", dtype={"student_id": str, "course": str})
print(f"courses={courses.shape} students={students.shape} enrollments={enrollments.shape}")
print("graded rows:", int(enrollments.grade_known.sum()), "of", len(enrollments))
display(cleaning_log)
display(courses.head(8))
"""),
code(r"""
# Quick exploration of the cleaned data
print(enrollments.groupby("semester").size())
print("\ncourses per student:\n", enrollments.groupby("student_id").size().describe().round(1).to_string())

top = enrollments.groupby("course").size().sort_values(ascending=False).head(10)
top.rename(courses.set_index("code").track.reindex(top.index)).plot.barh(figsize=(9, 4))
plt.title("Most viewed courses (cohort)")
plt.xlabel("viewed enrollments")
plt.tight_layout()
plt.show()

print("\nrecorded-grade distribution (grade_known=1):")
print(enrollments[enrollments.grade_known == 1].grade.describe().round(1).to_string())
print("\ntracks:\n", courses.track.value_counts().to_string())
"""),
md(r"""
## 2. Core code: `recsys.py`

Profile / Catalog / Dataset, association rules, collaborative filtering, grade prediction
(prior grades + learning behaviour + course history, trained only on recorded grades),
hybrid recommender, multi-term planner, and offline evaluation.
"""),
code("%%writefile recsys.py\n" + recsys_src),
code(r"""
import importlib, os, sys
sys.path.insert(0, os.getcwd())   # find the recsys.py just written by the %%writefile cell above
importlib.invalidate_caches()
from recsys import (Dataset, Profile, RuleRecommender, UserCF, ItemCF, GradeModel, HybridRecommender,
                    fit_recommender, mine_rules, profile_items, build_matrix, evaluate, plan_semesters)

ds = Dataset(courses, students, enrollments)
cat = ds.catalog
ids = list(ds.students.index)
baskets = [profile_items(ds.profile(s), cat) for s in ids]
len(baskets)
"""),
md(r"""
## 3. Association rule mining: Apriori vs FP-Growth

Baskets are each student's profile items: passed/viewed courses + `INT:<discipline>` interest tags +
`STRONG:<discipline>` tags. With 2,313 students, `min_support = 0.01` ≈ 23 students.
"""),
code(r"""
for algo in ["apriori", "fpgrowth"]:
    rows = []
    for sup in [0.01, 0.02, 0.05, 0.10]:
        t0 = time.perf_counter()
        itemsets, rules = mine_rules(baskets, algorithm=algo, min_support=sup,
                                     min_confidence=0.5, min_lift=1.1)
        rows.append((algo, sup, round(time.perf_counter() - t0, 3), len(itemsets), len(rules)))
    print(pd.DataFrame(rows, columns=["algorithm", "min_support", "seconds", "itemsets", "rules"]).to_string(index=False))

itemsets_a, _ = mine_rules(baskets, algorithm="apriori", min_support=0.02, min_confidence=0.5, min_lift=1.1)
itemsets_f, _ = mine_rules(baskets, algorithm="fpgrowth", min_support=0.02, min_confidence=0.5, min_lift=1.1)
same = set(map(lambda s: frozenset(s), itemsets_a.itemsets)) == set(map(lambda s: frozenset(s), itemsets_f.itemsets))
print("Apriori and FP-Growth itemsets identical at min_support=0.02:", same)
"""),
code(r"""
rec_rules = RuleRecommender(algorithm="fpgrowth", min_support=0.01, min_confidence=0.5, min_lift=1.1).fit(baskets)
print(f"{len(rec_rules.itemsets)} frequent itemsets, {len(rec_rules.rules)} rules")
rec_rules.table().head(15)
"""),
md(r"""
## 4. Collaborative filtering (grade/completion matrix)

Matrix cell = recorded grade/100 (or 1.0 completion sentinel for ungraded viewed courses) if passed, else 0.
UserCF scores by the k most similar students; ItemCF by similarity to courses already completed.
"""),
code(r"""
train_matrix = build_matrix(ds, ids)
print("matrix (students x courses), density =", round(float((train_matrix.values > 0).mean()), 4),
      "shape", train_matrix.shape)

plt.figure(figsize=(10, 6))
plt.imshow(train_matrix.values[:400], aspect="auto", cmap="Greys")
plt.xlabel("courses"); plt.ylabel("students (first 400)")
plt.title("Student x course matrix (grade/completion)")
plt.tight_layout(); plt.show()

item_cf = ItemCF(k=10).fit(train_matrix)
pop_course = train_matrix.gt(0).sum().idxmax()
item_cf.sim_full[pop_course].drop(pop_course).sort_values(ascending=False).head(8)
"""),
md(r"""
## 5. Grade prediction (previous grades + learning behaviour)

Gradient boosting on recorded-grade rows only (3,994 in the cohort). Features known *before* the term:
`prior_gpa` (recorded grades of earlier terms only — no leakage), `study_hours`,
`attendance`, `course_mean` (train-set course difficulty), `interest_match`, `semester`, `popularity`.
"""),
code(r"""
gm = GradeModel().fit(ds, ids[:2000])
print("on held-out students:", gm.evaluate(ds, ids[2000:]))
importances = pd.Series(gm.model.feature_importances_, index=["prior_gpa", "study_hours", "attendance",
                                                              "course_mean", "interest_match", "semester", "popularity"])
importances.sort_values().plot.barh(figsize=(8, 4))
plt.title("Grade-model feature importances (fit on first 2,000 students)")
plt.tight_layout(); plt.show()
"""),
md(r"""
## 6. Hybrid recommender

Components per eligible course: firing association rules, UserCF, ItemCF, interest-track match,
track affinity, and **predicted grade** (from prior grades + learning behaviour). Weights are parameters
(the Streamlit sidebar edits them live).
"""),
code(r"""
rec = fit_recommender(ds, ids, algorithm="fpgrowth", min_support=0.01, min_confidence=0.5, min_lift=1.1)

sid = ids[0]
hist = ds.profile(sid, upto=ds.last_semester(sid) - 1)   # hide the last term
print(f"Student {sid}: interests={hist.interests}, prior recorded GPA={hist.prior_gpa:.0f}" if hist.prior_gpa == hist.prior_gpa else sid)
rec.recommend(hist, k=5)
"""),
code(r"""
# Same history, different declared interests -> watch the ranking change.
base = ds.profile(sid, upto=ds.last_semester(sid) - 1)
for interests in [(), ("Computer Science",), ("Education",)]:
    p = Profile(grades=base.grades, interests=interests, study_hours=base.study_hours,
                attendance=base.attendance, prior_gpa=base.prior_gpa,
                semester=base.semester, student_id=sid)
    print(interests, "->", list(rec.recommend(p, k=5).course))
"""),
md(r"""
## 7. Evaluation: student-wise 5-fold CV (hide each test student's last term)

Train on other students' full histories (past cohorts); predict each test student's last-term
**new** courses from earlier terms only. Courses already attempted are excluded from the truth.
Metrics at k=5 vs random and popularity baselines.
"""),
code(r"""
from sklearn.model_selection import KFold

def cv_evaluate(algorithm="fpgrowth", min_support=0.01, weights=None, k=5):
    kf = KFold(5, shuffle=True, random_state=SEED)
    outs = []
    for tr, te in kf.split(ids):
        r = fit_recommender(ds, [ids[i] for i in tr], algorithm=algorithm, min_support=min_support,
                            min_confidence=0.5, min_lift=1.1, weights=weights)
        outs.append(evaluate(r, ds, [ids[i] for i in te], k=k))
    return sum(outs) / len(outs)

results = cv_evaluate()
print(results.round(3).to_string())
"""),
code(r"""
results["ndcg@5"].sort_values().plot.barh(figsize=(8, 4))
plt.title("NDCG@5 by method (student-wise 5-fold CV)")
plt.tight_layout(); plt.show()
"""),
md(r"""
### Do the hybrid weights matter?
Compare a few weightings by CV NDCG@5. Note the `grade` component alone ranks poorly (it predicts
*performance*, not *enrollment*), so expect a small grade weight to work best — check before trusting defaults.
"""),
code(r"""
from recsys import DEFAULT_WEIGHTS
variants = {
    "default": DEFAULT_WEIGHTS,
    "grade-light": dict(rules=0.35, user=0.25, item=0.15, interest=0.10, affinity=0.10, grade=0.05),
    "no-grade": dict(rules=0.30, user=0.25, item=0.20, interest=0.10, affinity=0.15, grade=0.0),
    "rules-heavy": dict(rules=0.50, user=0.20, item=0.10, interest=0.10, affinity=0.05, grade=0.05),
}
rows = {}
for name, w in variants.items():
    rows[name] = cv_evaluate(weights=w).loc["hybrid", "ndcg@5"]
pd.Series(rows, name="hybrid NDCG@5").sort_values(ascending=False)
"""),
md(r"""
### Apriori vs FP-Growth inside the recommender
"""),
code(r"""
for algo in ["fpgrowth", "apriori"]:
    r = cv_evaluate(algorithm=algo)
    print(algo, "hybrid NDCG@5 =", round(float(r.loc["hybrid", "ndcg@5"]), 3))
"""),
md(r"""
## 8. Learning paths

No prerequisite graph exists in the source, so a "path" is a sequence of recommended terms:
recommend → assume predicted grades → repeat (eligibility updates as attempted courses drop out).
"""),
code(r"""
sid = ids[0]
hist = ds.profile(sid, upto=ds.last_semester(sid) - 1)
print(f"Plan for student {sid} from term {hist.semester}:")
plan_semesters(rec, hist, n_semesters=3, per_semester=4)
"""),
md(r"""
## 9. Streamlit interface

`app.py` (below): existing-student replay (choose history horizon), new-student entry
(completed courses **with grades**, interests, expected study hours, attendance),
ranked recommendations with reasons + predicted grade, multi-term plan, mined-rules table, transcript.
Run it with `streamlit run app.py`.
"""),
code("%%writefile app.py\n" + app_src),
code(r"""
# Smoke test: both written files compile and the model trains on the cleaned data.
import py_compile
py_compile.compile("recsys.py", doraise=True)
py_compile.compile("app.py", doraise=True)
print("recsys.py + app.py compile OK; trained hybrid rules:",
      len(rec.rules.rules), "rules on", len(ids), "students")
"""),
md(r"""
## 10. Conclusions, limitations, next steps

**Findings**
- Student-wise 5-fold CV (section 7): every learned method beats random/popularity; see the printed
  table from this run for exact numbers. The `grade` component supports *readiness* explanation more
  than ranking (students enroll in courses regardless of predicted grade) — expect the ablation to
  favour a small grade weight.
- Cleaning demonstrably matters: grade-missingness is structural (only courses with enough scored
  activities have grades), behaviour fields are near-complete *among viewed courses*, and survey
  fields cover a minority subset — each handled by an explicit, logged rule (section 1).
- Apriori and FP-Growth return identical itemsets (verified in section 3); on this scale their
  runtimes are both small — FP-Growth's advantage grows with data size and lower support.

**Limitations (honest list)**
- MOOC learners, not campus degree students: recommendations are *next online courses*, and course
  names are de-identified (discipline + ID only in the catalog display).
- Only 39.5% of cohort enrollments have recorded grades; the grade model trains on that subset.
- Survey interests/behaviour-intention cover ~47% of the cohort; attendance/study-hours for the rest
  are activity-derived proxies, documented as such.
- Discipline distribution is skewed (Professions/Education dominate); popularity is a strong baseline.
- No prerequisites in the source: paths are sequential recommendations, not prerequisite-ordered paths.

**Next steps**
- Matrix factorisation (SVD/ALS); sequential pattern mining over term order; cross-validated weight tuning.
- A registrar export in the same 3-table schema (real course titles + prerequisites) needs no code change
  to the model logic — only the adapter in `prepare_canvas.py` would change.
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
Path("Course_Recommendation_System.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote Course_Recommendation_System.ipynb with {len(cells)} cells")
