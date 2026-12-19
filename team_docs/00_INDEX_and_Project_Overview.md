# Team Docs — Index & Project Overview (read this first, everyone)

## Who gets which document

| Doc | Person | You own |
|---|---|---|
| `01_Person1_Data_and_Cleaning.md` | **Person 1 — Data & Cleaning** | Raw Canvas files → clean dataset |
| `02_Person2_Association_Rules.md` | **Person 2 — Association Rules** | Apriori / FP-Growth mining |
| `03_Person3_Collaborative_Filtering_and_Hybrid.md` | **Person 3 — CF & Hybrid** | UserCF, ItemCF, hybrid ranker, learning plan |
| `04_Person4_Evaluation_UI_and_Integration.md` | **Person 4 — Evaluation, UI & Integration** | CV evaluation, metrics, Streamlit app, final assembly |
| `05_Common_Glossary_and_Viva_Questions.md` | **Everyone** | Whole-project explanation + glossary + likely examiner questions |

Each person doc contains: your mission, the theory you must understand, a walkthrough of *your* code, step-by-step tasks with exact commands, expected outputs/screenshots to capture, your report-section outline, a 2–3 minute presentation script, and viva Q&A for your part.

## The project in 30 seconds

> We built a **personalized course recommender** for Canvas Network online learners.
> Given a student's completed courses and interest tracks, the system ranks the courses they
> should take next and explains each recommendation. It combines **association rule mining**
> (Apriori/FP-Growth: "students who took X usually take Y") with **collaborative filtering**
> ("similar students took Y") in a weighted hybrid, evaluated honestly with student-wise
> 5-fold cross-validation (hybrid NDCG@5 = **0.240** vs popularity 0.181, random 0.023),
> behind a Streamlit web interface.

## The whole pipeline (everyone must be able to draw this)

```text
RAW DATA (data/raw/canvas/)
  CNPC_1401-1509_DI_v1_1_2016-03-01.csv   (325,199 person-course rows, 238 courses, 10 disciplines)
  + documentation PDFs (variable definitions)
        │  prepare_canvas.py  (Person 1) — cleaning + anonymization + derived interests
        ▼
CLEANED TABLES (data/)
  courses.csv (185) · students.csv (2,313: S0001..) · enrollments.csv (10,112; grade + grade_known)
        │
        ├── Basket per student ──────► Association rules (Person 2)      ──┐
        ├── Student×Course matrix ───► UserCF + ItemCF (Person 3)         ├──► Hybrid ranker
        └── Interest tracks + affinity (Person 3) ────────────────────────┘        │
                                                                                    ▼
                              Top-5 courses + "why" text  →  Streamlit app (Person 4)
                              Multi-semester plan (Person 3 logic, Person 4 UI tab)
        │
        └── Evaluation (Person 4): 5-fold student CV, predict Spring from Fall,
            Precision/Recall/HitRate/NDCG @5  →  notebook §6, evaluate_canvas.py
```

## Key facts everyone must state correctly

1. **Dataset is REAL Canvas Network data** (2,313 students, 185 courses, 10,112 viewed enrollments) — *not* synthetic.
   Earlier Georgia/synthetic/HarvardX datasets were profiled, then removed at the Canvas switch.
2. **The source HAS grades + behaviour** (recorded grades for 39.5% of cohort enrollments;
   activity counts + survey expected-hours). Ungraded viewed courses carry a flagged 100 sentinel
   (`grade_known=0`); the grade model trains only on recorded grades. No prerequisites in source.
3. Cleaning handles *structural* missingness: grades exist only where courses have scored activities (74.8% of raw rows missing), behaviour is complete among viewed rows, survey fields cover a subset — every rule logged with counts.
4. Interests are **derived** from course disciplines of completed courses.
5. Evaluation is **student-wise 5-fold CV** hiding each test student's last term
   (course-start quarter); already-attempted courses are excluded from the truth.
6. Complexity rating: **8/10** (Bonus-project tier) — breakdown in `DOCUMENTATION.md` §7.

## File map (where everything lives)

| File | Owner | Purpose |
|---|---|---|
| `prepare_canvas.py` | P1 | Cleaning pipeline (raw → cleaned + `data/cleaning_log.csv`) |
| `recsys.py` — `mine_rules`, `RuleRecommender` | P2 | Association rules |
| `recsys.py` — `UserCF`, `ItemCF`, `GradeModel`, `HybridRecommender`, `plan_semesters` | P3 | CF + hybrid + planning |
| `recsys.py` — `Dataset`, `Catalog`, `Profile`, `evaluate` | shared (P4 integrates) | Data structures + evaluation |
| `evaluate_canvas.py`, `app.py` | P4 | CV results + Streamlit UI |
| `Course_Recommendation_System.ipynb` | all (sections per person) | Executable report notebook |
| `build_notebook.py` | P4 | Regenerates the notebook with current `recsys.py`/`app.py` embedded |
| `DOCUMENTATION.md`, `README.md` | P4 (assembly) | Full project documentation |
| `team_docs/` (this folder) | everyone | Your individual guides |

## Team rules

1. **Freeze the data schema first** (P1): `courses(code,name,track,level,prereqs)`,
   `students(student_id,interests,study_hours,attendance)`,
   `enrollments(student_id,course,semester,grade)`. Nobody changes column names without telling the team.
2. **One owner per file-section** to avoid edit conflicts (see table above).
3. Each person: run your section end-to-end, capture your screenshots, write your report subsection.
4. Final week: P4 runs the full pipeline (clean → evaluate → notebook Run-All → app test) on a clean checkout.
