# Course Recommendation System (Project 2 — Bonus)

Personalized course recommendation for Canvas Network learners, based on **previous grades, interests,
completed (viewed) courses, and learning behaviour**. Built with **association rule mining
(Apriori, FP-Growth) + collaborative filtering + a grade-prediction model**, blended into a hybrid
ranker behind a **Streamlit** interface. Full details: [`DOCUMENTATION.md`](DOCUMENTATION.md) ·
Brief compliance: [`REQUIREMENTS_CHECK.md`](REQUIREMENTS_CHECK.md).

## Open in VS Code

Open this folder in VS Code (`File → Open Folder`, or `code .` from this directory).
The committed `.vscode/` config already points at the system Python 3.12 interpreter
(where `requirements.txt` packages are installed) and recommends the Python + Jupyter extensions.

1. Install the recommended extensions when prompted (Python, Pylance, Jupyter).
2. **Notebook:** open `Course_Recommendation_System.ipynb` → kernel picker (top-right) → Python 3.12 → *Run All*.
3. **App:** press `F5` → **Streamlit app**, then open http://localhost:8501.
   Other launch configs run the cleaning (`prepare_canvas.py`) and evaluation (`evaluate_canvas.py`) scripts.
4. If imports show red squiggles: `Python: Select Interpreter` → Python 3.12, then `Developer: Reload Window`.

## Quick start (terminal)

```bash
pip install -r requirements.txt
python prepare_canvas.py      # clean raw Canvas data -> data/*.csv + cleaning_log.csv (already done; rerun = rebuild)
python evaluate_canvas.py     # 5-fold student CV: predict last-term courses (hybrid NDCG@5 ~0.24)
streamlit run app.py          # web UI
```

Or open `Course_Recommendation_System.ipynb` and run all cells (it also calls the cleaning script itself).

## Team guides (4-person work division)

[`team_docs/`](team_docs/) contains one guide per teammate — role, theory, code walkthrough,
tasks/checklist, presentation script, and viva Q&A — plus a common glossary/viva doc everyone should read:

- `00_INDEX_and_Project_Overview.md` — start here (whole project on one page)
- `01_Person1_Data_and_Cleaning.md` — cleaning pipeline & dataset audit
- `02_Person2_Association_Rules.md` — Apriori / FP-Growth
- `03_Person3_Collaborative_Filtering_and_Hybrid.md` — UserCF / ItemCF / grade model / hybrid
- `04_Person4_Evaluation_UI_and_Integration.md` — CV evaluation, Streamlit app, final checklist
- `05_Common_Glossary_and_Viva_Questions.md` — glossary + cross-cutting exam questions

## What's inside

| Path | What |
|---|---|
| `data/raw/canvas/` | Raw Canvas Network person-course file (325,199 rows, 238 courses) + documentation PDFs |
| `prepare_canvas.py` | Cleaning pipeline: dedupe, catalog/cohort filters, grade/behaviour derivation → 2,313 students, 185 courses, 10,112 enrollments (3,994 with recorded grades) |
| `data/cleaning_log.csv` | Audit trail: every issue found in the raw data, its count, and the action taken |
| `recsys.py` | Rules + UserCF/ItemCF + grade model (prior grades & behaviour) + hybrid + planning + evaluation |
| `app.py` | Streamlit: recommendations with reasons + predicted grade, learning plan, rules table, transcript |
| `evaluate_canvas.py` | Student-wise 5-fold CV (hide last term; hybrid NDCG@5 0.240 vs popularity 0.181) |
| `Course_Recommendation_System.ipynb` | Report notebook (rebuild via `build_notebook.py`) |

## Data notes (one minute version)

Real Canvas Network enrollments: **recorded grades** where courses have enough scored activities
(39.5% of the cohort's viewed enrollments; the rest carry a documented completion sentinel),
**learning behaviour** from activity counts (`nevents`, days-active/course-length) plus survey
expected-hours for ~46% of the cohort, **interests** from course disciplines. Terms are
course-start quarters (2014Q1–2015Q3). See `DOCUMENTATION.md` §1 for the full audit table.
