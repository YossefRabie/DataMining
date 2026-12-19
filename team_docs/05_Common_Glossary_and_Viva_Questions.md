# Common Glossary & Viva Questions — everyone must know this

## 1. Elevator pitches

**30 seconds:** "We recommend next-semester courses to Canvas Network learners from their
completed courses and interest tracks, combining Apriori/FP-Growth association rules with user- and
item-based collaborative filtering in a hybrid ranker, evaluated by student-wise cross-validation
(hybrid NDCG@5 0.240 vs 0.181 popularity) behind a Streamlit interface."

**2 minutes:** Add — real (not synthetic) data, 2,313 students/185 courses/10,112 enrollments; recorded grades + behaviour proxies
because the source has no grades; cleaning audit with zero empty cells but 26 duplicate records and
name-variant merging; term-rotated catalog forcing student-CV evaluation; every recommendation explained.

## 2. Glossary (plain English)

| Term | Meaning in *this* project |
|---|---|
| Basket / transaction | One student's completed courses (+ `INT:`/`STRONG:` tags) as a set of items |
| Support | Fraction of students whose basket contains a pattern (0.01 ≈ 23 of 2,313 students) |
| Confidence | P(consequent \| antecedent) — rule reliability from the left side's perspective |
| Lift | Confidence ÷ consequent's base rate; >1 = better than chance |
| Apriori | Level-wise candidate generation + repeated scans |
| FP-Growth | Prefix-tree compression + recursive mining, no candidates; same output, better scaling |
| Implicit feedback | Enrolled=1 / not-enrolled=0 as the only signal (no ratings exist) |
| Cosine similarity | Overlap direction between two student (or course) vectors, 0–1 |
| UserCF / ItemCF | "Similar students took it" / "similar to courses you took" |
| Track | Course discipline (10 values, e.g. Computer Science, Education) — our category & interest space |
| Affinity | Share of a student's completed courses inside a candidate course's track |
| Sentinel grade | `grade=100` for viewed-but-ungraded courses, flagged `grade_known=0`; recorded grades are real (0–100) |
| Cold start | New student/course with no history → learned scores are 0 → fall back to interest/popularity |
| Structural zero | Matrix cell empty because the course wasn't taken (not missing data to impute) |
| Leakage | Model sees the answer during training (we hide each test student's Spring) |
| NDCG@5 | Ranking quality in Top-5: hits higher up count more; 1.0 = perfect ordering of the truth |
| Precision@k / Recall@k | Of your Top-k, how many were right / of the truth, how much you found |
| HitRate@k | Fraction of students with at least one hit in Top-k |
| Occurrence-indexed identity | Distinguishing same-name records as 1st/2nd/… distinct students (names aren't IDs here) |

## 3. Cross-cutting viva questions (any examiner question may go to anyone)

1. **"Is your data real or synthetic?"** → Real Canvas Network person-course data (325,199 raw rows),
   cleaned by `prepare_canvas.py` into 2,313 students × 185 courses. Georgia/HarvardX/synthetic
   candidates were profiled and removed at the switch (see `DOCUMENTATION.md` §1).
2. **"Where are the prerequisites?"** → Absent from the source (eligibility = not yet viewed, stated as a limitation).
   Grades ARE present but only where courses have scored activities (39.5% of cohort rows) — the grade model trains on recorded rows only.
3. **"Show me cleaning mattered."** → Deduping 147 duplicate enrollments, filtering to viewed courses and
   multi-course users, and flagging recorded vs sentinel grades (`grade_known`) all change supports and
   prevent training on invented grades; `cleaning_log.csv` counts every action.
4. **"Why not OULAD?"** → One module per student → basket size 1 → no rules/CF possible at course level.
5. **"Rules alone nearly tie the hybrid — why hybrid?"** → Hybrid (NDCG 0.240) is best on every metric vs rules (0.227)
   and user-CF (0.215), degrades gracefully for cold-start profiles, and every output carries a reason + predicted grade.
6. **"Apriori vs FP-Growth — which won?"** → Tie by design: identical itemsets (verified set-equality),
   both fit within seconds at this scale (a full CV fit incl. CF + grade model ≈3.5 s). FP-Growth wins asymptotically — future work at scale.
7. **"Small dataset — can you trust these numbers?"** → Rankings vs baselines are large (0.240 vs 0.023–0.181);
   fine differences between learned methods are indicative only. Limitations section states this explicitly.
8. **"Privacy / ethics?"** → Source IDs already de-identified; we map users to `S0001…` and store no mapping;
   cite the DOI and follow Dataverse norms (maintain anonymity of human subjects).
9. **"What would you do with a real registrar export?"** → Same 3-table schema already supports real course titles and
   prerequisites: only the adapter (`prepare_canvas.py`) changes, eligibility enforces the prereq graph,
   and `path_to()` gives true prerequisite paths. Grade/behaviour modelling already works.
10. **"Biggest limitation?"** → MOOC context (not campus degree students), grades recorded for only 39.5% of cohort enrollments, no prerequisites or titles in the source (documented
    in §6) — pick the one matching your role.

## 4. Do / Don't presentation rules

- ✅ Say: "real Canvas Network data, recorded grades + behaviour proxies where present, student-wise CV, hybrid NDCG@5 ≈ 0.24 vs popularity 0.18."
- ❌ Don't say: "Georgia Tech/synthetic data" (removed prototypes), "certified = passed for everyone" (thresholds vary by course),
  "prerequisite paths" (none in source), "FP-Growth is faster" (not measurable at this scale), or any exact
  number you haven't just reproduced by running the code.

## 5. Rehearsal drill (30 min, whole team)

1. Each person presents their part (3 min) while another operates the demo/notebook.
2. Others ask 2 viva questions from their doc + 1 cross-cutting question above.
3. Rotate until everyone has presented once and operated once.
4. Final: Person 4 runs the integration checklist (`04_…md` §4) from scratch.
