"""Evaluation on the Canvas Network data — student-wise 5-fold CV.

Protocol (no leakage):
  * Split STUDENTS into 5 folds. Train on the other students' FULL histories
    (past cohorts, legitimately known at prediction time).
  * Predict each test student's last-term courses from earlier terms only.
  * Ground truth = last-term courses NOT already attempted in earlier terms.
  * Metrics: Precision@5, Recall@5, HitRate@5, NDCG@5 vs random/popularity.

Run:  python evaluate_canvas.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from recsys import Dataset, evaluate, fit_recommender

def load():
    return Dataset(pd.read_csv("data/courses.csv", dtype={"code": str}),
                   pd.read_csv("data/students.csv", dtype={"student_id": str}),
                   pd.read_csv("data/enrollments.csv", dtype={"student_id": str, "course": str}))

def cv_evaluate(ds, ids, algorithm="fpgrowth", min_support=0.02, weights=None, k=5):
    kf = KFold(5, shuffle=True, random_state=42)
    outs, rule_counts = [], []
    for tr, te in kf.split(ids):
        rec = fit_recommender(ds, ids[tr], algorithm=algorithm, min_support=min_support,
                              min_confidence=0.5, min_lift=1.1, weights=weights)
        rule_counts.append(len(rec.rules.rules))
        outs.append(evaluate(rec, ds, ids[te], k=k))
    return sum(outs) / len(outs), rule_counts

def main():
    ds = load()
    ids = np.array(list(ds.students.index))
    print(f"students={len(ids)} courses={len(ds.catalog.codes)} enrollments={len(ds.enrollments)}")
    for algo in ["fpgrowth", "apriori"]:
        for min_support in [0.01, 0.02]:
            res, counts = cv_evaluate(ds, ids, algorithm=algo, min_support=min_support)
            print(f"\n== {algo} min_support={min_support}: rules per fold={counts} ==")
            print(res.round(3).to_string())

if __name__ == "__main__":
    main()
