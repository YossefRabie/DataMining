import unittest
import warnings

import numpy as np
import pandas as pd

from recsys import (
    Catalog,
    Dataset,
    HybridRecommender,
    ItemCF,
    Profile,
    RuleRecommender,
    SVDRecommender,
    SequenceMiner,
    UserCF,
    build_matrix,
    evaluate,
    fit_recommender,
    plan_semesters,
    profile_items,
    split_list,
)


def _make_synthetic_dataset():
    courses = pd.DataFrame([
        {"code": "C1", "name": "Intro CS", "track": "CS", "level": 1, "prereqs": ""},
        {"code": "C2", "name": "Data Structures", "track": "CS", "level": 2, "prereqs": "C1"},
        {"code": "C3", "name": "Algorithms", "track": "CS", "level": 3, "prereqs": "C2"},
        {"code": "M1", "name": "Calculus", "track": "Math", "level": 1, "prereqs": ""},
        {"code": "M2", "name": "Linear Algebra", "track": "Math", "level": 2, "prereqs": ""},
        {"code": "B1", "name": "Microeconomics", "track": "Biz", "level": 1, "prereqs": ""},
    ])
    students = pd.DataFrame([
        {"student_id": "S1", "interests": "Biz;CS", "study_hours": 5.0, "attendance": 0.9},
        {"student_id": "S2", "interests": "CS;Math", "study_hours": 4.0, "attendance": 0.8},
        {"student_id": "S3", "interests": "CS;Math", "study_hours": 6.0, "attendance": 0.85},
        {"student_id": "S4", "interests": "Biz;Math", "study_hours": 3.0, "attendance": 0.7},
    ])
    enrollments = pd.DataFrame([
        # S1 takes CS in term 1, then Biz in terms 2 & 3 (tests no-leakage at upto=1)
        {"student_id": "S1", "course": "C1", "semester": 1, "grade": 85, "grade_known": 1},
        {"student_id": "S1", "course": "B1", "semester": 2, "grade": 100, "grade_known": 0},
        {"student_id": "S1", "course": "M1", "semester": 3, "grade": 75, "grade_known": 1},
        # S2, S3, S4 form clear sequential & co-enrollment patterns
        {"student_id": "S2", "course": "C1", "semester": 1, "grade": 90, "grade_known": 1},
        {"student_id": "S2", "course": "M1", "semester": 1, "grade": 80, "grade_known": 1},
        {"student_id": "S2", "course": "C2", "semester": 2, "grade": 88, "grade_known": 1},
        {"student_id": "S2", "course": "M2", "semester": 3, "grade": 82, "grade_known": 1},
        {"student_id": "S3", "course": "C1", "semester": 1, "grade": 92, "grade_known": 1},
        {"student_id": "S3", "course": "C2", "semester": 2, "grade": 86, "grade_known": 1},
        {"student_id": "S3", "course": "M2", "semester": 2, "grade": 78, "grade_known": 1},
        {"student_id": "S3", "course": "C3", "semester": 3, "grade": 91, "grade_known": 1},
        {"student_id": "S4", "course": "M1", "semester": 1, "grade": 40, "grade_known": 1},  # failed
        {"student_id": "S4", "course": "B1", "semester": 1, "grade": 100, "grade_known": 0},
        {"student_id": "S4", "course": "M2", "semester": 2, "grade": 70, "grade_known": 1},
    ])
    return Dataset(courses, students, enrollments)


class TestRecSys(unittest.TestCase):
    def setUp(self):
        self.ds = _make_synthetic_dataset()

    def test_split_list(self):
        self.assertEqual(split_list(None), [])
        self.assertEqual(split_list(float("nan")), [])
        self.assertEqual(split_list(""), [])
        self.assertEqual(split_list("CS;Math"), ["CS", "Math"])

    def test_profile_and_advance(self):
        p = Profile(grades={"C1": 80, "M1": 40}, interests=("CS",), prior_gpa=80.0, semester=1)
        self.assertEqual(p.attempted, {"C1", "M1"})
        self.assertEqual(p.passed, {"C1"})
        p2 = p.advance({"C2": 90})
        self.assertEqual(p2.semester, 2)
        self.assertEqual(p2.passed, {"C1", "C2"})
        self.assertAlmostEqual(p2.prior_gpa, 85.0)

    def test_catalog_prereqs_and_path(self):
        cat = self.ds.catalog
        p = Profile(grades={"C1": 80})
        elig = cat.eligible(p)
        self.assertIn("C2", elig)
        self.assertNotIn("C3", elig)  # C2 not passed yet
        self.assertEqual(cat.path_to(p, "C3"), [["C2"], ["C3"]])

    def test_no_interest_leakage_in_upto(self):
        p_t1 = self.ds.profile("S1", upto=1)
        self.assertEqual(p_t1.interests, ("CS",))
        self.assertEqual(p_t1.attempted, {"C1"})

    def test_build_matrix_separates_ungraded(self):
        m = build_matrix(self.ds, ["S1", "S4"], ungraded_weight=0.5)
        self.assertAlmostEqual(m.loc["S1", "C1"], 0.85)
        self.assertAlmostEqual(m.loc["S1", "B1"], 0.50)  # grade_known=0 -> 0.5
        self.assertAlmostEqual(m.loc["S4", "M1"], 0.00)  # grade 40 < PASS_GRADE
        self.assertFalse(m.isna().any().any())

    def test_models_and_no_future_warning(self):
        m = build_matrix(self.ds, ["S1", "S2", "S3", "S4"])
        ucf = UserCF(k=2, beta=1.0).fit(m)
        icf = ItemCF(k=2, beta=1.0).fit(m)
        svd = SVDRecommender(n_components=2).fit(m)
        seq = SequenceMiner(min_count=1, min_confidence=0.1).fit(self.ds, ["S1", "S2", "S3", "S4"])

        p = self.ds.profile("S2", upto=1)
        self.assertEqual(len(ucf.score(p)), len(self.ds.catalog.codes))
        self.assertEqual(len(icf.score(p)), len(self.ds.catalog.codes))
        self.assertEqual(len(svd.score(p)), len(self.ds.catalog.codes))
        seq_scores, _ = seq.score(p, set(self.ds.catalog.eligible(p)))
        self.assertIn("C2", seq_scores)

        # Sequential path_to when prereqs are empty
        no_prereq_courses = self.ds.courses.assign(prereqs="")
        no_prereq_cat = Catalog(no_prereq_courses)
        layers = seq.path_to(Profile(grades={}), "M2", no_prereq_cat)
        self.assertTrue(len(layers) >= 1)
        self.assertEqual(layers[-1], ["M2"])

        # Verify HybridRecommender emits no FutureWarning even when rule_scores is empty
        empty_rules = RuleRecommender(min_support=0.99).fit([profile_items(p, self.ds.catalog)])
        rec = HybridRecommender(
            self.ds.catalog, empty_rules, ucf, icf, None, m.gt(0).mean(), svd=svd, sequences=seq
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            recs = rec.recommend(p, k=3)
        self.assertFalse(recs.empty)

    def test_fit_plan_and_evaluate(self):
        for alg in ("fpgrowth", "apriori"):
            rec = fit_recommender(self.ds, ["S1", "S2", "S3", "S4"], algorithm=alg, min_support=0.25, min_confidence=0.3)
            recs = rec.recommend(self.ds.profile("S1", upto=1), k=3)
            self.assertLessEqual(len(recs), 3)

        plan = plan_semesters(rec, Profile(grades={"C1": 85}, interests=("CS",)), n_semesters=2, per_semester=2)
        self.assertFalse(plan.empty)
        self.assertIn("semester", plan.columns)

        ev = evaluate(rec, self.ds, ["S1", "S2", "S3"], k=3)
        self.assertIn("ndcg@3", ev.columns)
        self.assertIn("seq", ev.index)
        self.assertIn("svd", ev.index)


if __name__ == "__main__":
    unittest.main()
