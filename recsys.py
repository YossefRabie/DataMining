"""
recsys.py - core code of the Course Recommendation System.
Shared by the notebook and the Streamlit app (app.py).

Data mode (Canvas Network Person-Course): real grades where recorded
(grade_known=1 in enrollments.csv; grade scaled 0-100), completion sentinel
100 for viewed-but-ungraded courses, and per-student learning-behaviour
proxies in students.csv (survey expected hours; attendance = days-active /
course-length). The hybrid therefore includes a grade-prediction component
trained on recorded grades, using prior grades + behaviour + course history.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics.pairwise import cosine_similarity

PASS_GRADE = 50      # minimum passing grade (Canvas grades scaled to 0-100)
STRONG_GRADE = 80    # average grade in a track that counts as "strong in that track"
TAGS = ("INT:", "STRONG:")   # prefixes of non-course items in the baskets


def split_list(x):
    """'A;B' -> ['A', 'B'] (empty / NaN -> [])."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [p for p in str(x).split(";") if p]


# ----------------------------------------------------------------------------------------
# Student profile, catalog, dataset
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Profile:
    """Everything the recommender knows about one student at one point in time."""
    grades: dict                 # {course_code: grade} for every attempted course (100 sentinel if ungraded)
    interests: tuple = ()        # e.g. ("Computer Science",)
    study_hours: float = 12.0    # learning behaviour: expected hours/week (survey or user-entered)
    attendance: float = 0.85     # learning behaviour: days-active / course-length proxy
    prior_gpa: float = float("nan")  # mean of *recorded* grades only (excludes completion sentinels)
    semester: int = 1            # the semester the student is about to take
    student_id: object = None
    ungraded: frozenset = frozenset()  # courses whose grade is a completion sentinel (grade_known=0)

    @property
    def attempted(self):
        return set(self.grades)

    @property
    def passed(self):
        return {c for c, g in self.grades.items() if g >= PASS_GRADE}

    @property
    def gpa(self):
        return float(np.mean(list(self.grades.values()))) if self.grades else float("nan")

    def advance(self, new_grades: dict):
        """Profile after one more semester with the given {course: grade}."""
        g = dict(self.grades)
        g.update(new_grades)
        known = [v for v in new_grades.values()]
        prior = float(np.nanmean([v for v in [self.prior_gpa, *known] if not (isinstance(v, float) and np.isnan(v))])) \
            if (not (isinstance(self.prior_gpa, float) and np.isnan(self.prior_gpa)) or known) else float("nan")
        ungraded = frozenset(c for c in self.ungraded if c not in new_grades)
        return replace(self, grades=g, prior_gpa=prior, semester=self.semester + 1,
                       student_id=None, ungraded=ungraded)


class Catalog:
    """Course catalog with the prerequisite graph."""

    def __init__(self, courses: pd.DataFrame):
        self.table = courses.set_index("code")
        self.codes = list(self.table.index)
        self.name = self.table["name"].to_dict()
        self.track = self.table["track"].to_dict()
        self.level = self.table["level"].to_dict()
        self.prereqs = {c: split_list(p) for c, p in self.table["prereqs"].items()}

    def eligible(self, profile: Profile):
        """Courses the student has not attempted and whose prerequisites are all passed.
        Canvas data has no prerequisites, so this is 'not yet taken'."""
        passed, attempted = profile.passed, profile.attempted
        return [c for c in self.codes
                if c not in attempted and all(p in passed for p in self.prereqs[c])]

    def path_to(self, profile: Profile, goal: str):
        """Ordered 'layers' of courses the student must still pass to be able to take `goal`."""
        needed, stack = set(), [goal]
        while stack:
            c = stack.pop()
            if c in needed or c in profile.passed:
                continue
            needed.add(c)
            stack.extend(self.prereqs[c])
        done, layers = set(profile.passed), []
        while needed:
            layer = sorted(c for c in needed if all(p in done for p in self.prereqs[c]))
            if not layer:
                break
            layers.append(layer)
            done |= set(layer)
            needed -= set(layer)
        return layers


class Dataset:
    """Courses + students + enrollments with helpers to build profiles."""

    def __init__(self, courses, students, enrollments):
        self.courses = courses
        self.catalog = Catalog(courses)
        self.students = students.set_index("student_id")
        self.enrollments = enrollments
        self._by_student = {sid: g for sid, g in enrollments.groupby("student_id")}

    def last_semester(self, sid):
        return int(self._by_student[sid].semester.max())

    def profile(self, sid, upto=None) -> Profile:
        """Profile of student `sid` using the history up to and including semester `upto`."""
        g = self._by_student[sid]
        upto = self.last_semester(sid) if upto is None else upto
        h = g[g.semester <= upto]
        row = self.students.loc[sid]
        study_hours = float(row.study_hours) if pd.notna(row.study_hours) else np.nan
        attendance = float(row.attendance) if pd.notna(row.attendance) else 0.85
        if "grade_known" in h.columns:
            known = h[h.grade_known == 1].grade
            ungraded = frozenset(h[h.grade_known == 0].course)
        else:
            known = h.grade
            ungraded = frozenset()
        prior_gpa = float(known.mean()) if len(known) else float("nan")
        # Compute interests strictly from history up to `upto` to prevent future-term leakage in CV
        if len(h):
            track_counts = Counter(self.catalog.track[c] for c in h.course if c in self.catalog.track)
            interests = tuple(sorted(t for t, _ in track_counts.most_common(2)))
        else:
            interests = tuple(split_list(row.interests))
        return Profile(grades=dict(zip(h.course, h.grade.astype(int))),
                       interests=interests,
                       study_hours=study_hours, attendance=attendance, prior_gpa=prior_gpa,
                       semester=upto + 1, student_id=sid, ungraded=ungraded)

    def courses_in_semester(self, sid, semester):
        g = self._by_student[sid]
        return set(g[g.semester == semester].course)


def profile_items(profile: Profile, catalog: Catalog):
    """Basket of items describing a student: passed courses + interest tags + 'strong in track' tags."""
    items = set(profile.passed)
    items |= {f"INT:{i}" for i in profile.interests}
    by_track = {}
    for c, g in profile.grades.items():
        by_track.setdefault(catalog.track[c], []).append(g)
    for t, gs in by_track.items():
        if len(gs) >= 2 and np.mean(gs) >= STRONG_GRADE:
            items.add(f"STRONG:{t}")
    return items


def build_matrix(ds: Dataset, student_ids, ungraded_weight=0.5):
    """Student x course matrix: grade/100 if recorded, `ungraded_weight` if ungraded completion, else 0."""
    e = ds.enrollments[ds.enrollments.student_id.isin(student_ids) & (ds.enrollments.grade >= PASS_GRADE)].copy()
    if "grade_known" in e.columns:
        e["_val"] = np.where(e["grade_known"] == 1, e["grade"] / 100.0, float(ungraded_weight))
    else:
        e["_val"] = e["grade"] / 100.0
    m = e.pivot_table(index="student_id", columns="course", values="_val", aggfunc="max")
    m = m.reindex(index=list(student_ids), columns=ds.catalog.codes).fillna(0.0)
    return m


# ----------------------------------------------------------------------------------------
# 1) Association rules (Apriori / FP-Growth)
# ----------------------------------------------------------------------------------------
def mine_rules(transactions, algorithm="fpgrowth", min_support=0.05, min_confidence=0.5,
               min_lift=1.1, max_len=3):
    """Frequent itemsets + association rules from a list of baskets (sets of items)."""
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
    miner = {"apriori": apriori, "fpgrowth": fpgrowth}[algorithm]
    itemsets = miner(onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    if len(itemsets) == 0:
        return itemsets, pd.DataFrame()
    rules = association_rules(itemsets, num_itemsets=len(onehot), metric="confidence",
                              min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].reset_index(drop=True)
    return itemsets, rules


class RuleRecommender:
    """Scores candidate courses with the association rules whose antecedent the student satisfies."""

    def __init__(self, algorithm="fpgrowth", min_support=0.05, min_confidence=0.5, min_lift=1.1, max_len=3):
        self.params = dict(algorithm=algorithm, min_support=min_support, min_confidence=min_confidence,
                           min_lift=min_lift, max_len=max_len)

    def fit(self, transactions):
        self.itemsets, self.rules = mine_rules(transactions, **self.params)
        # keep only rules that predict *courses* (not interest / strength tags)
        self._rules = [
            (set(r.antecedents), set(r.consequents), r.confidence, r.lift)
            for r in self.rules.itertuples()
            if not any(c.startswith(TAGS) for c in r.consequents)
        ]
        return self

    def score(self, items, candidates):
        """-> ({course: confidence*lift of the best firing rule}, {course: (antecedent, conf, lift)})"""
        scores, why = {}, {}
        for ant, cons, conf, lift in self._rules:
            if ant <= items:
                for c in cons:
                    if c in candidates and conf * lift > scores.get(c, 0.0):
                        scores[c] = conf * lift
                        why[c] = (ant, conf, lift)
        return scores, why

    def table(self):
        """Readable rules table."""
        if len(self.rules) == 0:
            return pd.DataFrame()
        t = self.rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
        t["antecedents"] = t.antecedents.map(lambda s: ", ".join(sorted(s)))
        t["consequents"] = t.consequents.map(lambda s: ", ".join(sorted(s)))
        return t.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# 2) Collaborative filtering & latent factors (UserCF, ItemCF, SVD)
# ----------------------------------------------------------------------------------------
def _profile_vector(profile: Profile, codes, ungraded_weight=0.5):
    """Map a student profile onto the ordered course vector."""
    passed = profile.passed
    return np.array([
        ungraded_weight if c in profile.ungraded else (profile.grades[c] / 100.0)
        if c in passed else 0.0
        for c in codes
    ])


class UserCF:
    """User-based CF with significance weighting: score(course) = similarity-weighted rating of top-k neighbours."""

    def __init__(self, k=25, beta=5.0):
        self.k = k
        self.beta = beta

    def fit(self, matrix: pd.DataFrame):
        self.codes = list(matrix.columns)
        self.ids = list(matrix.index)
        self.values = matrix.values
        self._bin = (self.values > 0).astype(float)
        return self

    def vector(self, profile: Profile):
        return _profile_vector(profile, self.codes)

    def neighbours(self, profile: Profile):
        v = self.vector(profile)
        sims = cosine_similarity(v.reshape(1, -1), self.values)[0]
        if self.beta > 0:
            common = self._bin @ (v > 0).astype(float)
            sims = sims * np.minimum(common, self.beta) / self.beta
        if profile.student_id in self.ids:                      # never use the student as own neighbour
            sims[self.ids.index(profile.student_id)] = -1
        top = np.argsort(-sims)[: self.k]
        top = top[sims[top] > 0]
        return top, sims[top]

    def score(self, profile: Profile):
        top, w = self.neighbours(profile)
        if len(top) == 0:
            return pd.Series(0.0, index=self.codes)
        return pd.Series(w @ self.values[top] / w.sum(), index=self.codes)


class ItemCF:
    """Item-based CF with significance weighting & active-neighbour normalization."""

    def __init__(self, k=15, beta=5.0):
        self.k = k
        self.beta = beta

    def fit(self, matrix: pd.DataFrame):
        self.codes = list(matrix.columns)
        vals = matrix.values
        # Adjusted cosine: center each student's non-zero entries around their mean
        mask = vals > 0
        row_counts = mask.sum(axis=1, keepdims=True)
        row_means = np.divide(vals.sum(axis=1, keepdims=True), row_counts,
                              out=np.zeros_like(row_counts, dtype=float), where=row_counts > 0)
        centered = np.where(mask, vals - row_means, 0.0)
        # Blend raw and centered cosine (pure centered can be noisy when variance is low)
        sim_raw = cosine_similarity(vals.T)
        sim_adj = cosine_similarity(centered.T)
        sim = 0.7 * sim_raw + 0.3 * np.maximum(sim_adj, 0.0)
        if self.beta > 0:
            co_counts = mask.astype(float).T @ mask.astype(float)
            sim = sim * np.minimum(co_counts, self.beta) / self.beta
        np.fill_diagonal(sim, 0.0)
        keep = np.zeros_like(sim)
        idx = np.argsort(-sim, axis=1)[:, : self.k]            # k nearest courses per course
        rows = np.arange(len(sim))[:, None]
        keep[rows, idx] = sim[rows, idx]
        self.sim = keep
        self.sim_full = pd.DataFrame(sim, index=self.codes, columns=self.codes)
        return self

    def score(self, profile: Profile):
        v = _profile_vector(profile, self.codes)
        active = (v > 0).astype(float)
        denom = self.sim @ active
        num = self.sim @ v
        # Multiply by sqrt(active_sim) signal or normalize over active neighbours so rare items don't dominate
        scores = np.divide(num, denom + 1e-9, out=np.zeros_like(num), where=denom > 0)
        # Weight by strength of evidence (items similar to multiple taken courses rank higher)
        return pd.Series(scores * np.minimum(denom, 1.0), index=self.codes)


class SVDRecommender:
    """Implicit/explicit latent-factor model via TruncatedSVD on the student-course matrix."""

    def __init__(self, n_components=32, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, matrix: pd.DataFrame):
        self.codes = list(matrix.columns)
        n_comp = max(1, min(self.n_components, min(matrix.shape) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.svd.fit(matrix.values)
        self.components_ = self.svd.components_
        return self

    def score(self, profile: Profile):
        v = _profile_vector(profile, self.codes)
        if not np.any(v):
            return pd.Series(0.0, index=self.codes)
        latent = v @ self.components_.T
        recon = latent @ self.components_
        return pd.Series(recon, index=self.codes)


# ----------------------------------------------------------------------------------------
# 2b) Sequential pattern mining (temporal course transitions across terms)
# ----------------------------------------------------------------------------------------
class SequenceMiner:
    """Mines directed temporal transitions A (term s1) -> B (term s2 > s1) for ranking and learning paths."""

    def __init__(self, min_count=5, min_confidence=0.05):
        self.min_count = min_count
        self.min_confidence = min_confidence
        self.transitions = {}     # {(a, b): (count, confidence, lift)}
        self.preds_of = {}        # {b: [(a, count, conf, lift), ...]}
        self.succs_of = {}        # {a: [(b, count, conf, lift), ...]}

    def fit(self, ds: Dataset, student_ids):
        trans = Counter()
        src_counts = Counter()
        dst_counts = Counter()
        n_students = 0
        e = ds.enrollments[ds.enrollments.student_id.isin(student_ids) & (ds.enrollments.grade >= PASS_GRADE)]
        for sid, g in e.groupby("student_id"):
            n_students += 1
            by_sem = g.groupby("semester")["course"].apply(set).sort_index()
            sems = list(by_sem.index)
            if len(sems) < 2:
                continue
            for i in range(len(sems) - 1):
                earlier = by_sem.iloc[i]
                later = set().union(*by_sem.iloc[i + 1:])
                for a in earlier:
                    src_counts[a] += 1
                    for b in later:
                        if a != b:
                            trans[(a, b)] += 1
            for b in set().union(*by_sem.iloc[1:]):
                dst_counts[b] += 1

        n_students = max(1, n_students)
        self.transitions = {}
        self.preds_of = {}
        self.succs_of = {}
        for (a, b), cnt in trans.items():
            if cnt < self.min_count:
                continue
            conf = cnt / max(1, src_counts[a])
            if conf < self.min_confidence:
                continue
            p_b = dst_counts[b] / n_students
            lift = conf / max(1e-9, p_b)
            self.transitions[(a, b)] = (cnt, conf, lift)
            self.preds_of.setdefault(b, []).append((a, cnt, conf, lift))
            self.succs_of.setdefault(a, []).append((b, cnt, conf, lift))
        for b in self.preds_of:
            self.preds_of[b].sort(key=lambda x: (x[2] * math.log1p(x[1]), x[1]), reverse=True)
        for a in self.succs_of:
            self.succs_of[a].sort(key=lambda x: (x[2] * math.log1p(x[1]), x[1]), reverse=True)
        return self

    def score(self, profile: Profile, candidates):
        """Score candidate courses by temporal transition strength from the student's passed courses."""
        passed = profile.passed
        scores = {}
        why = {}
        for c in candidates:
            best_s, best_info = 0.0, None
            for a, cnt, conf, lift in self.preds_of.get(c, ()):
                if a in passed:
                    s = conf * math.log1p(cnt)
                    if s > best_s:
                        best_s = s
                        best_info = (a, cnt, conf, lift)
            if best_s > 0:
                scores[c] = best_s
                why[c] = best_info
        return scores, why

    def path_to(self, profile: Profile, goal: str, catalog: Catalog, max_steps=4):
        """Data-driven sequential path to `goal` when explicit prerequisites are absent."""
        if catalog.prereqs.get(goal):
            return catalog.path_to(profile, goal)
        if goal in profile.passed:
            return []
        layers = [[goal]]
        visited = {goal} | set(profile.passed)
        cur = goal
        for _ in range(max_steps - 1):
            preds = [
                (a, cnt, conf, lift)
                for a, cnt, conf, lift in self.preds_of.get(cur, ())
                if a not in visited
            ]
            if not preds:
                break
            # Prefer same-track precursors first, then highest transition score
            preds.sort(key=lambda x: (catalog.track.get(x[0]) == catalog.track.get(cur),
                                      x[2] * math.log1p(x[1])), reverse=True)
            best_prev = preds[0][0]
            layers.append([best_prev])
            visited.add(best_prev)
            cur = best_prev
        layers.reverse()
        return layers


# ----------------------------------------------------------------------------------------
# 3) Grade prediction (previous grades + learning behaviour + course history)
# ----------------------------------------------------------------------------------------
# Trained only on rows with a *recorded* grade (grade_known=1). Features are known
# BEFORE the semester starts: prior_gpa uses earlier semesters only (no leakage),
# study_hours/attendance are the student's behaviour proxies, course_mean is the
# train-set mean grade of the course, popularity is its train enrollment share.
GRADE_FEATURES = ["prior_gpa", "study_hours", "attendance", "course_mean",
                  "interest_match", "semester", "popularity"]


def _graded(ds: Dataset, student_ids):
    e = ds.enrollments[ds.enrollments.student_id.isin(student_ids)]
    if "grade_known" in e.columns:
        e = e[e.grade_known == 1]
    return e


def grade_frame(ds: Dataset, student_ids):
    """One row per *graded* enrollment, with features known before that semester."""
    e = _graded(ds, student_ids).copy()
    agg = (e.groupby(["student_id", "semester"])["grade"].agg(["sum", "count"]).reset_index()
             .sort_values(["student_id", "semester"]))
    agg["cum_sum"] = agg.groupby("student_id")["sum"].cumsum() - agg["sum"]      # earlier semesters only
    agg["cum_cnt"] = agg.groupby("student_id")["count"].cumsum() - agg["count"]
    agg["prior_gpa"] = agg["cum_sum"] / agg["cum_cnt"].replace(0, np.nan)
    e = e.merge(agg[["student_id", "semester", "prior_gpa"]], on=["student_id", "semester"])
    e = e.join(ds.students[["study_hours", "attendance", "interests"]], on="student_id")
    e["interest_match"] = [int(ds.catalog.track[c] in split_list(i)) for c, i in zip(e.course, e.interests)]
    return e


class GradeModel:
    """Gradient-boosting regressor predicting the grade in a candidate course."""

    def fit(self, ds: Dataset, student_ids):
        self.catalog = ds.catalog
        f = grade_frame(ds, student_ids)
        self.course_mean = f.groupby("course").grade.mean()
        self.global_mean = float(f.grade.mean())
        enr = ds.enrollments[ds.enrollments.student_id.isin(list(student_ids))]
        self.popularity = enr.course.value_counts(normalize=True)
        self.study_median = float(f.study_hours.median()) if f.study_hours.notna().any() else 3.0
        self.att_median = float(f.attendance.median()) if f.attendance.notna().any() else 0.15
        self.model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.08,
                                               random_state=0)
        self.model.fit(self._x(f), f.grade)
        return self

    def _x(self, f):
        x = f.copy()
        x["course_mean"] = x.course.map(self.course_mean).fillna(self.global_mean)
        x["popularity"] = x.course.map(self.popularity).fillna(0.0)
        x["prior_gpa"] = x.prior_gpa.fillna(self.global_mean)
        x["study_hours"] = x.study_hours.fillna(getattr(self, "study_median", 3.0))
        x["attendance"] = x.attendance.fillna(getattr(self, "att_median", 0.15))
        return x[GRADE_FEATURES]

    def evaluate(self, ds: Dataset, student_ids):
        """RMSE / MAE on unseen students' graded enrollments, vs a 'course average' baseline."""
        f = grade_frame(ds, student_ids)
        pred = self.model.predict(self._x(f))
        base = f.course.map(self.course_mean).fillna(self.global_mean)
        rmse = lambda p: float(np.sqrt(np.mean((f.grade - p) ** 2)))
        return {"rmse": rmse(pred), "mae": float(np.mean(np.abs(f.grade - pred))),
                "baseline_rmse (course average)": rmse(base), "n_graded_rows": len(f)}

    def predict(self, profile: Profile, codes):
        gpa = profile.prior_gpa if pd.notna(profile.prior_gpa) else self.global_mean
        f = pd.DataFrame({
            "course": list(codes), "prior_gpa": gpa,
            "study_hours": profile.study_hours, "attendance": profile.attendance,
            "semester": profile.semester,
            "interest_match": [int(self.catalog.track[c] in profile.interests) for c in codes]})
        return np.clip(self.model.predict(self._x(f)), 0, 100)


# ----------------------------------------------------------------------------------------
# 4) Hybrid recommender (rules + CF + SVD + sequences + interest + affinity + predicted grade)
# ----------------------------------------------------------------------------------------
DEFAULT_WEIGHTS = dict(seq=0.45, rules=0.20, user=0.15, item=0.05, svd=0.05,
                       interest=0.05, affinity=0.025, grade=0.025)
METHOD_COLUMN = {"hybrid": "hybrid", "rules": "rules", "user_cf": "user", "item_cf": "item",
                 "svd": "svd", "seq": "seq", "interest": "interest", "affinity": "affinity",
                 "grade": "grade", "popularity": "popularity", "random": "random"}


def _minmax(s: pd.Series):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0.0


class HybridRecommender:
    def __init__(self, catalog, rules, user_cf, item_cf, grade_model, popularity,
                 weights=None, seed=0, svd=None, sequences=None):
        self.catalog, self.rules, self.user_cf, self.item_cf = catalog, rules, user_cf, item_cf
        self.svd, self.sequences = svd, sequences
        self.grade_model, self.popularity = grade_model, popularity
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.rng = np.random.default_rng(seed)

    def components(self, profile: Profile, weights=None):
        """Score table for every eligible course (+ rule & sequence explanations)."""
        w = self.weights if weights is None else weights
        cands = self.catalog.eligible(profile)
        if not cands:
            return pd.DataFrame(), {}
        rule_scores, why = self.rules.score(profile_items(profile, self.catalog), set(cands))
        c = pd.DataFrame(index=cands)
        c["rules"] = pd.Series(rule_scores, dtype=float).reindex(cands, fill_value=0.0)
        c["user"] = self.user_cf.score(profile).reindex(cands, fill_value=0.0)
        c["item"] = self.item_cf.score(profile).reindex(cands, fill_value=0.0)
        c["svd"] = self.svd.score(profile).reindex(cands, fill_value=0.0) if self.svd is not None else 0.0
        if self.sequences is not None:
            seq_scores, seq_why = self.sequences.score(profile, set(cands))
            c["seq"] = pd.Series(seq_scores, dtype=float).reindex(cands, fill_value=0.0)
            self._last_seq_why = seq_why
        else:
            c["seq"] = 0.0
            self._last_seq_why = {}
        c["interest"] = [1.0 if self.catalog.track[x] in profile.interests else 0.0 for x in cands]
        passed_tracks = Counter(self.catalog.track[p] for p in profile.passed)
        n_passed = max(1, len(profile.passed))
        c["affinity"] = [passed_tracks.get(self.catalog.track[x], 0) / n_passed for x in cands]
        if self.grade_model is not None:
            c["pred_grade"] = self.grade_model.predict(profile, cands)
        else:
            c["pred_grade"] = PASS_GRADE
        c["grade"] = ((c.pred_grade - PASS_GRADE) / (100 - PASS_GRADE)).clip(0, 1)
        c["popularity"] = self.popularity.reindex(cands, fill_value=0.0)
        c["random"] = self.rng.random(len(c))
        c["hybrid"] = sum(w.get(k, 0.0) * _minmax(c[k])
                          for k in ("rules", "user", "item", "svd", "seq", "interest", "affinity", "grade"))
        return c, why

    @staticmethod
    def rank(comp, method="hybrid"):
        col = METHOD_COLUMN[method]
        return comp.assign(_s=comp[col]).sort_values(["_s", "popularity"], ascending=False)

    def recommend(self, profile: Profile, k=5, method="hybrid", weights=None):
        comp, why = self.components(profile, weights)
        if len(comp) == 0:
            return pd.DataFrame(columns=["rank", "course", "name", "track", "level", "score",
                                         "predicted_grade", "track_affinity", "why"])
        top = self.rank(comp, method).head(k)
        norm_user = _minmax(comp["user"])
        seq_why = getattr(self, "_last_seq_why", {})
        rows = []
        for i, (code, r) in enumerate(top.iterrows(), 1):
            reasons = []
            if code in why:
                ant, conf, lift = why[code]
                reasons.append("rule {%s} -> %s (confidence %.0f%%, lift %.1f)"
                               % (", ".join(sorted(ant)), code, conf * 100, lift))
            if code in seq_why:
                prev_c, cnt, conf, _ = seq_why[code]
                reasons.append("often follows %s in later terms (%.0f%%, n=%d)"
                               % (prev_c, conf * 100, cnt))
            if self.catalog.track[code] in profile.interests:
                reasons.append("matches your interest in %s" % self.catalog.track[code])
            if norm_user[code] >= 0.6:
                reasons.append("students with a similar record did well in it")
            if r.pred_grade >= 75:
                reasons.append("predicted grade %.0f from your prior grades & learning behaviour" % r.pred_grade)
            elif r.affinity >= 0.25:
                reasons.append("fits your completed courses in %s" % self.catalog.track[code])
            rows.append(dict(rank=i, course=code, name=self.catalog.name[code],
                             track=self.catalog.track[code], level=self.catalog.level[code],
                             score=round(float(r[METHOD_COLUMN[method]]), 3),
                             predicted_grade=round(float(r.pred_grade), 1),
                             track_affinity=round(float(r.affinity), 3),
                             why="; ".join(reasons) or "popular among eligible courses"))
        return pd.DataFrame(rows)


def fit_recommender(ds: Dataset, train_ids, algorithm="fpgrowth", weights=None, **rule_params):
    """Fit every component on the given students and return a HybridRecommender."""
    train_ids = list(train_ids)
    baskets = [profile_items(ds.profile(s), ds.catalog) for s in train_ids]
    rules = RuleRecommender(algorithm=algorithm, **rule_params).fit(baskets)
    matrix = build_matrix(ds, train_ids)
    return HybridRecommender(
        ds.catalog, rules, UserCF().fit(matrix), ItemCF().fit(matrix),
        GradeModel().fit(ds, train_ids), matrix.gt(0).mean(), weights,
        svd=SVDRecommender().fit(matrix),
        sequences=SequenceMiner().fit(ds, train_ids),
    )


# ----------------------------------------------------------------------------------------
# 5) Learning path
# ----------------------------------------------------------------------------------------
def plan_semesters(rec: HybridRecommender, profile: Profile, n_semesters=3, per_semester=4,
                   max_per_track=2):
    """Multi-term planner with prerequisite eligibility, sequential progression, and track balance."""
    rows, p = [], profile
    for _ in range(n_semesters):
        # Request a larger candidate pool so we can enforce track balance if other tracks exist
        pool = rec.recommend(p, k=max(per_semester * 3, 15))
        if pool.empty:
            break
        picked = []
        track_counts = Counter()
        for r in pool.itertuples():
            if len(picked) >= per_semester:
                break
            if max_per_track and track_counts[r.track] >= max_per_track:
                continue
            picked.append(r)
            track_counts[r.track] += 1
        # Backfill if strict track cap left fewer than per_semester courses
        if len(picked) < per_semester:
            picked_codes = {r.course for r in picked}
            for r in pool.itertuples():
                if len(picked) >= per_semester:
                    break
                if r.course not in picked_codes:
                    picked.append(r)
        for r in picked:
            rows.append(dict(semester=p.semester, course=r.course, name=r.name, track=r.track,
                             level=r.level, predicted_grade=r.predicted_grade, why=r.why))
        p = p.advance({r.course: int(round(r.predicted_grade)) for r in picked})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# 6) Offline evaluation
# ----------------------------------------------------------------------------------------
def evaluate(rec: HybridRecommender, ds: Dataset, test_ids,
             methods=("random", "popularity", "rules", "item_cf", "user_cf", "svd", "seq", "grade", "hybrid"),
             k=5):
    """Hide each test student's last semester and try to recover the *new* courses in it.
    Courses already attempted before the last semester are excluded from the truth."""
    acc = {m: [] for m in methods}
    for sid in test_ids:
        last = ds.last_semester(sid)
        hist = ds.profile(sid, upto=last - 1)
        truth = ds.courses_in_semester(sid, last) - hist.attempted
        if not truth:
            continue
        comp, _ = rec.components(hist)
        for m in methods:
            top = list(rec.rank(comp, m).index[:k])
            hits = [c in truth for c in top]
            dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hits) if h)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(len(truth), k)))
            acc[m].append((sum(hits) / len(top), sum(hits) / len(truth), float(any(hits)), dcg / idcg))
    out = pd.DataFrame({m: np.mean(v, axis=0) for m, v in acc.items()},
                       index=[f"precision@{k}", f"recall@{k}", f"hit_rate@{k}", f"ndcg@{k}"]).T
    return out