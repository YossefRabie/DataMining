# Member 3 — Detailed Technical & Full Code Report (For TA)

**Role:** Sequential Pattern Mining, Grade Prediction, Hybrid Blending & Evaluation  
**Member Name / ID:** _[Enter Name / ID]_  
**Owned Files & Code:** Sections 2b, 3, 4, 5, 6 of `recsys.py` (`SequenceMiner`, `GradeModel`, `HybridRecommender`, `fit_recommender`, `plan_semesters`, `evaluate`) and `evaluate_canvas.py`

---

## 0. Summary, Execution Flow & Code Explanation
- **Summary:** Models temporal course-to-course progression (`SequenceMiner`), predicts expected grades from prior GPA and learning behaviour (`GradeModel`), blends all 8 signals into `HybridRecommender`, plans balanced multi-term schedules (`plan_semesters`), and runs 5-fold CV (`evaluate_canvas.py`).
- **Execution Flow:**
  1. `SequenceMiner.fit()` groups each training student's passed courses by `semester` and counts directed transitions $a \text{ (term } s_1\text{)} \to b \text{ (term } s_2 > s_1\text{)}$.
  2. `GradeModel.fit()` builds `grade_frame()` on `grade_known == 1` rows (with `prior_gpa` from earlier terms only) and fits a `GradientBoostingRegressor`.
  3. `fit_recommender()` trains all 6 model components and wires them into `HybridRecommender`.
  4. `evaluate()` / `evaluate_canvas.py` runs 5-fold CV holding out each test student's last quarter (`upto = last - 1`).
- **How the Code Works:**
  - `SequenceMiner.score()` scores each candidate by max `conf * log1p(cnt)` from `profile.passed`; `SequenceMiner.path_to()` traces backwards from `goal` through strongest unpassed precursors when `catalog.prereqs` is empty.
  - `GradeModel._x()` prepares `["prior_gpa", "study_hours", "attendance", "course_mean", "interest_match", "semester", "popularity"]` with train-median/mean imputation.
  - `HybridRecommender.components()` computes all component scores (using `pd.Series(rule_scores, dtype=float)` to avoid `FutureWarning`), normalizes each with `_minmax()`, and sums `w[k] * _minmax(c[k])` using `DEFAULT_WEIGHTS` (`seq=0.45, rules=0.20, user=0.15, item=0.05, svd=0.05, interest=0.05, affinity=0.025, grade=0.025`).
  - `plan_semesters()` pulls a candidate pool each term and enforces `max_per_track` diversity before calling `p.advance(...)`.

---

## 1. Sequential Pattern Mining (`SequenceMiner` in `recsys.py`)
Mines directed temporal transitions $A \text{ (term } s_1\text{)} \to B \text{ (term } s_2 > s_1\text{)}$ across each student's ordered quarters, scoring next-term candidates and inferring multi-step learning paths when explicit prerequisites are absent.

### Full Code (`SequenceMiner`)
```python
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
            preds.sort(key=lambda x: (catalog.track.get(x[0]) == catalog.track.get(cur),
                                      x[2] * math.log1p(x[1])), reverse=True)
            best_prev = preds[0][0]
            layers.append([best_prev])
            visited.add(best_prev)
            cur = best_prev
        layers.reverse()
        return layers
```

---

## 2. Grade & Behaviour Prediction (`GradeModel` in `recsys.py`)
Trained strictly on `grade_known == 1` rows with `prior_gpa` computed from earlier terms only (`cum_sum - sum`).

### Full Code (`_graded`, `grade_frame`, `GradeModel`)
```python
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
    agg["cum_sum"] = agg.groupby("student_id")["sum"].cumsum() - agg["sum"]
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
```

---

## 3. Hybrid Recommender, Planner & Evaluation (`recsys.py` + `evaluate_canvas.py`)
### Full Code (`HybridRecommender`, `fit_recommender`, `plan_semesters`, `evaluate`)
```python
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


def plan_semesters(rec: HybridRecommender, profile: Profile, n_semesters=3, per_semester=4,
                   max_per_track=2):
    rows, p = [], profile
    for _ in range(n_semesters):
        pool = rec.recommend(p, k=max(per_semester * 3, 15))
        if pool.empty:
            break
        picked, track_counts = [], Counter()
        for r in pool.itertuples():
            if len(picked) >= per_semester:
                break
            if max_per_track and track_counts[r.track] >= max_per_track:
                continue
            picked.append(r)
            track_counts[r.track] += 1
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


def evaluate(rec: HybridRecommender, ds: Dataset, test_ids,
             methods=("random", "popularity", "rules", "item_cf", "user_cf", "svd", "seq", "grade", "hybrid"),
             k=5):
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
```

---

## 4. Verification & 5-Fold CV Results (`python evaluate_canvas.py`)
| Method | Precision@5 | Recall@5 | HitRate@5 | NDCG@5 |
|---|---:|---:|---:|---:|
| `random` | 0.013 | 0.031 | 0.062 | 0.023 |
| `popularity` | 0.083 | 0.230 | 0.363 | 0.181 |
| `hybrid` | **0.120** | **0.339** | **0.480** | **0.287** |
| `seq` | **0.130** | **0.367** | **0.521** | **0.309** |
