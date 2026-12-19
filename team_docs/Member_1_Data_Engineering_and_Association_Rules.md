# Member 1 — Detailed Technical & Full Code Report (For TA)

**Role:** Data Engineering, Schema Design & Association Rule Mining  
**Member Name / ID:** _[Enter Name / ID]_  
**Owned Files:** `prepare_canvas.py`, `data/cleaning_log.csv`, and Sections 0–1 of `recsys.py` (`split_list`, `Profile`, `Catalog`, `Dataset`, `profile_items`, `mine_rules`, `RuleRecommender`)

---

## 0. Summary, Execution Flow & Code Explanation
- **Summary:** Converts the raw Canvas Network dataset into a clean 3-table schema, manages student/catalog state without future-term leakage, and mines course + interest + strength association rules using **Apriori** and **FP-Growth**.
- **Execution Flow:**
  1. `prepare_canvas.py` reads `CNPC_1401-1509_DI_v1_1_2016-03-01.csv` (**325,199** rows, **238** courses) → deduplicates by `nevents` → keeps courses with `>= 500` registrations (**185** courses) → keeps `viewed == 1` → keeps users with `>= 3` courses across `>= 2` quarters (**2,313** students, **10,112** enrollments, **3,994** with `grade_known=1`) → writes `data/courses.csv`, `data/students.csv`, `data/enrollments.csv`, `data/cleaning_log.csv`.
  2. `Dataset.profile(sid, upto)` slices enrollments to `semester <= upto`, builds a `Profile`, and computes `interests` strictly from that history slice (preventing future-term leakage in CV).
  3. `profile_items()` turns each `Profile` into a transaction basket (`passed` courses + `INT:<track>` + `STRONG:<track>`).
  4. `RuleRecommender.fit()` encodes baskets with `TransactionEncoder`, mines frequent itemsets (`fpgrowth` or `apriori`), extracts rules above `min_confidence` and `min_lift`, and keeps only course-predicting rules.
- **How the Code Works:**
  - `quarter_index(q)`: maps `"2014 Q1"`..`"2015 Q3"` to integer terms `1..7`.
  - `Profile`: frozen dataclass with `.passed` (`grade >= 50`), `.attempted`, `.ungraded` (`grade_known == 0`), and `.advance(new_grades)` to step forward one term.
  - `Catalog`: indexes `courses.csv`, computes `eligible(profile)` (unattempted + prerequisites passed), and `path_to(profile, goal)` (layered BFS over `prereqs`).
  - `RuleRecommender.score(items, candidates)`: checks which rule antecedents are subsets of `items` (`ant <= items`) and assigns each eligible consequent its highest `confidence * lift`, saving `(ant, conf, lift)` for explanations.

---

## 1. Data Cleaning & Cohort Construction (`prepare_canvas.py`)
The raw Canvas Network Person-Course dataset (`CNPC_1401-1509_DI_v1_1_2016-03-01.csv`) contains **325,199** rows across **238** courses. `prepare_canvas.py` cleans and transforms it into `data/courses.csv`, `data/students.csv`, `data/enrollments.csv`, and `data/cleaning_log.csv`:

- **Final Cohort:** **2,313 students**, **185 courses**, **10,112 viewed enrollments** (**3,994** with `grade_known=1`; remaining ungraded views carry sentinel `100` with `grade_known=0`).
- **Behaviour Proxies:** Survey `expected_hours_week` bands are mapped to numeric midpoints (`study_hours`), and `ndays_act / course_length` (clipped at `1.0`) gives `attendance`.

### Full Code (`prepare_canvas.py` core logic)
```python
def quarter_index(q):
    """'2014 Q1' -> 1, '2014 Q2' -> 2, ..., '2015 Q3' -> 7."""
    m = re.match(r"(\d{4}) Q([1-4])", str(q))
    return (int(m.group(1)) - 2014) * 4 + int(m.group(2)) if m else np.nan


def main():
    df = pd.read_csv(RAW, low_memory=False)
    log("1-raw", "raw person-course rows", len(df), "starting point")
    log("1-raw", "columns entirely missing / withheld artifacts (roles-like tokens)",
        int((df.isna().mean() > 0.99).sum()), "documented in profile; unused columns dropped by selection below")

    # 1) exact person-course duplicates: keep the most-engaged record
    before = len(df)
    df = (df.assign(_nev=df["nevents"].fillna(-1))
            .sort_values("_nev", ascending=False)
            .drop_duplicates(["userid_DI", "course_id_DI"], keep="first")
            .drop(columns="_nev"))
    log("2-dedupe", "duplicate user+course rows", before - len(df),
        "dropped (kept record with highest nevents)")

    # 2) catalog filter on registrations
    reg_counts = df.groupby("course_id_DI").size()
    keep_courses = set(reg_counts[reg_counts >= MIN_REGISTERED_PER_COURSE].index)
    log("3-catalog", f"courses with >= {MIN_REGISTERED_PER_COURSE} registrations",
        f"{len(keep_courses)} of {df.course_id_DI.nunique()}",
        "kept as recommendable catalog; long-tail courses dropped (no learnable signal)")

    # 3) history = viewed courses only (viewed = >1 interaction, per documentation)
    viewed = df[(df.viewed == 1) & (df.course_id_DI.isin(keep_courses))].copy()
    log("4-cohort", "viewed enrollments in kept courses", len(viewed),
        "registered-but-never-viewed rows excluded from enrollment history")

    # 4) user cohort: >=3 viewed courses across >=2 course-start quarters
    per_user = viewed.groupby("userid_DI").agg(n_viewed=("course_id_DI", "size"),
                                               n_quarters=("course_start", "nunique"))
    cohort_users = sorted(per_user[(per_user.n_viewed >= MIN_VIEWED_PER_USER) &
                                   (per_user.n_quarters >= MIN_QUARTERS_PER_USER)].index)
    log("4-cohort", "users with >=3 viewed courses spanning >=2 quarters", len(cohort_users),
        f"kept (of {df.userid_DI.nunique()} raw users); single-course users cannot support next-course prediction")

    ev = viewed[viewed.userid_DI.isin(cohort_users)].copy()
    grade_num = pd.to_numeric(ev["grade"], errors="coerce")
    ev["grade_known"] = grade_num.notna().astype(int)
    ev["grade_out"] = np.where(ev.grade_known == 1, np.clip(np.round(grade_num * 100), 0, 100), 100).astype(int)
    ev["semester"] = ev["course_start"].map(quarter_index).astype(int)

    id_of = {u: f"S{i:04d}" for i, u in enumerate(sorted(cohort_users), 1)}
    ev["student_id"] = ev.userid_DI.map(id_of)

    disc = ev.groupby("course_id_DI")["discipline"].first()
    courses = pd.DataFrame({
        "code": [str(c) for c in sorted(keep_courses, key=str)],
        "name": [f"{disc.get(c, 'Unknown discipline')} course {c}" for c in sorted(keep_courses, key=str)],
        "track": [disc.get(c, "Unknown") for c in sorted(keep_courses, key=str)],
        "level": 1,
        "prereqs": "",
    })
    used = set(ev.course_id_DI.astype(str))
    courses = courses[courses.code.isin(used)].reset_index(drop=True)

    students = []
    for user, g in ev.groupby("userid_DI"):
        top2 = [t for t, _ in Counter(g.discipline).most_common(2)]
        survey = g["expected_hours_week"].dropna()
        survey = survey[survey.isin(EXPECTED_HOURS)]
        study_hours = round(float(survey.map(EXPECTED_HOURS).median()), 1) if len(survey) else ""
        ratio = (g["ndays_act"] / g["course_length"]).clip(upper=1)
        attendance = round(float(ratio.mean()), 3) if ratio.notna().any() else ""
        students.append(dict(student_id=id_of[user], interests=";".join(sorted(top2)),
                             study_hours=study_hours, attendance=attendance))
    students = pd.DataFrame(students).sort_values("student_id").reset_index(drop=True)
    enrollments = (ev[["student_id", "course_id_DI", "semester", "grade_out", "grade_known"]]
                   .rename(columns={"course_id_DI": "course", "grade_out": "grade"})
                   .sort_values(["student_id", "semester", "course"]).reset_index(drop=True))
    enrollments["course"] = enrollments["course"].astype(str)
```

---

## 2. Core Data Abstractions & Zero-Leakage Profiles (`recsys.py`)
`Dataset.profile(sid, upto=...)` computes `interests` strictly from `h = g[g.semester <= upto]` so future-term disciplines never leak into offline cross-validation, and populates `ungraded` (`grade_known == 0`).

### Full Code (`split_list`, `Profile`, `Catalog`, `Dataset`, `profile_items`)
```python
PASS_GRADE = 50
STRONG_GRADE = 80
TAGS = ("INT:", "STRONG:")


def split_list(x):
    """'A;B' -> ['A', 'B'] (empty / NaN -> [])."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return [p for p in str(x).split(";") if p]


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
        """Courses the student has not attempted and whose prerequisites are all passed."""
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
```

---

## 3. Association Rule Mining (`recsys.py`)
### Full Code (`mine_rules` & `RuleRecommender`)
```python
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
```

---

## 4. Verification & Results
- **5-Fold CV (`fpgrowth`, `min_support=0.01`):** `Precision@5 = 0.089`, `Recall@5 = 0.251`, `HitRate@5 = 0.390`, `NDCG@5 = 0.203`.
- **Unit Tests (`tests/test_recsys.py`):** `test_split_list`, `test_profile_and_advance`, `test_catalog_prereqs_and_path`, `test_no_interest_leakage_in_upto` all pass.
- **Run Commands:** `python prepare_canvas.py` and `python -m unittest discover -s tests -v`.
