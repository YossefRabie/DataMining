# Member 2 — Detailed Technical & Full Code Report (For TA)

**Role:** Collaborative Filtering & Latent Factor Modeling  
**Member Name / ID:** _[Enter Name / ID]_  
**Owned Code:** Section 2 of `recsys.py` (`build_matrix`, `_profile_vector`, `UserCF`, `ItemCF`, `SVDRecommender`)

---

## 0. Summary, Execution Flow & Code Explanation
- **Summary:** Builds the student × course interaction matrix (separating real grades from ungraded views) and implements three collaborative models: **UserCF**, **ItemCF**, and **SVDRecommender**.
- **Execution Flow:**
  1. `build_matrix(ds, student_ids, ungraded_weight=0.5)` pivots passed enrollments into a `students × courses` matrix where `grade_known == 1` is `grade / 100.0` and `grade_known == 0` is `0.5`.
  2. `_profile_vector(profile, codes)` converts any target `Profile` into the exact same vector format.
  3. `UserCF`, `ItemCF`, and `SVDRecommender` each `.fit(matrix)` during training and `.score(profile)` at inference time to return a score series over all 185 courses.
- **How the Code Works:**
  - `UserCF(k=25, beta=5.0)`: computes cosine similarity between `v` and `self.values`, multiplies by significance weight `min(common, beta) / beta` (via `self._bin @ (v > 0)`), excludes `profile.student_id`, and returns `w @ self.values[top] / w.sum()` for the top `k` neighbours.
  - `ItemCF(k=15, beta=5.0)`: mean-centers each student's non-zero entries (`centered`), blends `0.7 * sim_raw + 0.3 * max(sim_adj, 0)`, applies significance weighting `min(co_counts, beta) / beta`, keeps top `k` neighbours per item, and scores by `(sim @ v) / (sim @ active) * min(sim @ active, 1.0)` (active-neighbour normalization).
  - `SVDRecommender(n_components=32)`: fits `TruncatedSVD` on `matrix.values` and scores by projecting and reconstructing: `(v @ components_.T) @ components_`.

---

## 1. Interaction Matrix & Ungraded Weighting (`recsys.py`)
In Canvas Network data, `grade_known == 1` indicates a real recorded grade (`0–100`), whereas `grade_known == 0` indicates a viewed-but-ungraded course carrying a `100` completion sentinel. `build_matrix()` separates them (`grade / 100.0` vs `ungraded_weight=0.5`), and `_profile_vector()` applies the exact same mapping to any query `Profile`.

### Full Code (`build_matrix` & `_profile_vector`)
```python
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


def _profile_vector(profile: Profile, codes, ungraded_weight=0.5):
    """Map a student profile onto the ordered course vector."""
    passed = profile.passed
    return np.array([
        ungraded_weight if c in profile.ungraded else (profile.grades[c] / 100.0)
        if c in passed else 0.0
        for c in codes
    ])
```

---

## 2. User-Based Collaborative Filtering (`UserCF`)
`UserCF` finds the top `k = 25` most similar training students using cosine similarity multiplied by **significance weighting** (`min(common, beta) / beta`, `beta = 5.0`), preventing 1-course overlaps from getting similarity `1.0`.

### Full Code (`UserCF`)
```python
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
```

---

## 3. Item-Based Collaborative Filtering (`ItemCF`)
Upgraded `ItemCF` with:
1. **Blended Cosine + Adjusted Cosine** (`0.7 * sim_raw + 0.3 * max(sim_adj, 0)`), centering each student's non-zero entries around their mean.
2. **Significance Weighting** (`min(co_counts, beta) / beta`, `beta = 5.0`).
3. **Active-Neighbour Normalization** (`denom = self.sim @ active`) weighted by evidence strength `min(denom, 1.0)`.

### Full Code (`ItemCF`)
```python
class ItemCF:
    """Item-based CF with significance weighting & active-neighbour normalization."""

    def __init__(self, k=15, beta=5.0):
        self.k = k
        self.beta = beta

    def fit(self, matrix: pd.DataFrame):
        self.codes = list(matrix.columns)
        vals = matrix.values
        mask = vals > 0
        row_counts = mask.sum(axis=1, keepdims=True)
        row_means = np.divide(vals.sum(axis=1, keepdims=True), row_counts,
                              out=np.zeros_like(row_counts, dtype=float), where=row_counts > 0)
        centered = np.where(mask, vals - row_means, 0.0)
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
        scores = np.divide(num, denom + 1e-9, out=np.zeros_like(num), where=denom > 0)
        return pd.Series(scores * np.minimum(denom, 1.0), index=self.codes)
```

---

## 4. Latent Factor Model (`SVDRecommender`)
Projects the student's vector into a `32`-dimensional latent space using `sklearn.decomposition.TruncatedSVD` and reconstructs predicted course affinities.

### Full Code (`SVDRecommender`)
```python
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
```

---

## 5. Verification & Results
- **5-Fold CV (`k = 5`):**
  - `ItemCF`: improved from `0.117` to **`0.176` NDCG@5** (`HitRate@5 = 0.336`).
  - `UserCF`: improved from `0.215` to **`0.221` NDCG@5** (`HitRate@5 = 0.399`).
  - `SVDRecommender`: **`0.147` NDCG@5** (`HitRate@5 = 0.278`).
- **Unit Tests (`tests/test_recsys.py`):** `test_build_matrix_separates_ungraded` and `test_models_and_no_future_warning`.
