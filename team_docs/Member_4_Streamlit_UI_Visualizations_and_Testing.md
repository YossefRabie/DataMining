# Member 4 — Detailed Technical & Full Code Report (For TA)

**Role:** Streamlit Interface, Explanatory Visualizations, Testing & Reproducibility  
**Member Name / ID:** _[Enter Name / ID]_  
**Owned Files:** `app.py`, `tests/test_recsys.py`, `requirements.txt`, `.vscode/settings.json`, `build_notebook.py`, `Course_Recommendation_System.ipynb`

---

## 0. Summary, Execution Flow & Code Explanation
- **Summary:** Builds the interactive 6-tab Streamlit web app (`app.py`) with persistence, feedback, live model comparison, and 7 explanatory visualizations, plus automated unit/UI tests and notebook synchronization.
- **Execution Flow:**
  1. On startup, `load()` caches `Dataset` and `fit_recommender()` via `@st.cache_resource`.
  2. Sidebar builds a `Profile` from either **Existing student** (`ds.profile(sid, upto)`) or **New student** (track filter, text search, saved profile JSON, grade & behaviour inputs).
  3. Main area renders 6 tabs consuming `rec.recommend()`, `plan_semesters()`, `rec.sequences.path_to()`, `rec.rules.table()`, `compare_rule_miners()`, `evaluate()`, and `ds.enrollments`.
- **How the Code Works:**
  - `_load_saved_profiles()` / `_save_profile()` persist New Student profiles to `data/saved_profiles.json`.
  - `_record_feedback()` appends `Bookmark` clicks to `data/feedback.csv`.
  - `compare_rule_miners()` times `fpgrowth` vs `apriori` on identical thresholds.
  - `tab_viz` renders 7 Matplotlib charts (`st.pyplot(fig, width="stretch")`): Pie (track share), Bar (top 10 courses), Line (quarterly enrollments & mean grade), Histogram (recorded grades + `PASS_GRADE`/`STRONG_GRADE`), Box plot (grade spread by track), Scatter (attendance vs grade colored by `study_hours`), and Heatmap (cross-term track transition probabilities).
  - `tests/test_recsys.py` runs 7 `unittest` checks on a synthetic dataset; `build_notebook.py` embeds `recsys.py` and `app.py` into `Course_Recommendation_System.ipynb`.

---

## 1. Interactive Streamlit App (`app.py`)
`app.py` caches the dataset and trained `HybridRecommender` (`@st.cache_resource`) and exposes **6 tabs**: `Recommendations`, `Learning path`, `Association rules`, `Model evaluation`, `Project visuals`, and `Transcript`.

### Full Code: Persistence, Feedback & Apriori-vs-FP-Growth Benchmark (`app.py`)
```python
@st.cache_data(show_spinner="Benchmarking Apriori vs FP-Growth...")
def compare_rule_miners(min_support, min_confidence, min_lift):
    ds = Dataset(
        pd.read_csv("data/courses.csv", dtype={"code": str}),
        pd.read_csv("data/students.csv", dtype={"student_id": str}),
        pd.read_csv("data/enrollments.csv", dtype={"student_id": str, "course": str}),
    )
    baskets = [profile_items(ds.profile(s), ds.catalog) for s in ds.students.index]
    rows = []
    for alg in ("fpgrowth", "apriori"):
        t0 = time.perf_counter()
        rr = RuleRecommender(
            algorithm=alg,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
        ).fit(baskets)
        dt = time.perf_counter() - t0
        rows.append(
            dict(
                algorithm=alg,
                runtime_sec=round(dt, 3),
                frequent_itemsets=len(rr.itemsets),
                rules=len(rr.rules),
            )
        )
    return pd.DataFrame(rows)


def _load_saved_profiles():
    if PROFILES_PATH.exists():
        try:
            return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_profile(name, profile: Profile):
    data = _load_saved_profiles()
    data[name] = {
        "grades": profile.grades,
        "interests": list(profile.interests),
        "study_hours": float(profile.study_hours),
        "attendance": float(profile.attendance),
        "semester": int(profile.semester),
    }
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILES_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _record_feedback(sid, course, action):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [{"timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
          "student_id": str(sid or "new_student"),
          "course": str(course),
          "action": action}]
    )
    header = not FEEDBACK_PATH.exists()
    row.to_csv(FEEDBACK_PATH, mode="a", header=header, index=False)
```

---

## 2. 7-Chart Project Explanation Dashboard (`tab_viz` in `app.py`)
### Full Code (`tab_viz`)
```python
with tab_viz:
    st.subheader("Project explanation through data & model visuals")
    enr_v = ds.enrollments.copy()
    enr_v["track"] = enr_v["course"].map(cat.track)
    graded_v = enr_v[enr_v["grade_known"] == 1] if "grade_known" in enr_v.columns else enr_v

    row1_l, row1_r = st.columns(2)

    # 1. Pie chart: Enrollment share by discipline (top 6 + Other)
    with row1_l:
        st.markdown("**1. Enrollment Share by Discipline (Pie Chart)**")
        track_counts = enr_v["track"].value_counts()
        top_tracks = track_counts.head(6)
        pie_s = pd.concat([top_tracks, pd.Series({"Other": track_counts.iloc[6:].sum()})]) if len(track_counts) > 6 else top_tracks
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.pie(pie_s.values, labels=pie_s.index, autopct="%1.1f%%", startangle=140, textprops={"fontsize": 8})
        ax.set_title("Enrollments across Disciplines")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # 2. Bar chart: Top 10 most popular courses
    with row1_r:
        st.markdown("**2. Top 10 Most Enrolled Courses (Bar Chart)**")
        top10 = enr_v["course"].value_counts().head(10)[::-1]
        labels = [f"{c} ({cat.track.get(c, '')[:14]})" for c in top10.index]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.barh(labels, top10.values, color="#4C78A8")
        ax.set_xlabel("Viewed Enrollments")
        ax.set_title("Top 10 Courses (Popularity Baseline)")
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    row2_l, row2_r = st.columns(2)

    # 3. Line chart: Enrollments & Mean Recorded Grade over Quarters
    with row2_l:
        st.markdown("**3. Activity & Grade Trend Across Quarters (Line Chart)**")
        sem_counts = enr_v.groupby("semester").size().sort_index()
        sem_grade = graded_v.groupby("semester")["grade"].mean().reindex(sem_counts.index)
        fig, ax1 = plt.subplots(figsize=(5.5, 4.0))
        ax1.plot(sem_counts.index, sem_counts.values, marker="o", color="#4C78A8", label="Enrollments")
        ax1.set_xlabel("Quarter Index (1 = 2014 Q1)")
        ax1.set_ylabel("Enrollments", color="#4C78A8")
        ax2 = ax1.twinx()
        ax2.plot(sem_grade.index, sem_grade.values, marker="s", linestyle="--", color="#E45756", label="Mean Grade")
        ax2.set_ylabel("Mean Recorded Grade", color="#E45756")
        ax1.set_title("Temporal Trend Across Quarters")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # 4. Histogram: Recorded Grade Distribution
    with row2_r:
        st.markdown("**4. Recorded Grade Distribution (Histogram)**")
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        ax.hist(graded_v["grade"].dropna(), bins=20, color="#72B7B2", edgecolor="white")
        ax.axvline(PASS_GRADE, color="#E45756", linestyle="--", linewidth=1.5, label=f"Pass ({PASS_GRADE})")
        ax.axvline(STRONG_GRADE, color="#54A24B", linestyle="--", linewidth=1.5, label=f"Strong ({STRONG_GRADE})")
        ax.set_xlabel("Recorded Grade (0-100)")
        ax.set_ylabel("Enrollments")
        ax.set_title("Distribution of Recorded Grades (grade_known = 1)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    row3_l, row3_r = st.columns(2)

    # 5. Box plot: Recorded Grades by Top 6 Tracks
    with row3_l:
        st.markdown("**5. Grade Spread Across Top Disciplines (Box Plot)**")
        top6_tracks = graded_v["track"].value_counts().head(6).index.tolist()
        box_data = [graded_v.loc[graded_v["track"] == t, "grade"].dropna().values for t in top6_tracks]
        short_labels = [t[:14] + (".." if len(t) > 14 else "") for t in top6_tracks]
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        ax.boxplot(box_data, tick_labels=short_labels, patch_artist=True,
                   boxprops=dict(facecolor="#B279A2", alpha=0.6))
        ax.set_ylabel("Recorded Grade")
        ax.set_title("Grade Variance by Discipline")
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # 6. Scatter plot: Student Attendance vs Mean Recorded Grade
    with row3_r:
        st.markdown("**6. Attendance vs Mean Recorded Grade (Scatter Plot)**")
        stu_grade = graded_v.groupby("student_id")["grade"].mean()
        stu_df = ds.students.join(stu_grade.rename("mean_grade"), how="inner").dropna(subset=["attendance", "mean_grade"])
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        sc = ax.scatter(stu_df["attendance"], stu_df["mean_grade"],
                        c=stu_df["study_hours"].fillna(stu_df["study_hours"].median()),
                        cmap="viridis", alpha=0.55, s=18)
        fig.colorbar(sc, ax=ax, label="Study Hours / Week")
        ax.set_xlabel("Attendance / Activity Ratio")
        ax.set_ylabel("Mean Recorded Grade")
        ax.set_title("Learning Behaviour vs Academic Performance")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    # 7. Heatmap: Sequential Track-to-Track Transition Probabilities
    st.markdown("**7. Sequential Track-to-Track Transition Probabilities (Heatmap)**")
    top8_tracks = enr_v["track"].value_counts().head(8).index.tolist()
    trans_mat = pd.DataFrame(0.0, index=top8_tracks, columns=top8_tracks)
    for _, grp in enr_v.groupby("student_id"):
        by_sem = grp.groupby("semester")["track"].apply(set).sort_index()
        sems = list(by_sem.index)
        for idx_s in range(len(sems) - 1):
            for t_from in by_sem.iloc[idx_s]:
                if t_from not in trans_mat.index:
                    continue
                for t_to in by_sem.iloc[idx_s + 1]:
                    if t_to in trans_mat.columns:
                        trans_mat.loc[t_from, t_to] += 1.0
    prob_mat = trans_mat.div(trans_mat.sum(axis=1).replace(0, 1), axis=0)
    short_t = [t[:14] + (".." if len(t) > 14 else "") for t in top8_tracks]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    im = ax.imshow(prob_mat.values, cmap="YlGnBu", aspect="auto")
    fig.colorbar(im, ax=ax, label="P(Next Track | Current Track)")
    ax.set_xticks(range(len(short_t)))
    ax.set_xticklabels(short_t, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(short_t)))
    ax.set_yticklabels(short_t, fontsize=8)
    for i in range(len(short_t)):
        for j in range(len(short_t)):
            val = prob_mat.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if val > 0.45 else "black", fontsize=7)
    ax.set_xlabel("Next-Term Track")
    ax.set_ylabel("Current-Term Track")
    ax.set_title("Cross-Term Track Transition Matrix (Sequential Pattern Mining)")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
```

---

## 3. Automated Testing (`tests/test_recsys.py`)
7 `unittest.TestCase` tests (`test_split_list`, `test_profile_and_advance`, `test_catalog_prereqs_and_path`, `test_no_interest_leakage_in_upto`, `test_build_matrix_separates_ungraded`, `test_models_and_no_future_warning`, `test_fit_plan_and_evaluate`) all pass in `0.672s`, and `streamlit.testing.v1.AppTest` verifies `app.py` with **0 exceptions** across all **6 tabs**.
