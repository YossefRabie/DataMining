import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from recsys import (
    DEFAULT_WEIGHTS,
    PASS_GRADE,
    STRONG_GRADE,
    Dataset,
    Profile,
    RuleRecommender,
    evaluate,
    fit_recommender,
    plan_semesters,
    profile_items,
)

PROFILES_PATH = Path("data/saved_profiles.json")
FEEDBACK_PATH = Path("data/feedback.csv")

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Training the models...")
def load(algorithm, min_support, min_confidence, min_lift):
    # Canvas Network data: recorded grades (grade_known=1) + behaviour proxies in students.csv.
    ds = Dataset(
        pd.read_csv("data/courses.csv", dtype={"code": str}),
        pd.read_csv("data/students.csv", dtype={"student_id": str}),
        pd.read_csv("data/enrollments.csv", dtype={"student_id": str, "course": str}),
    )
    rec = fit_recommender(
        ds,
        ds.students.index,
        algorithm=algorithm,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )
    return ds, rec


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


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 Course Recommender")
algo = st.sidebar.radio("Rule mining algorithm", ["fpgrowth", "apriori"])
with st.sidebar.expander("Rule thresholds"):
    min_support = st.sidebar.slider("min support", 0.005, 0.40, 0.02, 0.005)
    min_conf = st.sidebar.slider("min confidence", 0.3, 0.95, 0.50, 0.05)
    min_lift = st.sidebar.slider("min lift", 1.0, 3.0, 1.1, 0.1)
ds, rec = load(algo, min_support, min_conf, min_lift)
cat = ds.catalog

with st.sidebar.expander("Hybrid weights"):
    weights = {k: st.slider(k, 0.0, 1.0, float(v), 0.025) for k, v in DEFAULT_WEIGHTS.items()}
k = st.sidebar.slider("Number of recommendations", 3, 10, 5)

mode = st.sidebar.radio("Student", ["Existing student", "New student"])
interests_all = sorted(set(cat.track.values()))

if mode == "Existing student":
    sid = st.sidebar.selectbox("Student ID", list(ds.students.index))
    last = ds.last_semester(sid)
    upto = st.sidebar.slider("History up to term (quarter index)", 1, last, last)
    profile = ds.profile(sid, upto=upto)
else:
    saved = _load_saved_profiles()
    preset = st.sidebar.selectbox("Load saved profile", ["(New blank profile)"] + sorted(saved.keys()))
    preset_data = saved.get(preset, {})

    track_filter = st.sidebar.multiselect("Filter courses by track", interests_all, default=interests_all)
    search_q = st.sidebar.text_input("Search courses (code or name)", "").strip().lower()
    filtered_codes = [
        c for c in cat.codes
        if cat.track[c] in track_filter
        and (not search_q or search_q in c.lower() or search_q in cat.name[c].lower())
    ]
    default_picked = [c for c in preset_data.get("grades", {}) if c in cat.codes]
    options = sorted(set(filtered_codes) | set(default_picked), key=cat.codes.index)
    picked = st.sidebar.multiselect(
        "Completed courses",
        options,
        default=default_picked,
        format_func=lambda c: f"{c} - {cat.name[c]} ({cat.track[c]})",
    )
    grades = {
        c: st.sidebar.number_input(
            f"Grade in {c}", 0, 100, int(preset_data.get("grades", {}).get(c, 80)), key=f"g_{c}"
        )
        for c in picked
    }
    interests = st.sidebar.multiselect(
        "Interests (disciplines)",
        interests_all,
        default=[i for i in preset_data.get("interests", []) if i in interests_all],
    )
    hours = st.sidebar.slider("Expected study hours / week", 0.0, 10.0, float(preset_data.get("study_hours", 3.0)))
    attendance = st.sidebar.slider(
        "Attendance / activity ratio", 0.0, 1.0, float(preset_data.get("attendance", 0.2)), 0.01
    )
    semester = st.sidebar.number_input(
        "Upcoming term index (1 = 2014 Q1)", 1, 12, int(preset_data.get("semester", 4))
    )
    prior_gpa = float(np.mean(list(grades.values()))) if grades else float("nan")
    profile = Profile(
        grades=grades,
        interests=tuple(interests),
        study_hours=hours,
        attendance=attendance,
        prior_gpa=prior_gpa,
        semester=int(semester),
    )
    with st.sidebar.expander("Save this profile"):
        save_name = st.text_input("Profile name", value="My Profile")
        if st.button("Save profile"):
            if save_name.strip():
                _save_profile(save_name.strip(), profile)
                st.success(f"Saved '{save_name.strip()}'!")

# ---------------------------------------------------------------- main
st.title("Course recommendation & learning path")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Next term index", profile.semester)
c2.metric("Courses passed (grade ≥ 50)", len(profile.passed))
c3.metric("Prior recorded GPA", "-" if pd.isna(profile.prior_gpa) else f"{profile.prior_gpa:.0f}")
c4.metric("Interests", ", ".join(profile.interests) or "-")

tab_rec, tab_plan, tab_rules, tab_eval, tab_viz, tab_hist = st.tabs(
    ["Recommendations", "Learning path", "Association rules", "Model evaluation", "Project visuals", "Transcript"]
)

with tab_rec:
    recs = rec.recommend(profile, k=k, weights=weights)
    if recs.empty:
        st.info("No eligible courses left for this profile.")
    else:
        for r in recs.itertuples():
            with st.container(border=True):
                a, b, c_btn = st.columns([4, 1, 1])
                a.markdown(f"**{r.rank}. {r.course} - {r.name}**  \n{r.track}")
                a.caption(r.why)
                b.metric("Predicted grade", f"{r.predicted_grade:.0f}")
                if c_btn.button("Bookmark", key=f"bm_{r.course}_{profile.student_id}"):
                    _record_feedback(profile.student_id, r.course, "bookmark")
                    st.toast(f"Saved feedback for {r.course}")
        comp, _ = rec.components(profile, weights)
        score_cols = [col for col in DEFAULT_WEIGHTS if col in comp.columns]
        parts = comp.loc[recs.course, score_cols]
        denom = (comp[score_cols].max() - comp[score_cols].min()).replace(0, 1)
        norm = (parts - comp[score_cols].min()) / denom
        st.subheader("Score breakdown (normalised × weight)")
        st.bar_chart((norm * pd.Series({col: weights.get(col, 0.0) for col in score_cols})).fillna(0))

with tab_plan:
    col_p1, col_p2, col_p3 = st.columns(3)
    n_sem = col_p1.slider("Terms to plan", 1, 4, 3)
    per = col_p2.slider("Courses per term", 3, 6, 4)
    max_track = col_p3.slider("Max courses per track / term", 1, 6, 2)
    plan = plan_semesters(rec, profile, n_sem, per, max_per_track=max_track)
    if plan.empty:
        st.info("Nothing left to plan.")
    else:
        st.dataframe(plan, hide_index=True)

    st.subheader("Path to a goal course")
    popular = ds.enrollments.course.value_counts()
    default_goal = popular.index[0] if len(popular) else cat.codes[0]
    goal = st.selectbox(
        "Goal", cat.codes, index=cat.codes.index(default_goal), format_func=lambda c: f"{c} - {cat.name[c]}"
    )
    if goal in profile.passed:
        st.success("Already passed.")
    else:
        has_prereqs = bool(cat.prereqs.get(goal))
        layers = (
            cat.path_to(profile, goal)
            if has_prereqs
            else rec.sequences.path_to(profile, goal, cat)
        )
        if not has_prereqs:
            st.caption("Inferred from sequential student transitions across terms (no explicit prerequisites in Canvas data).")
        for i, layer in enumerate(layers, 1):
            st.write(f"Step {i}: " + ", ".join(f"{c} ({cat.name[c]})" for c in layer))

with tab_rules:
    t = rec.rules.table()
    st.caption(f"{len(rec.rules.itemsets)} frequent itemsets, {len(t)} rules ({algo})")
    only_courses = st.checkbox("Only rules predicting a course", True)
    if only_courses and not t.empty:
        t = t[~t.consequents.str.contains("INT:|STRONG:")]
    st.dataframe(t.round(3) if not t.empty else t, hide_index=True)

with tab_eval:
    st.subheader("Apriori vs FP-Growth comparison")
    cmp_df = compare_rule_miners(min_support, min_conf, min_lift)
    st.dataframe(cmp_df, hide_index=True)

    st.subheader("Last-term holdout evaluation (sampled cohort)")
    n_eval = st.slider("Evaluation sample size (students)", 50, 500, 150, 50)
    if st.button("Run evaluation"):
        rng = np.random.default_rng(42)
        all_ids = np.array(list(ds.students.index))
        sample_ids = rng.choice(all_ids, size=min(n_eval, len(all_ids)), replace=False)
        with st.spinner("Evaluating models..."):
            eval_df = evaluate(rec, ds, sample_ids, k=k).round(3)
        st.dataframe(eval_df)
        st.bar_chart(eval_df[[f"ndcg@{k}", f"hit_rate@{k}"]])

with tab_viz:
    st.subheader("Project explanation through data & model visuals")
    st.caption(
        "Visual overview of the Canvas Network cohort (2,313 students × 185 courses × 10,112 viewed enrollments) "
        "and how its structure drives Association Rules, Collaborative Filtering, Grade Prediction, and Sequential Mining."
    )

    enr_v = ds.enrollments.copy()
    enr_v["track"] = enr_v["course"].map(cat.track)
    graded_v = enr_v[enr_v["grade_known"] == 1] if "grade_known" in enr_v.columns else enr_v

    row1_l, row1_r = st.columns(2)

    # 1. Pie chart: Enrollment share by discipline (top 6 + Other)
    with row1_l:
        st.markdown("**1. Enrollment Share by Discipline (Pie Chart)**")
        track_counts = enr_v["track"].value_counts()
        top_tracks = track_counts.head(6)
        if len(track_counts) > 6:
            pie_s = pd.concat([top_tracks, pd.Series({"Other": track_counts.iloc[6:].sum()})])
        else:
            pie_s = top_tracks
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.pie(pie_s.values, labels=pie_s.index, autopct="%1.1f%%", startangle=140, textprops={"fontsize": 8})
        ax.set_title("Enrollments across Disciplines")
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption("Explains which tracks dominate student histories and form `INT:` / `STRONG:` rule tags.")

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
        st.caption("Explains why popularity is a strong baseline and which hub courses anchor association rules.")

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
        st.caption("Shows multi-quarter progression used for last-term CV holdout and sequential transition mining.")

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
        st.caption("Separates real recorded grades from ungraded completion sentinels (weighted 0.5 in CF).")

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
        st.caption("Highlights grade variance across tracks, explaining why GradeModel alone has high RMSE.")

    # 6. Scatter plot: Student Attendance vs Mean Recorded Grade
    with row3_r:
        st.markdown("**6. Attendance vs Mean Recorded Grade (Scatter Plot)**")
        stu_grade = graded_v.groupby("student_id")["grade"].mean()
        stu_df = ds.students.join(stu_grade.rename("mean_grade"), how="inner").dropna(subset=["attendance", "mean_grade"])
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        sc = ax.scatter(
            stu_df["attendance"],
            stu_df["mean_grade"],
            c=stu_df["study_hours"].fillna(stu_df["study_hours"].median()),
            cmap="viridis",
            alpha=0.55,
            s=18,
        )
        fig.colorbar(sc, ax=ax, label="Study Hours / Week")
        ax.set_xlabel("Attendance / Activity Ratio")
        ax.set_ylabel("Mean Recorded Grade")
        ax.set_title("Learning Behaviour vs Academic Performance")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption("Visualizes the behaviour signals (`attendance`, `study_hours`) used by `GradeModel`.")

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
    row_sums = trans_mat.sum(axis=1).replace(0, 1)
    prob_mat = trans_mat.div(row_sums, axis=0)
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
    st.caption("Explains how `SequenceMiner` learns within-track specialization (diagonal) and cross-track pathways (off-diagonal).")

with tab_hist:
    if profile.grades:
        h = pd.DataFrame(
            [
                (c, cat.name[c], cat.track[c], g, "passed" if g >= PASS_GRADE else "attempted")
                for c, g in sorted(profile.grades.items())
            ],
            columns=["course", "name", "track", "grade", "status"],
        )
        st.dataframe(h, hide_index=True)
    else:
        st.info("No courses yet.")
