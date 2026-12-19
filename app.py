import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from recsys import (
    DEFAULT_WEIGHTS,
    PASS_GRADE,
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

tab_rec, tab_plan, tab_rules, tab_eval, tab_hist = st.tabs(
    ["Recommendations", "Learning path", "Association rules", "Model evaluation", "Transcript"]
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
