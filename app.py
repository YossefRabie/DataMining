import numpy as np
import pandas as pd
import streamlit as st

from recsys import (Dataset, Profile, fit_recommender, plan_semesters, DEFAULT_WEIGHTS, PASS_GRADE)

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")

@st.cache_resource(show_spinner="Training the models...")
def load(algorithm, min_support, min_confidence, min_lift):
    # Canvas Network data: recorded grades (grade_known=1) + behaviour proxies in students.csv.
    ds = Dataset(pd.read_csv("data/courses.csv", dtype={"code": str}),
                 pd.read_csv("data/students.csv", dtype={"student_id": str}),
                 pd.read_csv("data/enrollments.csv", dtype={"student_id": str, "course": str}))
    rec = fit_recommender(ds, ds.students.index, algorithm=algorithm, min_support=min_support,
                          min_confidence=min_confidence, min_lift=min_lift)
    return ds, rec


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
    weights = {k: st.slider(k, 0.0, 1.0, float(v), 0.05) for k, v in DEFAULT_WEIGHTS.items()}
k = st.sidebar.slider("Number of recommendations", 3, 10, 5)

mode = st.sidebar.radio("Student", ["Existing student", "New student"])
interests_all = sorted(set(cat.track.values()))

if mode == "Existing student":
    sid = st.sidebar.selectbox("Student ID", list(ds.students.index))
    last = ds.last_semester(sid)
    upto = st.sidebar.slider("History up to term (quarter index)", 1, last, last)
    profile = ds.profile(sid, upto=upto)
else:
    picked = st.sidebar.multiselect("Completed courses", cat.codes, format_func=lambda c: f"{c} - {cat.name[c]}")
    grades = {c: st.sidebar.number_input(f"Grade in {c}", 0, 100, 80, key=f"g_{c}") for c in picked}
    interests = st.sidebar.multiselect("Interests (disciplines)", interests_all)
    hours = st.sidebar.slider("Expected study hours / week", 0.0, 10.0, 3.0)
    attendance = st.sidebar.slider("Attendance / activity ratio", 0.0, 1.0, 0.2, 0.01)
    semester = st.sidebar.number_input("Upcoming term index (1 = 2014 Q1)", 1, 12, 4)
    prior_gpa = float(np.mean(list(grades.values()))) if grades else float("nan")
    profile = Profile(grades=grades, interests=tuple(interests), study_hours=hours,
                      attendance=attendance, prior_gpa=prior_gpa, semester=int(semester))

# ---------------------------------------------------------------- main
st.title("Course recommendation & learning path")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Next term index", profile.semester)
c2.metric("Courses passed (grade ≥ 50)", len(profile.passed))
c3.metric("Prior recorded GPA", "-" if pd.isna(profile.prior_gpa) else f"{profile.prior_gpa:.0f}")
c4.metric("Interests", ", ".join(profile.interests) or "-")

tab_rec, tab_plan, tab_rules, tab_hist = st.tabs(["Recommendations", "Learning path", "Association rules", "Transcript"])

with tab_rec:
    recs = rec.recommend(profile, k=k, weights=weights)
    if recs.empty:
        st.info("No eligible courses left for this profile.")
    else:
        for r in recs.itertuples():
            with st.container(border=True):
                a, b = st.columns([4, 1])
                a.markdown(f"**{r.rank}. {r.course} - {r.name}**  \n{r.track}")
                a.caption(r.why)
                b.metric("Predicted grade", f"{r.predicted_grade:.0f}")
        comp, _ = rec.components(profile, weights)
        parts = comp.loc[recs.course, ["rules", "user", "item", "interest", "affinity", "grade"]]
        norm = (parts - comp[parts.columns].min()) / (comp[parts.columns].max() - comp[parts.columns].min()).replace(0, 1)
        st.subheader("Score breakdown (normalised)")
        st.bar_chart((norm * pd.Series(weights)).fillna(0))

with tab_plan:
    n_sem = st.slider("Terms to plan", 1, 4, 3)
    per = st.slider("Courses per term", 3, 6, 4)
    plan = plan_semesters(rec, profile, n_sem, per)
    if plan.empty:
        st.info("Nothing left to plan.")
    else:
        st.dataframe(plan, hide_index=True)
    st.subheader("Path to a goal course")
    popular = ds.enrollments.course.value_counts()
    default_goal = popular.index[0] if len(popular) else cat.codes[0]
    goal = st.selectbox("Goal", cat.codes, index=cat.codes.index(default_goal), format_func=lambda c: f"{c} - {cat.name[c]}")
    if goal in profile.passed:
        st.success("Already passed.")
    else:
        for i, layer in enumerate(cat.path_to(profile, goal), 1):
            st.write(f"Step {i}: " + ", ".join(f"{c} ({cat.name[c]})" for c in layer))

with tab_rules:
    t = rec.rules.table()
    st.caption(f"{len(rec.rules.itemsets)} frequent itemsets, {len(t)} rules ({algo})")
    only_courses = st.checkbox("Only rules predicting a course", True)
    if only_courses and not t.empty:
        t = t[~t.consequents.str.contains("INT:|STRONG:")]
    st.dataframe(t.round(3) if not t.empty else t, hide_index=True)

with tab_hist:
    if profile.grades:
        h = pd.DataFrame([(c, cat.name[c], cat.track[c], g, "passed" if g >= PASS_GRADE else "attempted")
                          for c, g in sorted(profile.grades.items())],
                         columns=["course", "name", "track", "grade", "status"])
        st.dataframe(h, hide_index=True)
    else:
        st.info("No courses yet.")