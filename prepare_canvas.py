"""Prepare the Canvas Network Person-Course dataset into the project's 3-table schema.

Raw file (data/raw/canvas/, DOI 10.7910/DVN/1XORAL):
    CNPC_1401-1509_DI_v1_1_2016-03-01.csv  one row per person-course (325,199 rows, 238 courses)

Outputs (same schema as before, plus one extra column the grade model needs):
    data/courses.csv     code, name, track, level, prereqs
    data/students.csv    student_id, interests, study_hours, attendance
    data/enrollments.csv student_id, course, semester, grade, grade_known
    data/cleaning_log.csv  every cleaning decision with its row count

Modelling cohort (documented in the log):
  * items   = courses with >= 500 registrations (187 of 238)
  * history = courses the student *viewed* (>1 interaction, per the dataset documentation)
  * users   = >= 3 viewed courses spanning >= 2 distinct course-start quarters
  * semester = calendar quarter index of course_start (2014 Q1 = 1 ... 2015 Q3 = 7)
  * grade   = round(grade * 100) where recorded (grade_known=1); viewed-but-ungraded
              courses get the 100 completion sentinel with grade_known=0

Run:  python prepare_canvas.py
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/canvas/CNPC_1401-1509_DI_v1_1_2016-03-01.csv")
OUT = Path("data")
LOG = []

MIN_REGISTERED_PER_COURSE = 500
MIN_VIEWED_PER_USER = 3
MIN_QUARTERS_PER_USER = 2

EXPECTED_HOURS = {  # survey band -> midpoint hours/week (behaviour proxy, only where answered)
    "Less than 1 hour": 0.5, "Between 1 and 2 hours": 1.5, "Between 2 and 4 hours": 3.0,
    "Between 4 and 6 hours": 5.0, "Between 6 and 8 hours": 7.0, "More than 8 hours per week": 10.0,
}


def log(step, issue, count, action):
    LOG.append(dict(step=step, issue=issue, count=count, action=action))
    print(f"[{step}] {issue}: {count} -> {action}")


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
    log("5-grades", "viewed enrollments with a recorded grade (grade_known=1)",
        f"{int(ev.grade_known.sum())} of {len(ev)}",
        "grade present only where course has sufficient scored activities; "
        "ungraded viewed courses keep completion sentinel 100 with grade_known=0")
    ev["grade_out"] = np.where(ev.grade_known == 1, np.clip(np.round(grade_num * 100), 0, 100), 100).astype(int)
    ev["semester"] = ev["course_start"].map(quarter_index).astype(int)
    log("5-grades", "grade values above 1.0 in source (clipped)", int((grade_num > 1).sum()),
        "clipped to 100 after scaling")

    # anonymize users (sorted order only; no mapping is written out)
    id_of = {u: f"S{i:04d}" for i, u in enumerate(sorted(cohort_users), 1)}
    ev["student_id"] = ev.userid_DI.map(id_of)

    # 5) courses table: de-identified ids have no names; discipline is the track
    disc = ev.groupby("course_id_DI")["discipline"].first()
    courses = pd.DataFrame({
        "code": [str(c) for c in sorted(keep_courses, key=str)],
        "name": [f"{disc.get(c, 'Unknown discipline')} course {c}" for c in sorted(keep_courses, key=str)],
        "track": [disc.get(c, "Unknown") for c in sorted(keep_courses, key=str)],
        "level": 1,
        "prereqs": "",
    })
    # keep only catalog courses that survive in the cohort enrollments
    used = set(ev.course_id_DI.astype(str))
    courses = courses[courses.code.isin(used)].reset_index(drop=True)
    log("6-catalog", "catalog courses appearing in cohort enrollments", len(courses),
        "written to data/courses.csv (names are discipline + de-identified id; source provides no titles)")

    # 6) students table: interests = top-2 disciplines; behaviour proxies from activity + survey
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
    log("7-students", "users with survey expected-hours answered", int((students.study_hours != "").sum()),
        "study_hours = survey midpoint where answered, else blank (model imputes train median); "
        "attendance = mean(days-active / course length, capped at 1) over viewed courses")

    enrollments = (ev[["student_id", "course_id_DI", "semester", "grade_out", "grade_known"]]
                   .rename(columns={"course_id_DI": "course", "grade_out": "grade"})
                   .sort_values(["student_id", "semester", "course"]).reset_index(drop=True))
    enrollments["course"] = enrollments["course"].astype(str)
    log("8-output", "final students / courses / enrollments",
        f"{len(students)} / {len(courses)} / {len(enrollments)}",
        "written to data/*.csv; grade_known flags recorded-grade rows for the grade model")

    courses.to_csv(OUT / "courses.csv", index=False)
    students.to_csv(OUT / "students.csv", index=False)
    enrollments.to_csv(OUT / "enrollments.csv", index=False)
    pd.DataFrame(LOG).to_csv(OUT / "cleaning_log.csv", index=False)


if __name__ == "__main__":
    main()
