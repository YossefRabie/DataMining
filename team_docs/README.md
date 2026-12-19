# Team Work Division — Course Recommendation & Learning Path System

This folder contains the individual contribution reports for the **4 team members** (for TA review).

## End-to-End Project Flow
```text
Raw Canvas CSV (325,199 rows)
   └─► [Member 1] Cleaning (prepare_canvas.py) + Profile/Catalog/Dataset + Baskets & Rules (Apriori/FP-Growth)
          └─► [Member 2] Weighted Matrix (build_matrix) + UserCF + ItemCF + SVDRecommender
                 └─► [Member 3] SequenceMiner + GradeModel + HybridRecommender + plan_semesters + 5-Fold CV
                        └─► [Member 4] 6-Tab Streamlit UI + 7 Explanatory Charts + Persistence/Feedback + Tests
```

## Individual Reports
1. **[Member 1 — Data Engineering & Association Rule Mining](Member_1_Data_Engineering_and_Association_Rules.md)**
   - Canvas data cleaning pipeline (`prepare_canvas.py`), `Dataset`/`Profile`/`Catalog` (`recsys.py`), leakage-free `upto` profiles, basket construction, and Apriori / FP-Growth (`RuleRecommender`).
2. **[Member 2 — Collaborative Filtering & Latent Factor Modeling](Member_2_Collaborative_Filtering_and_SVD.md)**
   - Student-course matrix (`build_matrix`), `UserCF` & `ItemCF` (significance weighting, adjusted cosine, active-neighbour normalization), and `SVDRecommender` (`TruncatedSVD`).
3. **[Member 3 — Sequential Mining, Grade Prediction & Hybrid Engine](Member_3_Sequential_Mining_Grade_Model_and_Hybrid.md)**
   - Temporal `SequenceMiner` (next-term scoring & `path_to()`), `GradeModel` (`GradientBoostingRegressor`), `HybridRecommender`, balanced `plan_semesters()`, and 5-fold CV (`evaluate_canvas.py`).
4. **[Member 4 — Streamlit UI, Visualizations & Testing](Member_4_Streamlit_UI_Visualizations_and_Testing.md)**
   - 6-tab Streamlit app (`app.py`), New Student UX/persistence/feedback loop, 7-chart **Project visuals** dashboard, automated unit tests (`tests/test_recsys.py`), and notebook sync (`build_notebook.py`).
