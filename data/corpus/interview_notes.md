# Interview Preparation Notes — ML, Data Analytics, GenAI & Automation

## Role-Specific Project Pitch Guide
- **For ML Engineer / Data Scientist Interviews:** Lead with **DropoutGuard** (end-to-end tabular ML with leakage-free preprocessing, cross-validated hyperparameter tuning, permutation importance explainability, FastAPI + SQLAlchemy persistence) and **Sugarcane v2** (DenseNet201 computer vision achieving 99.15% accuracy, containerized with FastAPI + Docker + AWS deployment architecture).
- **For Data Analyst / BI Analyst Interviews:** Lead with **Civic Pulse** (Pune CPCB AQI + road accident star schema in SQL/PostgreSQL, CTEs, window functions `RANK()` / `LAG()`, SciPy Welch t-test & correlation analysis, Power BI DAX measures) and **Civic Pulse Automated Report**.
- **For GenAI / AI Application Developer Interviews:** Lead with **StudyMate** (custom RAG pipeline with chunking, vector retrieval, grounded citations, and Groq LLaMA 3.1 integration) and **ShopMind** (Groq + LLaMA 3.1 JSON recommendation engine).
- **For AI Automation / Solutions Engineer Interviews:** Lead with **PlacementPilot** (Apify LinkedIn scraper adapter -> FastAPI -> Postgres -> n8n webhook automation -> automated resume-fit scoring & alert dispatch).

## Common Technical Interview Talking Points
- **Preventing Train/Serve Skew:** Centralize feature transformations in a shared `features.py` module and serialize the full Scikit-learn `Pipeline` + `ColumnTransformer`.
- **Preventing Data Leakage:** Split train/test before imputation, scaling, encoding, and SMOTE/resampling.
- **RAG Grounding & Hallucination Control:** Enforce top-k retrieval scores, pass chunk IDs into the prompt, require inline citations, and abstain when similarity falls below threshold.
