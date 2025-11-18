# UK Job-Ad Salary Estimator

Predict UK tech/data salaries from job-ad attributes using a tuned LightGBM regression model, explained with SHAP, and served via a FastAPI `/predict` endpoint.

## Project Goals

- Build a clean, reproducible salary prediction model on UK job-ad data.
- Use sklearn Pipelines + LightGBM for tabular regression.
- Add SHAP explainability (global + local explanations).
- Serve a `/predict` API using FastAPI.
- Add tests (pytest) and containerisation (Docker) for easy running.

## Tech Stack (planned)

- **Python**: pandas, numpy, scikit-learn, lightgbm, shap
- **API**: FastAPI + uvicorn
- **Testing**: pytest
- **Container**: Docker
- **Notebooks**: Jupyter for EDA and SHAP analysis

## Target Data Schema

The processed training data (`data/processed/train.csv`) will use these columns:

- `job_title` (str)
- `experience_level` (str)
- `employment_type` (str)
- `company_size` (str)
- `remote_ratio` (int, 0–100)
- `city` (str)
- `years_exp` (float)
- `salary` (float, target)

## Project Status

- [x] GitHub repository created
- [ ] Project structure created (folders + files)
- [ ] Data loaded and cleaned
- [ ] Baseline model (Ridge) trained
- [ ] Tuned LightGBM model trained
- [ ] SHAP analysis completed
- [ ] FastAPI `/predict` endpoint implemented
- [ ] Tests added and passing
- [ ] Docker image built

---

_Work in progress. This project is part of my post-graduation ML/DS skill refresh._
