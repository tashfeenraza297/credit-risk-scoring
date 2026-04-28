# Credit Risk Scoring API Project

This project builds an end-to-end ML pipeline for real-time credit risk scoring, including training, serving, monitoring, and auto-retraining.

## Project Overview
- **Goal**: Predict loan default risk using ML, serve via FastAPI, monitor with Evidently AI, retrain on GitHub Actions.
- **Technologies**: XGBoost, SHAP, FastAPI, AWS EC2, Evidently AI, Grafana.

## Phases
1. Data Preparation and Exploration (Current)
2. Model Training and Tuning
3. Model Explainability with SHAP
4. API Development with FastAPI
5. Model Monitoring Setup
6. CI/CD and Auto-Retraining
7. Dashboard and Visualization
8. Deployment and Testing

## Setup
1. Clone the repo.
2. Install dependencies: `pip install -r requirements.txt`
3. Download bank_loan_data.csv from Kaggle (search "bank_loan_data") and place in `data/`.
4. Run `notebooks/phase1_exploration.ipynb` for exploration.