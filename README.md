# AI Disease Symptom Checker

An ML-based symptom checker that suggests possible conditions from reported symptoms, with red-flag triage for urgent cases. Masters project (Integrated M.Tech, AI).

> Educational tool only. Not a medical diagnosis.

## Key features
- De-duplicated dataset (4,920 raw rows → 304 unique cases, 41 diseases, 131 symptoms)
- Realistic evaluation: tests on patients reporting only 70%, 50% and 30% of symptoms
- Top-3 ranked predictions instead of a single diagnosis
- Red-flag triage (e.g. chest pain, breathlessness) that always recommends urgent care
- Compares Naive Bayes, Logistic Regression and Random Forest; reproducible results

## Results
| Model | All symptoms (top-1 / top-3) | 50% symptoms | 30% symptoms |
|---|---|---|---|
| Naive Bayes | 100% / 100% | 97.4% / 100% | 69.7% / 94.7% |
| Logistic Regression | 100% / 100% | 96.1% / 100% | 71.1% / 94.7% |
| Random Forest | 98.7% / 100% | 98.7% / 100% | 73.7% / 94.7% |

## Setup
1. Download `dataset.csv` from the Kaggle "Disease Symptom Prediction" dataset into `data/`
2. `python3 -m venv venv && source venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python train.py`
5. `python predict.py itching skin_rash nodal_skin_eruptions`

## Roadmap
- [x] Free-text symptom input with negation handling (English)
- [ ] Adaptive follow-up questions
- [ ] SHAP explanations and probability calibration
- [ ] Web app (FastAPI + Streamlit) with live demo