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

## Free-text input (Phase 2)
Describe symptoms in plain English: `python predict.py --text "I have a bad headache and my skin is itchy, but no fever"`.
Rule-based extraction with synonyms and negation handling ("no fever" is recorded as absent). The system always shows what it understood before predicting.

## Adaptive questioning (Phase 3)
Instead of asking for every symptom up front, the checker asks follow-up questions one at a time.
Symptoms are tracked as yes / no / unknown, and unknown symptoms are left out of the Naive Bayes
posterior (unlike the Phase 1 models, which treat "not mentioned" as "absent").

Simulation: 76 held-out patients x 5 repeats, each starting with 2 reported symptoms.
Top-1 accuracy after N questions (smoothing alpha = 0.5):

| Questions | info_gain | frequency | random | hybrid |
|---|---|---|---|---|
| 0 | 66.6% | 66.6% | 66.6% | 66.6% |
| 2 | 65.3% | 80.0% | 70.3% | 80.0% |
| 4 | 76.8% | 85.5% | 71.8% | 68.2% |
| 6 | 87.6% | 90.0% | 74.7% | 90.0% |
| 8 | 98.2% | 91.1% | 77.1% | 98.2% |

Findings:
- Information gain reaches the highest accuracy with 8 questions, but a simple "ask the most common symptoms first" baseline is as good or better for the first 6 questions.
- Information gain's early weakness is partly due to over-confident probability estimates from the small dataset (about 7 unique cases per disease). Stronger smoothing (alpha 8) reduces the early dip but lowers final accuracy (about 0.95 vs 1.00 after 8 questions).
- Limitations: small test set (differences of 1-3 points are noise), alpha was compared on the test split, and the dataset is synthetic, so near-100% accuracy does not transfer to real patients.

## Setup
1. Download `dataset.csv` from the Kaggle "Disease Symptom Prediction" dataset into `data/`
2. `python3 -m venv venv && source venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python train.py`
5. `python predict.py itching skin_rash nodal_skin_eruptions`

## Roadmap
- [x] Free-text symptom input with negation handling (English)
- [x] Adaptive follow-up questions
- [ ] SHAP explanations and probability calibration
- [ ] Web app (FastAPI + Streamlit) with live demo