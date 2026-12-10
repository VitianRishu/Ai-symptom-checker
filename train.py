"""
Disease Symptom Checker - training & evaluation script.

Dataset: Kaggle "Disease Symptom Prediction" (dataset.csv with columns
Disease, Symptom_1 ... Symptom_17). Put it at data/dataset.csv.

What this script does beyond a basic tutorial:
  1. Removes duplicate rows (the raw file is heavily duplicated, which
     inflates accuracy to ~100%).
  2. Simulates real patients, who report only SOME of their symptoms,
     by randomly dropping symptoms from test cases.
  3. Reports top-1 and top-3 accuracy (a checker should give a short
     list of possibilities, not one verdict).
  4. Compares several models and saves the best one.
"""
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

RNG = np.random.default_rng(42)
DATA = Path("data/dataset.csv")
OUT = Path("models"); OUT.mkdir(exist_ok=True)


def load(path):
    df = pd.read_csv(path)
    sym_cols = [c for c in df.columns if c.lower().startswith("symptom")]
    records = []
    for _, row in df.iterrows():
        syms = sorted({str(s).strip().replace(" ", "_")
                       for s in row[sym_cols] if pd.notna(s) and str(s).strip()})
        records.append((row["Disease"].strip(), tuple(syms)))
    records = sorted(set(records))  # de-duplicate, fixed order
    vocab = sorted({s for _, syms in records for s in syms})
    return records, vocab


def to_matrix(records, vocab):
    idx = {s: i for i, s in enumerate(vocab)}
    X = np.zeros((len(records), len(vocab)), dtype=np.int8)
    for r, (_, syms) in enumerate(records):
        for s in syms:
            if s in idx:
                X[r, idx[s]] = 1
    y = np.array([d for d, _ in records])
    return X, y


def drop_symptoms(X, keep_frac):
    """Keep roughly keep_frac of each row's symptoms (at least one)."""
    Xd = X.copy()
    for r in range(len(Xd)):
        on = np.flatnonzero(Xd[r])
        n_keep = max(1, int(round(len(on) * keep_frac)))
        drop = RNG.choice(on, size=len(on) - n_keep, replace=False)
        Xd[r, drop] = 0
    return Xd


def augment(X, y, copies=5):
    """Training augmentation: add partial-symptom copies of each case."""
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(drop_symptoms(X, RNG.uniform(0.5, 0.9)))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def topk_acc(model, X, y, k):
    proba = model.predict_proba(X)
    topk = model.classes_[np.argsort(proba, axis=1)[:, -k:]]
    return np.mean([y[i] in topk[i] for i in range(len(y))])


def main():
    records, vocab = load(DATA)
    X, y = to_matrix(records, vocab)
    print(f"{len(records)} unique cases, {len(set(y))} diseases, {len(vocab)} symptoms")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    X_tr_aug, y_tr_aug = augment(X_tr, y_tr)

    models = {
        "naive_bayes": BernoulliNB(alpha=0.5),
        "log_reg": LogisticRegression(max_iter=2000),
        "random_forest": CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=300, random_state=42), cv=3),
    }

    results, best = {}, (None, -1)
    for name, m in models.items():
        m.fit(X_tr_aug, y_tr_aug)
        res = {}
        for keep in (1.0, 0.7, 0.5, 0.3):
            Xe = X_te if keep == 1.0 else drop_symptoms(X_te, keep)
            res[f"keep_{keep}"] = {"top1": round(topk_acc(m, Xe, y_te, 1), 3),
                                   "top3": round(topk_acc(m, Xe, y_te, 3), 3)}
        results[name] = res
        print(name, json.dumps(res))
        score = res["keep_0.5"]["top3"]  # select on the realistic, hard setting
        if score > best[1]:
            best = (name, score)

    name = best[0]
    joblib.dump({"model": models[name], "vocab": vocab}, OUT / "model.joblib")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved best model: {name} (top-3 @ 50% symptoms = {best[1]})")


if __name__ == "__main__":
    main()
