"""
Probability calibration for the adaptive symptom checker (Phase 4).

    python calibrate.py

Problem: Naive Bayes multiplies evidence as if every symptom were independent,
so its probabilities are usually over-confident (e.g. "99%" after two symptoms).

Fix: temperature scaling. The posterior becomes softmax(log_likelihood / T).
T > 1 flattens over-confident probabilities. T is the only fitted parameter, which
suits a small dataset (about 7 unique cases per disease).

How T is fitted without cheating:
  * Cross-validation on the TRAINING split only: the model is fitted on 4/5 of
    the patients and scored on the remaining 1/5, repeated 5 times.
  * Each held-out patient reports only a random 30-100% of their symptoms,
    imitating a real person who lists only what they notice.
  * The test split is touched once, at the end, to measure the improvement.

Output: calibration.json (commit this file; adaptive.py reads it).
"""
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split

import train as T

DEFAULT_ALPHA = 0.5
CAL_PATH = Path("calibration.json")


def fit_theta_fixed(X, y, n_classes, alpha):
    """theta[d, s] = P(symptom s | disease d). Classes missing from X get a flat 0.5."""
    theta = np.zeros((n_classes, X.shape[1]))
    for k in range(n_classes):
        rows = X[y == k]
        theta[k] = (rows.sum(axis=0) + alpha) / (len(rows) + 2 * alpha)
    return theta


def sample_report(x, rng, lo=0.3):
    """A patient reports a random 30-100% of the symptoms they really have."""
    present = np.flatnonzero(x)
    n_keep = max(1, int(round(len(present) * rng.uniform(lo, 1.0))))
    return rng.choice(present, size=n_keep, replace=False)


def collect(theta, X, y, rng, repeats):
    """Log-likelihood vectors (uniform prior) for simulated partial reports."""
    lps, ys, ns = [], [], []
    logt = np.log(theta)
    for x, label in zip(X, y):
        if x.sum() == 0:
            continue
        for _ in range(repeats):
            rep = sample_report(x, rng)
            lps.append(logt[:, rep].sum(axis=1))
            ys.append(label)
            ns.append(len(rep))
    return np.array(lps), np.array(ys), np.array(ns)


def probs(lp, temperature):
    z = lp / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(lp, y, temperature):
    p = probs(lp, temperature)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean()


def brier(p, y):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return ((p - onehot) ** 2).sum(axis=1).mean()


def ece(p, y, bins=10):
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = pred == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def reliability(p, y):
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = pred == y
    rows = []
    for lo, hi in [(0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.0001)]:
        m = (conf >= lo) & (conf < hi)
        if m.any():
            rows.append((lo, min(hi, 1.0), int(m.sum()),
                         float(conf[m].mean()), float(correct[m].mean())))
    return rows


def main(alpha=DEFAULT_ALPHA, folds=5, seed=0):
    rng = np.random.default_rng(seed)
    records, vocab = T.load(T.DATA)
    X, ylab = T.to_matrix(records, vocab)
    classes = np.array(sorted(set(ylab)))
    yi = np.searchsorted(classes, ylab)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, yi, test_size=0.25, stratify=ylab, random_state=42)
    D = len(classes)

    # 1. cross-validated held-out log-likelihoods on the training split
    order = rng.permutation(len(y_tr))
    parts = np.array_split(order, folds)
    lps, ys = [], []
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        theta = fit_theta_fixed(X_tr[tr], y_tr[tr], D, alpha)
        lp, yy, _ = collect(theta, X_tr[te], y_tr[te], rng, repeats=15)
        lps.append(lp)
        ys.append(yy)
    lp_cv, y_cv = np.vstack(lps), np.concatenate(ys)

    # 2. fit the temperature on those held-out scores
    res = minimize_scalar(lambda lt: nll(lp_cv, y_cv, np.exp(lt)),
                          bounds=(-1.0, 4.0), method="bounded")
    temperature = float(np.exp(res.x))

    # 3. final model on all training data, evaluated once on the test split
    fitted = temperature
    applied = max(1.0, fitted)  # never sharpen: a health tool must not inflate confidence
    theta = fit_theta_fixed(X_tr, y_tr, D, alpha)
    lp_te, y_te_rep, n_rep = collect(theta, X_te, y_te, rng, repeats=30)

    print(f"\nTest: {len(y_te)} unseen patients, random partial symptom reports "
          f"({len(y_te_rep)} simulated consultations)")
    for label, T_ in [("RAW (T=1)", 1.0), (f"SCALED with fitted T={fitted:.2f}", fitted)]:
        print(f"\nReliability, {label}: when the checker says X% confident, how often is it right?")
        print("  confidence band | consultations | mean confidence | actual accuracy")
        for lo, hi, n, c, a in reliability(probs(lp_te, T_), y_te_rep):
            print(f"  {lo:.1f} - {hi:.1f}       | {n:>13} | {c:>15.2f} | {a:>15.2f}")

    out = {}
    print(f"\n{'Metric':24}{'raw (T=1)':>12}{'fitted T=' + format(fitted, '.2f'):>14}")
    for name, fn in [("Log loss (lower=better)", lambda p, y: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
                     ("Brier score", brier),
                     ("ECE (lower=better)", ece)]:
        a = fn(probs(lp_te, 1.0), y_te_rep)
        b = fn(probs(lp_te, fitted), y_te_rep)
        print(f"{name:24}{a:>12.3f}{b:>14.3f}")
        out[name] = {"raw": round(float(a), 4), "fitted": round(float(b), 4)}
    acc = (probs(lp_te, 1.0).argmax(1) == y_te_rep).mean()
    print(f"{'Top-1 accuracy':24}{acc:>12.3f}{acc:>14.3f}   (unchanged by design)")

    print(f"\nFitted temperature T = {fitted:.2f} (smoothing alpha = {alpha})")
    if fitted < 1.0:
        print("  T < 1 means the raw model is UNDER-confident on this data, so scaling would")
        print("  SHARPEN probabilities, including for ambiguous cases. For safety the app does")
        print("  not do that: applied temperature = 1.00 (raw probabilities, never inflated).")
    else:
        print(f"  T > 1 means the raw model is OVER-confident; the app applies T = {applied:.2f}.")

    CAL_PATH.write_text(json.dumps({
        "temperature": round(applied, 4), "fitted_temperature": round(fitted, 4),
        "alpha": alpha, "metrics": out, "top1_accuracy": round(float(acc), 4)}, indent=2))
    print(f"Saved {CAL_PATH} (applied T = {applied:.2f}) - commit it so the app can use it.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    main(ap.parse_args().alpha)
