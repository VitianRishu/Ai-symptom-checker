"""
Adaptive follow-up questioning for the symptom checker.

Interactive:
    python adaptive.py --text "I have a headache and I feel dizzy"

Experiment (for your thesis): does smart questioning beat simple baselines?
    python adaptive.py --eval

How it works
------------
Each symptom is in one of three states: YES, NO, or UNKNOWN (never asked).
A Naive Bayes posterior is computed using only the symptoms the user actually
answered; unknown symptoms are left out of the calculation (marginalised).
This is different from the Phase 1 models, which treat "not mentioned" as "absent".

To pick the next question we compute, for every unasked symptom, the expected
entropy of the disease distribution after hearing the answer, and ask the
symptom with the biggest expected drop (information gain).
"""
import sys
import json
import argparse
import numpy as np
from sklearn.model_selection import train_test_split

import train as T
from extractor import SymptomExtractor
from predict import RED_FLAGS, DISCLAIMER

ALPHA = 0.5  # Laplace smoothing for P(symptom | disease)


def entropy(p, axis=0):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(axis=axis)


def softmax_cols(logits):
    logits = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=0, keepdims=True)


def fit_theta(X, y):
    """theta[d, s] = P(symptom s present | disease d), with smoothing."""
    classes = np.array(sorted(set(y)))
    theta = np.zeros((len(classes), X.shape[1]))
    for k, c in enumerate(classes):
        rows = X[y == c]
        theta[k] = (rows.sum(axis=0) + ALPHA) / (len(rows) + 2 * ALPHA)
    return classes, theta


class AdaptiveChecker:
    def __init__(self, classes, theta, vocab):
        self.classes, self.theta, self.vocab = classes, theta, vocab
        self.LT = np.log(theta)          # log P(s=1 | d)
        self.LN = np.log(1.0 - theta)    # log P(s=0 | d)
        self.idx = {s: i for i, s in enumerate(vocab)}

    def log_post(self, obs):
        """obs: dict symptom_index -> 0/1. Uniform prior over diseases."""
        lp = np.zeros(len(self.classes))
        for i, v in obs.items():
            lp += self.LT[:, i] if v else self.LN[:, i]
        return lp

    def posterior(self, obs):
        lp = self.log_post(obs)
        return softmax_cols(lp[:, None])[:, 0]

    def best_question(self, obs, asked):
        """Return (symptom_index, expected_information_gain)."""
        cand = np.array([i for i in range(len(self.vocab)) if i not in asked])
        if len(cand) == 0:
            return None, 0.0
        lp = self.log_post(obs)
        p = softmax_cols(lp[:, None])[:, 0]
        post_yes = softmax_cols(lp[:, None] + self.LT[:, cand])
        post_no = softmax_cols(lp[:, None] + self.LN[:, cand])
        p_yes = np.clip((p[:, None] * self.theta[:, cand]).sum(axis=0), 1e-9, 1 - 1e-9)
        exp_h = p_yes * entropy(post_yes) + (1 - p_yes) * entropy(post_no)
        gain = entropy(p) - exp_h
        j = int(np.argmax(gain))
        return int(cand[j]), float(gain[j])

    def top(self, obs, k=3):
        p = self.posterior(obs)
        order = np.argsort(p)[::-1][:k]
        return [(self.classes[i], float(p[i])) for i in order]


# ---------------------------------------------------------------- interactive
def pretty(s):
    return s.replace("_", " ")


def run_interactive(text, max_q=6, stop_p=0.85):
    records, vocab = T.load(T.DATA)
    X, y = T.to_matrix(records, vocab)
    classes, theta = fit_theta(X, y)
    chk = AdaptiveChecker(classes, theta, vocab)

    found = SymptomExtractor(vocab, use_embeddings=False).extract(text)
    obs = {chk.idx[s]: 1 for s in found["symptoms"]}
    obs.update({chk.idx[s]: 0 for s in found["negated"]})
    asked = set(obs)

    print("I understood these symptoms:", found["symptoms"] or "none")
    if found["negated"]:
        print("You said you do NOT have:", found["negated"])
    if not obs:
        print("I could not recognise any symptoms. Please describe them again.")
        return

    shown = set()

    def warn_if_urgent():
        urgent = sorted(vocab[i] for i, v in obs.items() if v and vocab[i] in RED_FLAGS)
        if urgent and set(urgent) != shown:
            shown.update(urgent)
            print(f"\n*** URGENT: {', '.join(map(pretty, urgent))} can be serious. "
                  "Please seek medical care now. ***")
        return urgent

    warn_if_urgent()
    for q in range(1, max_q + 1):
        top = chk.top(obs)
        if top[0][1] >= stop_p:
            break
        i, gain = chk.best_question(obs, asked)
        if i is None or gain < 0.01:
            break
        ans = ""
        try:
            while ans not in ("y", "n", "s"):
                ans = input(f"\nQ{q}: Do you have {pretty(vocab[i])}? "
                            "(y = yes, n = no, s = not sure): ").strip().lower()[:1]
        except (EOFError, KeyboardInterrupt):
            print("\nStopping early.")
            break
        asked.add(i)
        if ans == "y":
            obs[i] = 1
            warn_if_urgent()
        elif ans == "n":
            obs[i] = 0

    print("\nMost likely conditions:")
    for d, pr in chk.top(obs):
        print(f"  {d}: {pr:.1%}")
    print("\n" + DISCLAIMER)


# ---------------------------------------------------------------- experiment
def evaluate(n_init=2, max_q=8, repeats=5, seed=0):
    records, vocab = T.load(T.DATA)
    X, y = T.to_matrix(records, vocab)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    classes, theta = fit_theta(X_tr, y_tr)
    chk = AdaptiveChecker(classes, theta, vocab)
    freq_order = list(np.argsort(-X_tr.sum(axis=0)))  # most common symptoms first
    rng = np.random.default_rng(seed)

    strategies = ["info_gain", "frequency", "random"]
    hits1 = {s: np.zeros(max_q + 1) for s in strategies}
    hits3 = {s: np.zeros(max_q + 1) for s in strategies}
    n = 0

    for x_true, label in zip(X_te, y_te):
        present = np.flatnonzero(x_true)
        if len(present) < n_init:
            continue
        for _ in range(repeats):
            init = rng.choice(present, size=n_init, replace=False)
            for strat in strategies:
                obs = {int(i): 1 for i in init}
                asked = set(obs)
                for q in range(max_q + 1):
                    top = chk.top(obs, 3)
                    hits1[strat][q] += top[0][0] == label
                    hits3[strat][q] += label in [d for d, _ in top]
                    if q == max_q:
                        break
                    if strat == "info_gain":
                        i, _g = chk.best_question(obs, asked)
                    elif strat == "frequency":
                        i = next((s for s in freq_order if s not in asked), None)
                    else:
                        pool = [s for s in range(len(vocab)) if s not in asked]
                        i = int(rng.choice(pool)) if pool else None
                    if i is None:
                        break
                    asked.add(int(i))
                    obs[int(i)] = int(x_true[i])
            n += 1
    total = n  # number of (case, repeat) consultations, same for every strategy
    results = {}
    print(f"\nStart: {n_init} reported symptoms per patient; "
          f"{total} simulated consultations per strategy\n")
    print("Top-3 accuracy after each number of questions")
    print("Questions | " + " | ".join(f"{s:>9}" for s in strategies))
    for q in range(max_q + 1):
        row = [hits3[s][q] / total for s in strategies]
        print(f"{q:>9} | " + " | ".join(f"{v:>9.3f}" for v in row))
    print("\nTop-1 accuracy after each number of questions")
    print("Questions | " + " | ".join(f"{s:>9}" for s in strategies))
    for q in range(max_q + 1):
        row = [hits1[s][q] / total for s in strategies]
        print(f"{q:>9} | " + " | ".join(f"{v:>9.3f}" for v in row))
    for s in strategies:
        results[s] = {"top1": (hits1[s] / total).round(4).tolist(),
                      "top3": (hits3[s] / total).round(4).tolist()}
    T.OUT.mkdir(exist_ok=True)
    (T.OUT / "adaptive_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved models/adaptive_results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="free-text description of symptoms")
    ap.add_argument("--eval", action="store_true", help="run the questioning experiment")
    args = ap.parse_args()
    if args.eval:
        evaluate()
    elif args.text:
        run_interactive(args.text)
    else:
        ap.print_help()
