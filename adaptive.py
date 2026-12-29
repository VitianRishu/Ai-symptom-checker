"""
Adaptive follow-up questioning for the symptom checker (version 2).

Interactive:
    python adaptive.py --text "I have a headache and I feel dizzy"
    python adaptive.py --text "..." --strategy hybrid

Experiments (for your thesis):
    python adaptive.py --eval     # compare question strategies
    python adaptive.py --sweep    # compare smoothing strengths (alpha)

How it works
------------
Each symptom is YES, NO or UNKNOWN (never asked). A Naive Bayes posterior is
computed from only the symptoms the user actually answered; unknown symptoms are
left out (marginalised). This differs from the Phase 1 models, which treat
"not mentioned" as "absent".

Strategies for choosing the next question:
    info_gain : the symptom with the biggest expected drop in uncertainty
    frequency : the most common symptoms first (simple baseline)
    random    : random order (baseline)
    hybrid    : the 3 most common symptoms first, then information gain
"""
import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

import train as T
from extractor import SymptomExtractor
from predict import RED_FLAGS, DISCLAIMER

ALPHA = 0.5          # default Laplace smoothing for P(symptom | disease)
HYBRID_WARMUP = 3    # questions asked by frequency before info gain takes over

# Plain-language wording for the questions. Anything not listed falls back to
# "Do you have <symptom name>?". Add more as you meet awkward questions.
QUESTIONS = {
    "lack_of_concentration": "Are you finding it hard to concentrate?",
    "irritability": "Have you been feeling unusually irritable?",
    "loss_of_balance": "Are you losing your balance or feeling unsteady on your feet?",
    "altered_sensorium": "Do you feel confused, or unusually drowsy or disoriented?",
    "vomiting": "Have you been vomiting?",
    "fatigue": "Do you feel very tired or low on energy?",
    "chest_pain": "Do you have any pain or tightness in your chest?",
    "breathlessness": "Are you short of breath?",
    "high_fever": "Do you have a high fever?",
    "mild_fever": "Do you have a slight fever?",
    "headache": "Do you have a headache?",
    "dizziness": "Do you feel dizzy or lightheaded?",
    "nausea": "Do you feel nauseous?",
    "cough": "Do you have a cough?",
    "sweating": "Have you been sweating a lot?",
    "chills": "Do you have chills or shivering?",
    "joint_pain": "Do your joints hurt?",
    "muscle_pain": "Do you have body or muscle aches?",
    "stomach_pain": "Do you have stomach pain?",
    "abdominal_pain": "Do you have pain in your abdomen?",
    "diarrhoea": "Do you have loose or watery stools?",
    "loss_of_appetite": "Have you lost your appetite?",
    "weight_loss": "Have you been losing weight without trying?",
    "burning_micturition": "Do you feel a burning sensation when passing urine?",
    "yellowish_skin": "Has your skin turned yellowish?",
    "yellowing_of_eyes": "Have your eyes turned yellowish?",
    "dark_urine": "Is your urine unusually dark?",
    "blurred_and_distorted_vision": "Is your vision blurry or distorted?",
    "fast_heart_rate": "Is your heart beating unusually fast?",
    "palpitations": "Can you feel your heart pounding or racing?",
    "weakness_of_one_body_side": "Do you have weakness on one side of your body?",
    "slurred_speech": "Is your speech slurred?",
    "stiff_neck": "Is your neck stiff?",
    "neck_pain": "Do you have neck pain?",
    "back_pain": "Do you have back pain?",
    "runny_nose": "Do you have a runny nose?",
    "continuous_sneezing": "Have you been sneezing a lot?",
    "congestion": "Is your nose blocked or congested?",
    "throat_irritation": "Do you have a sore or irritated throat?",
    "itching": "Do you have itching?",
    "skin_rash": "Do you have a skin rash?",
    "anxiety": "Have you been feeling anxious?",
    "depression": "Have you been feeling very low or depressed?",
    "mood_swings": "Have you had unusual mood swings?",
    "restlessness": "Do you feel restless?",
    "constipation": "Are you constipated?",
    "acidity": "Do you have acidity or heartburn?",
    "indigestion": "Do you have indigestion or bloating?",
    "phlegm": "Are you coughing up phlegm?",
    "blood_in_sputum": "Are you coughing up blood?",
    "swelled_lymph_nodes": "Do you have swollen glands?",
    "dehydration": "Do you feel dehydrated or very thirsty?",
    "sunken_eyes": "Do your eyes look sunken?",
    "stomach_bleeding": "Have you noticed bleeding from your stomach or in your stools?",
    "coma": "Have you lost consciousness?",
}


def entropy(p, axis=0):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(axis=axis)


def softmax_cols(logits):
    logits = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=0, keepdims=True)


def fit_theta(X, y, alpha=ALPHA):
    """theta[d, s] = P(symptom s present | disease d), with smoothing."""
    classes = np.array(sorted(set(y)))
    theta = np.zeros((len(classes), X.shape[1]))
    for k, c in enumerate(classes):
        rows = X[y == c]
        theta[k] = (rows.sum(axis=0) + alpha) / (len(rows) + 2 * alpha)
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

    def posterior(self, obs, temperature=1.0):
        """Posterior over diseases. temperature > 1 softens over-confident output."""
        return softmax_cols((self.log_post(obs) / temperature)[:, None])[:, 0]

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

    def top(self, obs, k=3, temperature=1.0):
        p = self.posterior(obs, temperature)
        order = np.argsort(p)[::-1][:k]
        return [(self.classes[i], float(p[i])) for i in order]

    def explain(self, obs, temperature=1.0):
        """Contrastive explanation: why the top disease rather than the runner-up.

        With a uniform prior, log-odds(d1 : d2) = sum over answered symptoms of
        log P(answer | d1) - log P(answer | d2). Every symptom contributes one exact
        term, so the explanation is not an approximation. Terms are divided by the
        temperature so that they add up to the calibrated odds that are displayed.
        Returns (d1, d2, [(symptom, answer, contribution), ...]) or None.
        """
        if not obs or len(self.classes) < 2:
            return None
        order = np.argsort(self.posterior(obs, temperature))[::-1]
        d1, d2 = order[0], order[1]
        contribs = []
        for i, v in obs.items():
            a = self.LT[d1, i] if v else self.LN[d1, i]
            b = self.LT[d2, i] if v else self.LN[d2, i]
            contribs.append((self.vocab[i], int(v), float((a - b) / temperature)))
        return self.classes[d1], self.classes[d2], contribs


def pretty(s):
    return s.replace("_", " ")


def question_text(symptom):
    return QUESTIONS.get(symptom, f"Do you have {pretty(symptom)}?")


def next_question(chk, strategy, q, obs, asked, freq_order, rng=None):
    """Pick the next symptom index for a strategy. q = questions asked so far."""
    if strategy == "hybrid":
        strategy = "frequency" if q < HYBRID_WARMUP else "info_gain"
    if strategy == "info_gain":
        i, _gain = chk.best_question(obs, asked)
        return i
    if strategy == "frequency":
        return next((int(s) for s in freq_order if s not in asked), None)
    pool = [s for s in range(len(chk.vocab)) if s not in asked]
    return int(rng.choice(pool)) if pool else None


def load_calibration(path="calibration.json"):
    """Read temperature and alpha written by calibrate.py (defaults if absent)."""
    f = Path(path)
    return json.loads(f.read_text()) if f.exists() else {}


def times(x):
    return ">100x" if x > 100 else f"{x:.1f}x"


def print_explanation(chk, obs, temperature):
    ex = chk.explain(obs, temperature)
    if ex is None:
        return
    d1, d2, contribs = ex
    pro = sorted([c for c in contribs if c[2] > 0.05], key=lambda c: -c[2])[:3]
    con = sorted([c for c in contribs if c[2] < -0.05], key=lambda c: c[2])[:3]
    print(f"\nWhy {d1} rather than {d2}?")
    if not pro and not con:
        print("  The answers so far do not separate these two conditions.")
    for sym, v, c in pro:
        print(f"  + {pretty(sym)} ({'yes' if v else 'no'}): points toward {d1}"
              f" ({times(np.exp(c))})")
    for sym, v, c in con:
        print(f"  - {pretty(sym)} ({'yes' if v else 'no'}): points toward {d2}"
              f" ({times(np.exp(-c))})")


# ---------------------------------------------------------------- interactive
def run_interactive(text, strategy="info_gain", max_q=6, stop_p=0.85):
    cal = load_calibration()
    temp = float(cal.get("temperature", 1.0))
    records, vocab = T.load(T.DATA)
    X, y = T.to_matrix(records, vocab)
    classes, theta = fit_theta(X, y, float(cal.get("alpha", ALPHA)))
    chk = AdaptiveChecker(classes, theta, vocab)
    freq_order = list(np.argsort(-X.sum(axis=0)))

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

    def urgent_now():
        return sorted(vocab[i] for i, v in obs.items() if v and vocab[i] in RED_FLAGS)

    def warn_if_new_urgent():
        urgent = urgent_now()
        if urgent and set(urgent) != shown:
            shown.update(urgent)
            print(f"\n*** URGENT: {', '.join(map(pretty, urgent))} can be serious. "
                  "Please seek medical care now. ***")

    warn_if_new_urgent()
    questions_asked = 0
    for q in range(1, max_q + 1):
        top = chk.top(obs, temperature=temp)
        if top[0][1] >= stop_p:
            break
        i = next_question(chk, strategy, q - 1, obs, asked, freq_order)
        if i is None:
            break
        ans = ""
        try:
            while ans not in ("y", "n", "s"):
                ans = input(f"\nQ{q}: {question_text(vocab[i])} "
                            "(y = yes, n = no, s = not sure): ").strip().lower()[:1]
        except (EOFError, KeyboardInterrupt):
            print("\nStopping early.")
            break
        asked.add(i)
        questions_asked += 1
        if ans == "y":
            obs[i] = 1
            warn_if_new_urgent()
        elif ans == "n":
            obs[i] = 0

    if urgent_now() and questions_asked:  # repeat the warning above the final answer
        print(f"\n*** URGENT: {', '.join(map(pretty, urgent_now()))} can be serious. "
              "Please seek medical care now. ***")
    print("\nMost likely conditions:")
    for d, pr in chk.top(obs, temperature=temp):
        print(f"  {d}: {pr:.1%}")
    print_explanation(chk, obs, temp)
    if not cal:
        print("\n(Probabilities are not calibrated yet. Run: python calibrate.py)")
    print("\n" + DISCLAIMER)


# ---------------------------------------------------------------- experiments
def simulate(alpha=ALPHA, n_init=2, max_q=8, repeats=5, seed=0,
             strategies=("info_gain", "frequency", "random", "hybrid")):
    """Simulate consultations; return top-1 / top-3 accuracy after 0..max_q questions."""
    records, vocab = T.load(T.DATA)
    X, y = T.to_matrix(records, vocab)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    classes, theta = fit_theta(X_tr, y_tr, alpha)
    chk = AdaptiveChecker(classes, theta, vocab)
    freq_order = list(np.argsort(-X_tr.sum(axis=0)))
    rng = np.random.default_rng(seed)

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
                    i = next_question(chk, strat, q, obs, asked, freq_order, rng)
                    if i is None:
                        break
                    asked.add(int(i))
                    obs[int(i)] = int(x_true[i])
            n += 1
    return ({s: hits1[s] / n for s in strategies},
            {s: hits3[s] / n for s in strategies}, n)


def print_tables(title, res, strategies, n):
    print(f"\n{title}  ({n} simulated consultations per strategy)")
    print("Questions | " + " | ".join(f"{s:>9}" for s in strategies))
    for q in range(len(res[strategies[0]])):
        print(f"{q:>9} | " + " | ".join(f"{res[s][q]:>9.3f}" for s in strategies))


def evaluate():
    strategies = ["info_gain", "frequency", "random", "hybrid"]
    r1, r3, n = simulate(strategies=strategies)
    print(f"\nStart: 2 reported symptoms per patient; smoothing alpha = {ALPHA}")
    print_tables("Top-3 accuracy after each number of questions", r3, strategies, n)
    print_tables("Top-1 accuracy after each number of questions", r1, strategies, n)
    T.OUT.mkdir(exist_ok=True)
    out = {s: {"top1": r1[s].round(4).tolist(), "top3": r3[s].round(4).tolist()}
           for s in strategies}
    (T.OUT / "adaptive_results.json").write_text(json.dumps(out, indent=2))
    print("\nSaved models/adaptive_results.json")


def sweep(alphas=(0.5, 1.0, 2.0, 4.0, 8.0)):
    strategies = ["info_gain", "frequency", "hybrid"]
    checkpoints = [2, 4, 6, 8]
    print("\nTop-1 accuracy after 2 / 4 / 6 / 8 questions, for different smoothing (alpha).")
    print("Larger alpha = less extreme probability estimates.\n")
    print("alpha | " + " | ".join(f"{s:^25}" for s in strategies))
    out = {}
    for a in alphas:
        r1, _r3, n = simulate(alpha=a, repeats=3, strategies=strategies)
        cells = []
        for s in strategies:
            cells.append(" / ".join(f"{r1[s][q]:.2f}" for q in checkpoints))
        print(f"{a:>5} | " + " | ".join(f"{c:^25}" for c in cells))
        out[str(a)] = {s: r1[s].round(4).tolist() for s in strategies}
    T.OUT.mkdir(exist_ok=True)
    (T.OUT / "adaptive_sweep.json").write_text(json.dumps(out, indent=2))
    print("\nSaved models/adaptive_sweep.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="free-text description of symptoms")
    ap.add_argument("--strategy", default="info_gain",
                    choices=["info_gain", "frequency", "hybrid"])
    ap.add_argument("--eval", action="store_true", help="compare question strategies")
    ap.add_argument("--sweep", action="store_true", help="compare smoothing strengths")
    args = ap.parse_args()
    if args.eval:
        evaluate()
    elif args.sweep:
        sweep()
    elif args.text:
        run_interactive(args.text, strategy=args.strategy)
    else:
        ap.print_help()
