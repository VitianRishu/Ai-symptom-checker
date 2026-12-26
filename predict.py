"""
Prediction with safety triage. Usage:
    python predict.py itching skin_rash nodal_skin_eruptions
    python predict.py --text "I have a headache and my skin is itchy, but no fever"
"""
import sys
import joblib
import numpy as np

# Symptoms that should always trigger "seek urgent care", regardless of model output.
RED_FLAGS = {
    "chest_pain", "breathlessness", "weakness_of_one_body_side", "slurred_speech",
    "altered_sensorium", "coma", "stomach_bleeding", "blood_in_sputum",
    "loss_of_balance", "fast_heart_rate",
}

DISCLAIMER = ("This is an educational tool, not a medical diagnosis. "
              "Please consult a qualified doctor.")


def check(symptoms, bundle_path="models/model.joblib", k=3):
    bundle = joblib.load(bundle_path)
    model, vocab = bundle["model"], bundle["vocab"]
    idx = {s: i for i, s in enumerate(vocab)}

    symptoms = [s.strip().lower().replace(" ", "_") for s in symptoms]
    known = [s for s in symptoms if s in idx]
    unknown = [s for s in symptoms if s not in idx]

    x = np.zeros((1, len(vocab)), dtype=np.int8)
    for s in known:
        x[0, idx[s]] = 1

    proba = model.predict_proba(x)[0]
    order = np.argsort(proba)[::-1][:k]
    return {
        "urgent": sorted(set(known) & RED_FLAGS),
        "possible_conditions": [
            {"disease": model.classes_[i], "probability": round(float(proba[i]), 3)}
            for i in order
        ],
        "unrecognised_symptoms": unknown,
        "low_confidence": bool(proba[order[0]] < 0.4 or len(known) < 2),
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    import json
    if len(sys.argv) > 2 and sys.argv[1] == "--text":
        from extractor import SymptomExtractor
        vocab = joblib.load("models/model.joblib")["vocab"]
        found = SymptomExtractor(vocab).extract(" ".join(sys.argv[2:]))
        print("I understood these symptoms:", found["symptoms"] or "none")
        if found["negated"]:
            print("You said you do NOT have:", found["negated"])
        if not found["symptoms"]:
            print("Sorry, I could not recognise any symptoms. Please rephrase.")
            sys.exit(0)
        result = check(found["symptoms"])
        result["understood_symptoms"] = found["symptoms"]
        print(json.dumps(result, indent=2))
    else:
        print(json.dumps(check(sys.argv[1:]), indent=2))
