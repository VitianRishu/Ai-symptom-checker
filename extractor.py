"""
Free-text symptom extraction.

    from extractor import SymptomExtractor
    ex = SymptomExtractor(vocab)
    ex.extract("I have a bad headache and my skin is itchy, but no fever")
    -> {"symptoms": ["headache", "itching"], "negated": ["high_fever"], "method": {...}}

Layer 1 (always on): phrase rules + synonyms, with negation handling.
Layer 2 (optional):  sentence embeddings for phrasings the rules miss.
                     Needs:  pip install sentence-transformers
"""
import re

# Hand-written synonyms: everyday phrase -> dataset symptom name.
# Extend this dictionary as you test; it is a good thing to show in your report.
SYNONYMS = {
    "headache": ["head hurts", "head is hurting", "head pain", "head ache", "migraine"],
    "high_fever": ["fever", "feeling hot", "burning up", "temperature", "feverish"],
    "mild_fever": ["slight fever", "low fever", "mild temperature"],
    "itching": ["itchy", "itch", "scratching", "skin itches"],
    "skin_rash": ["rash", "red bumps", "bumps on skin", "red patches", "spots on skin"],
    "cough": ["coughing", "dry cough", "cough"],
    "vomiting": ["throwing up", "threw up", "puking", "vomit"],
    "nausea": ["nauseous", "queasy", "feel sick", "feeling sick"],
    "fatigue": ["tired", "exhausted", "no energy", "very weak", "tiredness", "lethargic"],
    "chest_pain": ["pain in chest", "chest hurts", "chest tightness", "tight chest"],
    "breathlessness": ["short of breath", "shortness of breath", "cant breathe",
                       "difficulty breathing", "trouble breathing", "out of breath"],
    "dizziness": ["dizzy", "lightheaded", "light headed", "room spinning"],
    "stomach_pain": ["stomach ache", "stomach hurts", "tummy pain", "belly pain",
                     "pain in stomach"],
    "abdominal_pain": ["abdomen pain", "pain in abdomen", "pain in belly"],
    "diarrhoea": ["diarrhea", "loose motions", "loose stools", "watery stool"],
    "joint_pain": ["joints hurt", "pain in joints", "aching joints", "joint ache"],
    "muscle_pain": ["body ache", "body pain", "muscles hurt", "muscle ache", "sore muscles"],
    "back_pain": ["backache", "back hurts", "pain in back"],
    "neck_pain": ["neck hurts", "stiff neck pain", "pain in neck"],
    "runny_nose": ["nose running", "running nose", "dripping nose"],
    "continuous_sneezing": ["sneezing", "keep sneezing", "sneeze a lot"],
    "congestion": ["blocked nose", "stuffy nose", "nasal congestion"],
    "throat_irritation": ["sore throat", "throat pain", "scratchy throat", "throat hurts"],
    "sweating": ["sweaty", "sweating a lot", "night sweats", "excessive sweating"],
    "chills": ["shivering", "feeling cold", "shivers"],
    "loss_of_appetite": ["not hungry", "no appetite", "dont feel like eating"],
    "weight_loss": ["losing weight", "lost weight"],
    "weight_gain": ["gaining weight", "gained weight"],
    "burning_micturition": ["burning urination", "burning while peeing", "pain while urinating",
                            "burning sensation when urinating"],
    "yellowish_skin": ["yellow skin", "skin turned yellow", "jaundice"],
    "yellowing_of_eyes": ["yellow eyes", "eyes turned yellow"],
    "dark_urine": ["dark coloured urine", "dark colored urine"],
    "blurred_and_distorted_vision": ["blurry vision", "blurred vision", "cant see clearly"],
    "palpitations": ["heart racing", "heart pounding", "racing heart"],
    "fast_heart_rate": ["rapid heartbeat", "fast heartbeat", "heart beating fast"],
    "anxiety": ["anxious", "feeling anxious", "nervous"],
    "restlessness": ["restless", "cant sit still"],
    "swelling_joints": ["swollen joints", "joints swollen"],
    "constipation": ["constipated", "cant pass stool"],
    "acidity": ["acid reflux", "heartburn", "sour belching"],
    "indigestion": ["bloated", "upset stomach", "bad digestion"],
    "mood_swings": ["moody", "mood changes"],
    "depression": ["feeling low", "feeling depressed", "very sad"],
    "irritability": ["irritable", "short tempered"],
    "lack_of_concentration": ["cant concentrate", "cannot focus", "trouble focusing"],
    "sunken_eyes": ["eyes sunken"],
    "dehydration": ["dehydrated", "very thirsty"],
    "phlegm": ["mucus", "sputum"],
    "blood_in_sputum": ["coughing blood", "blood when coughing"],
    "swelled_lymph_nodes": ["swollen glands", "swollen lymph nodes"],
    "red_spots_over_body": ["red spots", "red spots on body"],
    "pus_filled_pimples": ["pimples with pus", "pus pimples"],
    "blackheads": ["black heads"],
    "skin_peeling": ["peeling skin", "skin is peeling"],
    "dischromic_patches": ["discoloured patches", "dark patches on skin"],
}

NEGATIONS = {"no", "not", "never", "without", "dont", "doesnt", "didnt", "isnt",
             "arent", "wasnt", "cannot", "cant", "none", "nor", "neither", "nothing"}
STOP = {"a", "an", "the", "of", "in", "on", "my", "i", "have", "has", "am", "is", "are",
        "and", "with", "to", "feel", "feeling", "some", "very", "bit", "little", "since",
        "for", "from", "at", "it", "me", "been", "get", "getting", "also", "bad", "severe"}


def _norm(text):
    text = text.lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9\s]", " ", text)


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _tokens(text):
    return [_stem(w) for w in _norm(text).split()]


def _split_clauses(text):
    """Split on punctuation and on 'but'/'and' so negation stays local."""
    parts = re.split(r"[.,;!?\n]|\bbut\b|\bhowever\b|\balthough\b", text.lower())
    out = []
    for p in parts:
        out.extend(re.split(r"\band\b", p) if any(n in _norm(p).split() for n in NEGATIONS)
                   else [p])
    return [p.strip() for p in out if p.strip()]


class SymptomExtractor:
    def __init__(self, vocab, use_embeddings=True,
                 model_name="paraphrase-multilingual-MiniLM-L12-v2", threshold=0.55):
        self.vocab = list(vocab)
        self.vocab_set = set(vocab)
        self.threshold = threshold
        # phrase table: symptom -> list of token-sets that must ALL appear in a clause
        self.phrases = {}
        for s in self.vocab:
            phrases = [s.replace("_", " ")] + SYNONYMS.get(s, [])
            sets = []
            for p in phrases:
                toks = {t for t in _tokens(p) if t not in STOP}
                if toks:
                    sets.append(toks)
            self.phrases[s] = sets
        self.embedder = None
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer(model_name)
                labels = [s.replace("_", " ") for s in self.vocab]
                self.label_emb = self.embedder.encode(labels, normalize_embeddings=True)
            except Exception:
                self.embedder = None  # fall back to rules only

    def _rule_match(self, clause):
        toks = set(_tokens(clause))
        matched = {}
        for s, sets in self.phrases.items():
            best = max((ts for ts in sets if ts <= toks), key=len, default=None)
            if best:
                matched[s] = best
        # drop a symptom if another match is strictly more specific
        # (e.g. "slight fever" should give mild_fever, not also high_fever)
        return [s for s, ts in matched.items()
                if not any(ts < other for o, other in matched.items() if o != s)]

    def _embed_match(self, clause):
        if not self.embedder:
            return []
        import numpy as np
        e = self.embedder.encode([clause], normalize_embeddings=True)[0]
        sims = self.label_emb @ e
        best = int(np.argmax(sims))
        return [self.vocab[best]] if sims[best] >= self.threshold else []

    def extract(self, text):
        found, negated, method = [], [], {}
        for clause in _split_clauses(text):
            is_neg = any(w in NEGATIONS for w in _norm(clause).split())
            hits = self._rule_match(clause)
            how = "rule"
            if not hits:
                hits, how = self._embed_match(clause), "embedding"
            for s in hits:
                if s not in self.vocab_set:
                    continue
                if is_neg:
                    if s not in negated:
                        negated.append(s)
                elif s not in found:
                    found.append(s)
                    method[s] = how
        found = [s for s in found if s not in negated]
        return {"symptoms": found, "negated": negated, "method": method}
