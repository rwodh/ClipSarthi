"""Baselines (PREREG section 2): prior-only, legacy NB (English, mapped subset), TF-IDF + LR.

TF-IDF + one-vs-rest logistic regression is THE comparator. One model per language: word 1-2-grams
+ char_wb 2-5-grams (sublinear tf), one LogisticRegression per label with positives in that
language's capped training set, assume-negative targets (standard one-vs-rest). Features are hashed
(2^20 buckets per family) with learned IDF. The input text goes through the chunker's normaliser
(punctuation removed), so gold and ASR text are treated alike; the first 8,000 characters are used. C is chosen per language from `C_GRID` by out-of-fold dev
macro-F1, the same dev-only rule the encoder configs get.

Legacy NB: the production pickles (models/content_classifier.pkl, models/tfidf_vectorizer.pkl),
loaded read-only, scored only on English items whose gold topic maps to its classes
(education -> education_careers, entertainment -> arts_entertainment, technology ->
science_technology, sports -> sports; "news" has no topic and counts as a miss).

Prior-only: per language, the most frequent label set of the uncapped training split, predicted
for every item; scores = training prevalence.

Char-CNN: not run in this step (time); listed as pending in the results.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np

from research.stage_c import c3lib
from research.stage_c import chunker as ck

C_GRID = (1.0, 4.0, 16.0)
K = len(c3lib.TOPICS)


MAX_CHARS = 8000          # TF-IDF reads at most this many characters per text (memory bound; > p99 of the pool)


def _vectoriser():
    """Hashed word 1-2-grams + char_wb 2-5-grams (2^20 buckets each), then sublinear TF-IDF.

    Hashing keeps memory flat on the 8 GB laptop (no n-gram vocabulary held in memory); the IDF
    weights are still learned on the training texts.
    """
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.pipeline import FeatureUnion, make_pipeline
    kw = dict(n_features=2 ** 20, alternate_sign=False, norm=None, dtype=np.float32)
    return FeatureUnion([
        ("word", make_pipeline(HashingVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", **kw),
                               TfidfTransformer(sublinear_tf=True))),
        ("char", make_pipeline(HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), **kw),
                               TfidfTransformer(sublinear_tf=True))),
    ])


def _prep(texts: list[str]) -> list[str]:
    return [ck.normalise(t)[:MAX_CHARS] for t in texts]


class TfidfLR:
    """Per-language TF-IDF + one-vs-rest LR. raw() -> {"main": (n, 16) probabilities}."""

    def __init__(self, C: float = 4.0, seed: int = 0):
        self.C, self.seed = C, seed
        self.vec = None
        self.clfs: dict[int, object] = {}

    def fit(self, texts: list[str], y: np.ndarray) -> "TfidfLR":
        from sklearn.linear_model import LogisticRegression
        self.vec = _vectoriser()
        X = self.vec.fit_transform(_prep(texts))
        pos = y == 1
        for j in range(K):
            if pos[:, j].any():
                clf = LogisticRegression(C=self.C, solver="liblinear", max_iter=1000, random_state=self.seed)
                clf.fit(X, pos[:, j].astype(int))
                self.clfs[j] = clf
        return self

    def transform(self, texts: list[str]):
        return self.vec.transform(_prep(texts))

    def raw_from_X(self, X) -> dict:
        P = np.zeros((X.shape[0], K))
        for j, clf in self.clfs.items():
            P[:, j] = clf.predict_proba(X)[:, 1]
        return {"main": P}

    def raw(self, texts: list[str]) -> dict:
        return self.raw_from_X(self.transform(texts))

    def refit_C(self, C: float, X, y: np.ndarray) -> "TfidfLR":
        from sklearn.linear_model import LogisticRegression
        out = TfidfLR(C, self.seed)
        out.vec = self.vec
        pos = y == 1
        for j in range(K):
            if pos[:, j].any():
                out.clfs[j] = LogisticRegression(C=C, solver="liblinear", max_iter=1000,
                                                 random_state=self.seed).fit(X, pos[:, j].astype(int))
        return out


def prior_predictions(train_label_lists: list[list[str]], n: int) -> dict:
    """Constant prediction: the most frequent label set; scores = prevalence."""
    from collections import Counter
    sets = Counter(tuple(sorted(ls)) for ls in train_label_lists)
    top = sets.most_common(1)[0][0]
    prev = np.zeros(K)
    for ls in train_label_lists:
        for t in ls:
            prev[c3lib.TOPIC_INDEX[t]] += 1
    prev /= max(len(train_label_lists), 1)
    pred = np.zeros((n, K), bool)
    for t in top:
        pred[:, c3lib.TOPIC_INDEX[t]] = True
    primary = np.full(n, c3lib.TOPIC_INDEX[top[0]])
    S = np.tile(prev, (n, 1))
    return {"scores": S, "pred": pred, "primary": primary, "label_set": list(top)}


def legacy_nb_predict(texts: list[str]) -> list[str | None]:
    """Top-1 of the production NB mapped to a topic id (None for 'news' or anything unmapped)."""
    from research.stage_c.evaluate import LEGACY_TO_TOPIC
    models = c3lib.REPO / "models"
    clf = joblib.load(models / "content_classifier.pkl")
    vec = joblib.load(models / "tfidf_vectorizer.pkl")
    pred = clf.predict(vec.transform(texts))
    return [LEGACY_TO_TOPIC.get(str(p).strip().lower()) for p in pred]


def train_tfidf(cfg: dict, lang: str, train_texts: list[str], train_y: np.ndarray,
                dev_texts: list[str], dev_gold: np.ndarray, dev_folds: np.ndarray) -> tuple[TfidfLR, dict]:
    """Fit vectoriser once, pick C by out-of-fold dev macro-F1, return the chosen model + log."""
    from research.stage_c import thresholds as th
    from research.stage_c.evaluate import counts, f1_from
    t0 = time.time()
    base = TfidfLR(C_GRID[0], cfg["seed"]).fit(train_texts, train_y)
    Xtr = base.transform(train_texts)
    Xdev = base.transform(dev_texts)
    log = {"lang": lang, "n_train": len(train_texts), "n_features": int(Xtr.shape[1]), "C_scores": {}}
    best, best_f = None, -1.0
    ev = dev_gold.sum(0) >= cfg["evaluation"]["m_lang"]
    for C in C_GRID:
        m = base if C == C_GRID[0] else base.refit_C(C, Xtr, train_y)
        raw = m.raw_from_X(Xdev)
        res = th.crossfit(raw, dev_gold, dev_folds, cfg["post"])
        tp, fp, fn = counts(dev_gold, res["pred"])
        f = float(f1_from(tp, fp, fn)[ev].mean()) if ev.any() else 0.0
        log["C_scores"][str(C)] = round(f, 4)
        if f > best_f:
            best, best_f = m, f
    log.update({"C": best.C, "seconds": round(time.time() - t0, 1)})
    return best, log


def save_tfidf(model: TfidfLR, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_tfidf(path: Path) -> TfidfLR:
    return joblib.load(path)
