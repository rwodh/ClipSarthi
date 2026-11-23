"""
Experimental Bangla sentiment and topic: two small character-level CNNs trained from scratch
(research/m2, P3 amendment 2). Sentiment: BanglaMUSE (2 classes, CC BY 4.0). Topic:
SIB-Fleurs (7 classes, CC BY-SA 4.0). Both were trained on single read sentences, never on
video transcripts, and are shown to the user as Experimental with their confidence.

How a transcript is classified: every speech segment's text is normalised (frozen strict
normaliser), split at word boundaries into pieces no longer than the model's maximum input
length, and every piece is classified (the three seed models' probabilities averaged). The
transcript's probabilities are the character-length-weighted average of all pieces'
probabilities. Must not import the research package (it is not part of the app).
"""

import json
from dataclasses import dataclass

import numpy as np
import streamlit as st

from config import BANGLA_SENTIMENT_DIR, BANGLA_TOPIC_DIR
from nlp.bangla_normaliser import normalise_strict
from utils.logger import get_logger

logger = get_logger(__name__)

# Fixed by the saved weights (research/m2/p3_cnn.py); changing any of these breaks them.
PAD, UNK = 0, 1
EMBEDDING, FILTERS, WIDTHS, DROPOUT = 32, 64, (3, 5, 7), 0.5
BATCH = 512


def _build_network(vocab_size: int, n_classes: int):
    import torch
    from torch import nn

    class CharCNN(nn.Module):
        """Embedding, three parallel same-padded convolutions, global max over the valid positions, linear."""

        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size + 2, EMBEDDING, padding_idx=PAD)
            self.convs = nn.ModuleList([nn.Conv1d(EMBEDDING, FILTERS, w, padding=(w - 1) // 2) for w in WIDTHS])
            self.dropout = nn.Dropout(DROPOUT)
            self.out = nn.Linear(FILTERS * len(WIDTHS), n_classes)

        def forward(self, ids, lengths):
            x = self.embedding(ids).transpose(1, 2)
            valid = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).unsqueeze(1).to(x.dtype)
            pooled = [(torch.relu(c(x)) * valid).max(dim=-1).values for c in self.convs]
            return self.out(self.dropout(torch.cat(pooled, dim=1)))

    return CharCNN()


@dataclass
class BanglaModel:
    name: str
    labels: list
    max_length: int
    vocab: dict
    networks: list
    licence: str
    dataset: str
    calibration: dict | None = None      # {"temperature": T, "threshold": t, ...} from calibration.json; None until calibrated


def load_model(directory) -> BanglaModel:
    """Load a saved app model folder (config.json, vocab.json and one .pt file per seed). Strict: any mismatch raises."""
    import torch

    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    chars = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))["chars"]
    vocab = {c: i + 2 for i, c in enumerate(chars)}
    networks = []
    for seed in cfg["seeds"]:
        net = _build_network(len(vocab), len(cfg["labels"]))
        net.load_state_dict(torch.load(directory / f"seed{seed}.pt", map_location="cpu", weights_only=True))
        networks.append(net.eval())
    calibration = None
    if (directory / "calibration.json").exists():
        calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    return BanglaModel(directory.name, cfg["labels"], cfg["max_length"], vocab, networks, cfg["licence"], cfg["dataset"], calibration)


@st.cache_resource
def load_sentiment_model() -> BanglaModel:
    return load_model(BANGLA_SENTIMENT_DIR)


@st.cache_resource
def load_topic_model() -> BanglaModel:
    return load_model(BANGLA_TOPIC_DIR)


def split_pieces(text: str, max_length: int) -> list[str]:
    """Split normalised text at word boundaries into pieces of at most ``max_length`` characters.
    A single word longer than that is cut into pieces of ``max_length`` characters."""
    pieces, current = [], ""
    for word in text.split():
        if len(word) > max_length:
            if current:
                pieces.append(current)
                current = ""
            pieces += [word[i:i + max_length] for i in range(0, len(word), max_length)]
            continue
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_length:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def piece_logits(model: BanglaModel, pieces: list[str]) -> np.ndarray:
    """(n_seeds, n_pieces, n_classes) float32 logits of the model's seed networks, before any softmax."""
    import torch

    ids = torch.zeros((len(pieces), model.max_length), dtype=torch.long)
    lengths = torch.zeros(len(pieces), dtype=torch.long)
    for i, piece in enumerate(pieces):
        row = [model.vocab.get(c, UNK) for c in piece[:model.max_length]]
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        lengths[i] = len(row)
    runs = []
    with torch.inference_mode():
        for net in model.networks:
            runs.append(torch.cat([net(ids[i:i + BATCH], lengths[i:i + BATCH]) for i in range(0, len(pieces), BATCH)]).numpy())
    return np.stack(runs)


def piece_probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """(n_pieces, n_classes): the mean over seeds of softmax(logits / temperature). With temperature 1.0 this is exactly the
    uncalibrated value (dividing float32 logits by 1.0 changes nothing)."""
    import torch

    if not (isinstance(temperature, (int, float)) and np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be a positive number, got {temperature!r}")
    probs = torch.softmax(torch.from_numpy(logits) / float(temperature), dim=-1).numpy().astype(np.float64)
    return np.mean(probs, axis=0)


def aggregate(logits: np.ndarray, lengths, temperature: float = 1.0) -> np.ndarray:
    """(n_classes,): the character-length-weighted average of the pieces' probabilities. The one place the transcript-level
    probabilities are computed; the app and the A7 evaluation both use it."""
    probs = piece_probabilities(logits, temperature)
    weights = np.asarray(lengths, dtype=np.float64)
    return (probs * weights[:, None]).sum(axis=0) / weights.sum()


def predict_pieces(model: BanglaModel, pieces: list[str], temperature: float = 1.0) -> np.ndarray:
    """(n_pieces, n_classes): probabilities averaged over the model's seed networks."""
    return piece_probabilities(piece_logits(model, pieces), temperature)


def prepare(model: BanglaModel, segment_texts: list[str]) -> list[str]:
    """Every segment normalised (frozen strict normaliser) and split into pieces of at most the model's input length."""
    pieces = []
    for text in segment_texts:
        pieces += split_pieces(normalise_strict(text), model.max_length)
    return pieces


def classify(model: BanglaModel, segment_texts: list[str], temperature=None, threshold=None) -> dict:
    """Probabilities for a whole transcript. ``temperature`` and ``threshold`` default to the model's calibration.json (temperature 1.0
    and no threshold when there is none). ``confidence`` is the display value; ``confidence_raw`` is the same number unrounded, as a
    fraction, and is what ``abstain`` compares with the threshold: abstain when it is below the threshold."""
    calibration = model.calibration or {}
    temperature = temperature if temperature is not None else calibration.get("temperature", 1.0)
    threshold = threshold if threshold is not None else calibration.get("threshold")
    pieces = prepare(model, segment_texts)
    if not pieces:
        return {"success": False, "error": "no text to classify"}
    mean = aggregate(piece_logits(model, pieces), [len(p) for p in pieces], temperature)
    order = np.argsort(-mean, kind="stable")
    top = float(mean[order[0]])
    return {
        "success":         True,
        "label":           model.labels[int(order[0])],
        "confidence":      round(top * 100, 1),
        "confidence_raw":  top,
        "temperature":     temperature,
        "threshold":       threshold,
        "abstain":         threshold is not None and bool(top < threshold),
        "top_predictions": [{"category": model.labels[int(i)], "confidence": round(float(mean[i]) * 100, 1)} for i in order],
        "pieces":          len(pieces),
    }


def analyze_bangla(segment_texts: list[str]) -> dict:
    """Experimental sentiment and topic for a Bangla transcript, given its speech segments' texts."""
    sentiment_model, topic_model = load_sentiment_model(), load_topic_model()
    sentiment = classify(sentiment_model, segment_texts)
    topic = classify(topic_model, segment_texts)
    if not (sentiment["success"] and topic["success"]):
        return {"success": False, "error": "no text to classify"}
    return {
        "success":   True,
        "status":    "Experimental",
        "segments":  len(segment_texts),
        "sentiment": {**sentiment, "model": sentiment_model.name, "licence": sentiment_model.licence, "calibration": sentiment_model.calibration},
        "topic":     {**topic, "model": topic_model.name, "licence": topic_model.licence, "calibration": topic_model.calibration},
    }
