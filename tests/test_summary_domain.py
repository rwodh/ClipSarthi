"""
Every category the saved classifier can predict has an explicit summariser
domain, so a new class cannot silently fall through to the defaults.
"""

import joblib

from config import MODELS_DIR
from summarization.summarizer import (
    _CATEGORY_TO_DOMAIN,
    _DEFAULT_CONFIG,
    _get_config,
)


def test_every_classifier_class_is_mapped():
    clf = joblib.load(MODELS_DIR / "content_classifier.pkl")

    for category in clf.classes_:
        assert str(category).lower() in _CATEGORY_TO_DOMAIN


def test_classifier_categories_map_as_expected():
    expected = {
        "education":     "education",
        "entertainment": "entertainment",
        "news":          "news",
        "sports":        "entertainment",
        "technology":    None,
    }

    assert {key: _CATEGORY_TO_DOMAIN[key] for key in expected} == expected


def test_no_domain_uses_the_default_config():
    assert _get_config(None) is _DEFAULT_CONFIG
