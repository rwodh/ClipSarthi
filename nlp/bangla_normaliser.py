"""
Loads the vendored text normaliser v1.0.2 that both Bangla CNNs were trained with.

The two files under nlp/vendor/normaliser_v1_0_2/ are byte-identical copies of the frozen
research files. They are loaded by path, unchanged: m2_numparse is registered first under its
flat name, which is the fallback import that m2_common already contains. The loader refuses
to run if either file differs from the frozen hash (line endings are ignored), because a
changed normaliser would silently change what the CNNs see. Must not import streamlit.
"""

import hashlib
import importlib.util
import sys
from functools import lru_cache

from config import NORMALISER_DIR, NORMALISER_SHA256


def file_hash(path) -> str:
    """SHA-256 of a file with CRLF read as LF (the frozen files are LF; a Windows checkout may not be)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_vendored_files() -> None:
    for name, expected in NORMALISER_SHA256.items():
        actual = file_hash(NORMALISER_DIR / name)
        if actual != expected:
            raise RuntimeError(
                f"The vendored normaliser file {name} differs from the frozen version "
                f"({actual[:12]} instead of {expected[:12]}); the Bangla models need it unchanged."
            )


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, NORMALISER_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _normaliser():
    verify_vendored_files()
    _load_module("m2_numparse")        # m2_common falls back to this flat import
    return _load_module("m2_common")


def normalise_strict(text) -> str:
    """The strict view of the frozen normaliser, the input format of both Bangla CNNs."""
    return _normaliser().normalise(text, "strict")


def normaliser_version() -> str:
    return _normaliser().NORMALISER_VERSION
