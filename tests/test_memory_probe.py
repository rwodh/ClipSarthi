"""The memory probe of scripts/check_bangla_memory.py must actually measure (an earlier version returned 0.0 on Windows)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_bangla_memory as probe  # noqa: E402


def test_the_probe_sees_a_known_allocation():
    # Compare the CURRENT working set before and after: the peak is a high-water mark of the whole process, so an earlier test that
    # happened to push it up would make "peak >= before + 250" fail without the probe being wrong (it did, in a full-suite run).
    _, before_current = probe.working_set_mb()
    block = bytearray(300 * 1024 * 1024)
    for i in range(0, len(block), 4096):          # touch every page so it is resident
        block[i] = 1
    peak, current = probe.working_set_mb()

    assert before_current > 5
    assert current >= before_current + 250 and peak >= current
    del block


def test_peak_commit_is_reported_on_windows_and_none_elsewhere():
    value = probe.peak_commit_mb()

    assert (value is None) if sys.platform != "win32" else (value is not None and value > 5)
