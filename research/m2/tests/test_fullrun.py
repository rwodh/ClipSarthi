"""Tests for the P2 full-run support: scopes, decision check, time budget, environment record,
quota gate, kernel builder, output verification, bootstrap and the decoding-confirmation rule.
No models, no network, no real audio."""
import collections
import hashlib
import json
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from research.m2 import freeze_record, fullrun as fr, fullrun_local as fl, m2_common as mc, pilot

ROOT = Path(__file__).resolve().parents[3]
P1 = ROOT / "research" / "outputs" / "m2" / "p1"
P2 = ROOT / "research" / "outputs" / "m2" / "p2_pilot"
NOTEBOOK = fl.NOTEBOOK


@pytest.fixture(scope="module")
def manifest():
    return pilot.read_manifest(P1 / "manifest.csv")


@pytest.fixture(scope="module")
def ids():
    return fr.read_ids(P2 / "pilot_clips.csv"), fr.read_ids(P1 / "excluded_over_30s.csv")


# ------------------------------------------------------------------------- scopes
def test_scope_sizes_are_the_pinned_ones_and_overlap_nothing(manifest, ids):
    pilot_ids, excluded = ids
    seen = {}
    for (scope, ds), n in fr.EXPECTED_COUNTS.items():
        clips = fr.scope_clips(manifest, scope, ds, pilot_ids, excluded)
        assert len(clips) == n, (scope, ds)
        fr.check_scope(clips, scope, ds, pilot_ids, excluded)
        seen[(scope, ds)] = {c["recording_id"] for c in clips}
    assert seen[("confirm", None)] == seen[("confirm", fr.BM)] | seen[("confirm", fr.SIB)]
    assert seen[("test", None)] == seen[("test", fr.BM)] | seen[("test", fr.SIB)]
    assert not seen[("confirm", None)] & seen[("test", None)]
    assert not seen[("confirm", None)] & set(pilot_ids)
    assert not seen[("test", None)] & set(excluded)
    assert len(pilot_ids) + len(seen[("confirm", None)]) == 369      # all of asr_dev


def test_the_two_scopes_use_asr_dev_as_the_owner_decided(manifest, ids):
    pilot_ids, excluded = ids
    assert all(int(c["asr_dev"]) == 1 for c in fr.scope_clips(manifest, "confirm", None, pilot_ids, excluded))
    test = fr.scope_clips(manifest, "test", None, pilot_ids, excluded)
    assert not any(int(c["asr_dev"]) for c in test)
    assert all(int(c["asr_dev"]) == 0 for c in test)
    assert max(float(c["duration_s"]) for c in test) <= 30.0
    assert [c["recording_id"] for c in test] == sorted(c["recording_id"] for c in test)


def test_pinned_hash_of_the_excluded_list():
    assert fr.EXCLUDED_SHA256 == hashlib.sha256((P1 / "excluded_over_30s.csv").read_bytes()).hexdigest()
    assert len(fr.read_ids(P1 / "excluded_over_30s.csv")) == 8


def test_check_scope_refuses_a_contaminated_scope(manifest, ids):
    pilot_ids, excluded = ids
    test = fr.scope_clips(manifest, "test", fr.SIB, pilot_ids, excluded)
    by_id = {r["recording_id"]: r for r in manifest}
    with pytest.raises(RuntimeError, match="expected 2004"):
        fr.check_scope(test[:-1], "test", fr.SIB, pilot_ids, excluded)
    with pytest.raises(RuntimeError, match="excluded"):
        fr.check_scope(test[:-1] + [by_id[excluded[0]]], "test", fr.SIB, pilot_ids, excluded)
    dev = next(r for r in manifest if r["dataset"] == fr.SIB and int(r["asr_dev"]) == 1)
    with pytest.raises(RuntimeError, match="asr_dev"):
        fr.check_scope(test[:-1] + [dev], "test", fr.SIB, pilot_ids, excluded)
    confirm = fr.scope_clips(manifest, "confirm", fr.SIB, pilot_ids, excluded)
    with pytest.raises(RuntimeError, match="pilot clip"):
        fr.check_scope(confirm[:-1] + [by_id[pilot_ids[0]] if by_id[pilot_ids[0]]["dataset"] == fr.SIB
                                      else next(by_id[i] for i in pilot_ids if by_id[i]["dataset"] == fr.SIB)],
                       "confirm", fr.SIB, pilot_ids, excluded)
    long = dict(test[0], duration_s="30.5")
    with pytest.raises(RuntimeError, match="30 s"):
        fr.check_scope([long] + test[1:], "test", fr.SIB, pilot_ids, excluded)


def test_every_run_has_the_owners_schedule_and_decoding():
    assert fr.DECODING == {"openai/whisper-base": "greedy", "openai/whisper-large-v3-turbo": "beam5",
                           "arijitx/wav2vec2-xls-r-300m-bengali": "ctc_greedy",
                           "bangla-speech-processing/BanglaASR": "beam5", "openai/whisper-large-v3": "beam5"}
    week1 = {t for t, r in fr.RUNS.items() if r["week"] == 1}
    assert week1 == {"c1_confirm", "t1_base", "t2_turbo", "t3_xlsr", "t4_banglaasr"}
    lv3 = {t: r for t, r in fr.RUNS.items() if r["week"] == 2}
    assert {r["dataset"] for r in lv3.values()} == {fr.BM, fr.SIB}                 # large-v3 split by dataset
    assert all(list(r["plan"]) == ["openai/whisper-large-v3"] for r in lv3.values())
    confirm = fr.RUNS["c1_confirm"]
    assert confirm["scope"] == "confirm"
    assert set(confirm["plan"]) == {"openai/whisper-base", "openai/whisper-large-v3-turbo",
                                    "bangla-speech-processing/BanglaASR", "openai/whisper-large-v3"}
    assert all(cfgs == ["greedy", "beam5"] for cfgs in confirm["plan"].values())
    for tag, r in fr.RUNS.items():
        if r["scope"] == "test":
            assert all(cfgs == [fr.DECODING[m]] for m, cfgs in r["plan"].items()), tag
        assert fr.kernel_slug(tag) == fl.kernel_title(tag).lower().replace(" ", "-")   # Kaggle derives the slug from the title


def test_expected_keys():
    clips = [{"recording_id": "a"}, {"recording_id": "b"}]
    assert fr.expected_keys(clips, {"m": ["x", "y"]}) == {("m", c, r) for c in "xy" for r in "ab"}


# ---------------------------------------------------------------- decoding decision
def test_a_test_kernel_needs_the_confirmed_decision(tmp_path):
    assert fr.check_decoding_decision(tmp_path / "none.json", "c1_confirm") == {"needed": False}
    with pytest.raises(RuntimeError, match="missing"):
        fr.check_decoding_decision(tmp_path / "none.json", "t2_turbo")
    p = tmp_path / "decoding_decision.json"
    p.write_text(json.dumps({"confirmed": False, "decoding": fr.DECODING}))
    with pytest.raises(RuntimeError, match="confirmed: true"):
        fr.check_decoding_decision(p, "t2_turbo")
    p.write_text(json.dumps({"confirmed": True, "decoding": {**fr.DECODING, "openai/whisper-large-v3-turbo": "beam7"}}))
    with pytest.raises(RuntimeError, match="not one of"):
        fr.check_decoding_decision(p, "t2_turbo")
    p.write_text(json.dumps({"confirmed": True, "decoding": {**fr.DECODING, "arijitx/wav2vec2-xls-r-300m-bengali": "greedy"}}))
    with pytest.raises(RuntimeError):
        fr.check_decoding_decision(p, "t3_xlsr")
    p.write_text(json.dumps({"confirmed": True, "decoding": fr.DECODING}))
    for tag, r in fr.RUNS.items():
        assert fr.check_decoding_decision(p, tag)["needed"] == (r["scope"] == "test")


def test_plan_for_takes_the_config_from_the_decision_for_test_runs_only():
    proposal = {**fr.DECODING}
    changed = {**fr.DECODING, "openai/whisper-large-v3-turbo": "greedy", "bangla-speech-processing/BanglaASR": "greedy"}
    assert fr.plan_for("t2_turbo") == {"openai/whisper-large-v3-turbo": ["beam5"]}
    assert fr.plan_for("t2_turbo", proposal) == {"openai/whisper-large-v3-turbo": ["beam5"]}
    assert fr.plan_for("t2_turbo", changed) == {"openai/whisper-large-v3-turbo": ["greedy"]}
    assert fr.plan_for("t4_banglaasr", changed) == {"bangla-speech-processing/BanglaASR": ["greedy"]}
    assert fr.plan_for("t3_xlsr", changed) == {"arijitx/wav2vec2-xls-r-300m-bengali": ["ctc_greedy"]}
    both = fr.plan_for("c1_confirm", changed)                        # the confirmation always runs both configs
    assert all(cfgs == ["greedy", "beam5"] for cfgs in both.values())
    assert fr.plan_for("t5_lv3_sib", changed) == {"openai/whisper-large-v3": ["beam5"]}


# --------------------------------------------------------------------- time budget
def test_time_budget_stops_a_run_cleanly_and_the_next_run_finishes_it(tmp_path):
    now = [0.0]
    clock = lambda: now[0]                              # noqa: E731
    clips = [{"recording_id": f"r{i}", "dataset": "d", "duration_s": "2.0"} for i in range(10)]

    def transcribe(clip):
        now[0] += 10.0
        return {"hypothesis": "x", "seconds": 0.1}

    with pilot.open_results(tmp_path / "r.jsonl") as store:
        with pytest.raises(pilot.DeliberateInterrupt, match="time budget"):
            pilot.run_clips(store, "m", "c", clips, transcribe, "run1", fr.TimeBudget(35, clock))
        assert len(store.records) == 4                                   # 10, 20, 30, 40 s: checked before each clip
    with pilot.open_results(tmp_path / "r.jsonl") as store:
        stats = pilot.run_clips(store, "m", "c", clips, transcribe, "run2", fr.TimeBudget(None, clock))
        assert stats == {"skipped": 4, "ran": 6}
        assert store.verify({("m", "c", c["recording_id"]) for c in clips})["ok"]


# --------------------------------------------------------------------- environment
def test_image_markers_keep_the_image_and_drop_secrets_and_user_names():
    env = {"KAGGLE_URL_BASE": "https://www.kaggle.com", "KAGGLE_USER_SECRETS_TOKEN": "abc", "KAGGLE_USERNAME": "someone",
           "KAGGLE_DATA_PROXY_TOKEN": "t", "GIT_COMMIT": "deadbeef", "BUILD_DATE": "2026-10-01", "HOME": "/root",
           "CUDA_VERSION": "13.0.1", "KAGGLE_KEY": "k", "PATH": "/bin", "MY_API_KEY": "x"}
    out = fr.image_markers(env)
    assert out == {"BUILD_DATE": "2026-10-01", "CUDA_VERSION": "13.0.1", "GIT_COMMIT": "deadbeef",
                   "KAGGLE_URL_BASE": "https://www.kaggle.com"}
    assert "abc" not in json.dumps(out)


def _env(**over):
    base = {"python": "3.13.16", "os": "Ubuntu 22.04", "torch_cuda": "13.0", "cudnn": "9", "gpu": "Tesla T4",
            "driver": "580", "pip_freeze_sha256": "aa", "image": {"GIT_COMMIT": "g1", "BUILD_DATE": "d1"},
            "packages": {"torch": "2.11.0+cu130", "transformers": "5.20.2", "numpy": "2.0"}}
    base.update(over)
    return base


def test_compare_environments_names_every_change():
    assert fr.compare_environments(_env(), _env()) == []
    changed = _env(python="3.14.0", packages={"torch": "2.12.0", "transformers": "5.20.2", "numpy": "2.0"},
                   image={"GIT_COMMIT": "g2", "BUILD_DATE": "d1"})
    got = {c["key"]: (c["was"], c["now"]) for c in fr.compare_environments(_env(), changed)}
    assert got == {"python": ("3.13.16", "3.14.0"), "packages.torch": ("2.11.0+cu130", "2.12.0"),
                   "image.GIT_COMMIT": ("g1", "g2")}


def test_the_pilot_environment_is_compared_only_where_it_recorded_something():
    old = json.loads((P2 / "environment.json").read_text())
    ref = fr.from_pilot_environment(old)
    assert ref["packages"] == {"torch": old["torch"], "transformers": old["transformers"]}
    same = _env(python=old["python"], torch_cuda=old["cuda"], gpu=old["gpu"],
                packages={"torch": old["torch"], "transformers": old["transformers"]})
    assert fr.environment_flags(same, {"pilot": ref}) == {"pilot": []}
    newer = _env(python=old["python"], torch_cuda=old["cuda"], gpu=old["gpu"],
                 packages={"torch": old["torch"], "transformers": "5.21.0"})
    flags = fr.environment_flags(newer, {"pilot": ref})
    assert [c["key"] for c in flags["pilot"]] == ["packages.transformers"]


def test_collect_environment_with_a_fake_torch(monkeypatch):
    fake = types.SimpleNamespace(
        version=types.SimpleNamespace(cuda="13.0"),
        backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 91000)),
        cuda=types.SimpleNamespace(get_device_name=lambda i: "Tesla T4", device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(fr, "_run", lambda cmd, timeout=60: "580.1\n")
    env = fr.collect_environment("cuda", "a==1\nb==2\n", {"GIT_COMMIT": "x", "KAGGLE_USER_SECRETS_TOKEN": "s"})
    assert env["gpu"] == "Tesla T4" and env["driver"] == "580.1" and env["cudnn"] == "91000"
    assert env["pip_freeze_sha256"] == hashlib.sha256(b"a==1\nb==2\n").hexdigest() and env["pip_freeze_lines"] == 2
    assert env["image"] == {"GIT_COMMIT": "x"}
    assert set(env["packages"]) == set(fr.KEY_PACKAGES)
    cpu = fr.collect_environment("cpu", None, {})
    assert cpu["gpu"] is None and cpu["driver"] is None and cpu["pip_freeze_sha256"] is None


# ---------------------------------------------------------------- quota and estimates
QUOTA = """resource  used   remaining  total   refreshAt
--------  -----  ---------  ------  -------------------------
GPU       1.32h  28.68h     30.00h  2026-11-21T00:00:00+00:00
TPU       0.00h  20.00h     20.00h  2026-11-21T00:00:00+00:00
"""


def test_quota_parse_and_gate():
    q = fl.parse_quota(QUOTA)
    assert q["GPU"] == {"used": 1.32, "remaining": 28.68, "total": 30.0, "refresh_at": "2026-11-21T00:00:00+00:00"}
    with pytest.raises(ValueError):
        fl.parse_quota("nothing")
    assert fl.quota_gate(10.0, 8.9)["go"] is True and fl.quota_gate(10.0, 9.0)["go"] is False      # strictly more than estimate + 1 h
    assert fl.quota_gate(10.0, 9.5)["needed_h"] == 10.5


def test_estimates_follow_the_pilot_rates(manifest):
    rtf = fl.pilot_rtf()
    est = fl.estimate_run("t4_banglaasr", rtf, manifest)
    assert est["clips"] == 5756
    assert est["decode_hours"] == pytest.approx(sum(
        rtf[("bangla-speech-processing/BanglaASR", "beam5", ds)] * h for ds, h in est["audio_hours"].items()), rel=1e-3)
    assert est["estimate_hours"] == pytest.approx(est["decode_hours"] + fl.OVERHEAD_H, abs=1e-3)
    assert est["time_budget_s"] > est["decode_hours"] * 3600 * 1.4                 # room for a slower session
    # the owner's week 1 must fit in what is left (28.68 h) with margin
    total = sum(fl.estimate_run(t, rtf, manifest)["estimate_hours"] for t, r in fr.RUNS.items() if r["week"] == 1)
    assert total + len([1 for r in fr.RUNS.values() if r["week"] == 1]) < 28.68


def test_a_greedy_decision_lowers_the_estimate(manifest):
    rtf = fl.pilot_rtf()
    greedy = {**fr.DECODING, "bangla-speech-processing/BanglaASR": "greedy"}
    beam = fl.estimate_run("t4_banglaasr", rtf, manifest)
    cheap = fl.estimate_run("t4_banglaasr", rtf, manifest, greedy)
    assert "BanglaASR|greedy" in next(iter(cheap["decode_hours_by_config"]))
    assert cheap["estimate_hours"] < beam["estimate_hours"]


# ----------------------------------------------------------------------- kernel builder
def test_build_kernel_rewrites_only_the_settings(tmp_path):
    meta = fl.build_kernel("t2_turbo", tmp_path, time_budget_s=12643)
    nb = json.loads((tmp_path / NOTEBOOK.name).read_text(encoding="utf-8"))
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "RUN_TAG" in "".join(c["source"]))
    assert 'RUN_TAG = "t2_turbo"' in src and "SMOKE = False" in src and "TIME_BUDGET_S = 12643" in src
    assert "STOP_AFTER_NEW = None" in src and 'INTERRUPT_MODE = "crash"' in src
    orig = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    changed = [i for i, (a, b) in enumerate(zip(orig["cells"], nb["cells"])) if a != b]
    assert len(changed) == 1
    assert meta == json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "rwoddh/clipsarthi-m2-03-t2-turbo" and meta["enable_gpu"] is True
    assert meta["dataset_sources"] == [fl.CODE_DATASET] and meta["kernel_sources"] == [fl.NB01_KERNEL]
    smoke = fl.build_kernel("t2_turbo", tmp_path / "s", smoke=True, state_dataset="rwoddh/state-x")
    assert smoke["enable_gpu"] is False and smoke["id"].endswith("-smoke") and smoke["dataset_sources"][-1] == "rwoddh/state-x"


def test_notebook_is_valid_and_pins_the_frozen_hashes():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    import ast
    ast.parse(code.replace("%pip", "pass  #"))
    rec = json.loads((ROOT / "research" / "m2" / "FREEZE_RECORD.json").read_text(encoding="utf-8"))
    text = json.dumps(rec)
    for name in ("manifest", "m2_common", "m2_numparse", "pilot_clips", "excluded_over_30s"):
        assert f'"{name}": "' in code
    assert "819d2cfad3121577d772675972ab272094d2716af26d40ed9012a6ffb991a62a" in text and \
        "819d2cfad3121577d772675972ab272094d2716af26d40ed9012a6ffb991a62a" in code
    assert pilot.sha256_file(P2 / "pilot_clips.csv") in code and fr.EXCLUDED_SHA256 in code
    assert pilot.sha256_file(P1 / "manifest.csv") in code
    meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["code_file"] == NOTEBOOK.name and meta["enable_gpu"] is True
    for needle in ("check_prompt", "check_frozen_inputs", "verify(expected)", "CUDA_VISIBLE_DEVICES", "empty_cache"):
        assert needle in code


# --------------------------------------------------------------------- verification
def _fake_results(manifest, tag, hyp=lambda r, cfg: r["reference"]):
    run = fr.RUNS[tag]
    out = []
    for c in fl.scope_of(tag, manifest):
        for m, cfgs in run["plan"].items():
            for cfg in cfgs:
                out.append({"model": m, "config": cfg, "recording_id": c["recording_id"], "dataset": c["dataset"],
                            "hypothesis": hyp(c, cfg), "seconds": 0.5, "audio_seconds": float(c["duration_s"])})
    return out


def test_verify_outputs_catches_missing_duplicate_unexpected_and_wrong_scope(manifest):
    res = _fake_results(manifest, "t3_xlsr")
    assert fl.verify_outputs(res, "t3_xlsr", manifest)["ok"]
    assert fl.verify_outputs(res[:-1], "t3_xlsr", manifest)["missing"]
    dup = fl.verify_outputs(res + [res[0]], "t3_xlsr", manifest)
    assert dup["duplicates"] and not dup["ok"]
    dev = next(r for r in manifest if int(r["asr_dev"]) == 1 and r["dataset"] == fr.BM)
    bad = fl.verify_outputs(res + [dict(res[0], recording_id=dev["recording_id"], dataset=dev["dataset"],
                                        audio_seconds=float(dev["duration_s"]))], "t3_xlsr", manifest)
    assert bad["unexpected"] and bad["asr_dev_records"] == 1 and not bad["ok"]
    excluded = fr.read_ids(P1 / "excluded_over_30s.csv")[0]
    bad = fl.verify_outputs(res + [dict(res[0], recording_id=excluded, dataset=fr.SIB, audio_seconds=30.66)], "t3_xlsr", manifest)
    assert bad["excluded_records"] == 1 and not bad["ok"]
    wrong_dur = [dict(res[0], audio_seconds=1.0)] + res[1:]
    assert fl.verify_outputs(wrong_dur, "t3_xlsr", manifest)["problems"]
    nohyp = [dict(res[0], hypothesis=None)] + res[1:]
    assert not fl.verify_outputs(nohyp, "t3_xlsr", manifest)["ok"]


# ------------------------------------------------------------------------- bootstrap
def test_group_bootstrap_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    mat = np.column_stack([rng.integers(0, 6, 200), np.full(200, 10), rng.integers(0, 12, 200), np.full(200, 40),
                           rng.integers(0, 10, 200), np.full(200, 35)]).astype(float)
    a, b = fl.group_bootstrap(mat, 2000, 7), fl.group_bootstrap(mat, 2000, 7)
    assert a == b and fl.group_bootstrap(mat, 2000, 8) != a
    r = fl.rates(mat)
    for k in ("wer", "cer", "cer_grapheme"):
        assert a[k][0] <= r[k] <= a[k][1]


def test_paired_bootstrap_sign_and_zero():
    a = np.column_stack([np.full(100, 4.0), np.full(100, 10.0), np.full(100, 8.0), np.full(100, 40.0), np.zeros(100), np.ones(100)])
    b = a.copy()
    b[:, 0] = 3.0
    d = fl.paired_group_bootstrap(a, b, 1000, 3)
    assert d["wer"]["difference"] == pytest.approx(-0.1) and d["wer"]["ci95"][1] < 0
    same = fl.paired_group_bootstrap(a, a, 1000, 3)
    assert same["wer"]["difference"] == 0 and same["wer"]["ci95"] == [0.0, 0.0]


# ------------------------------------------------------- the decoding-confirmation rule
def _confirmation_results(manifest, beam5_better: dict):
    """Greedy writes the reference with its first word dropped; beam5 does the same unless it is the better one."""
    def hyp(c, cfg, model):
        words = c["reference"].split()
        worse = " ".join(words[1:]) if len(words) > 1 else ""
        better = c["reference"]
        if cfg == "greedy":
            return worse
        return better if beam5_better[model] else " ".join(words[2:]) if len(words) > 2 else ""
    out = []
    for c in fl.scope_of("c1_confirm", manifest):
        for m, cfgs in fr.RUNS["c1_confirm"]["plan"].items():
            for cfg in cfgs:
                out.append({"model": m, "config": cfg, "recording_id": c["recording_id"], "dataset": c["dataset"],
                            "hypothesis": hyp(c, cfg, m), "seconds": 0.5, "audio_seconds": float(c["duration_s"])})
    return out


def test_confirmation_applies_the_interval_rule(manifest):
    pilot_results = [r for r in pilot_results_cached() if r["config"] in ("greedy", "beam5")]
    turbo, base = "openai/whisper-large-v3-turbo", "openai/whisper-base"
    good = {m: m != base for m in fr.WHISPER_IDS}          # beam5 clearly better except for base (worse there)
    conf = fl.confirmation(_confirmation_results(manifest, good), pilot_results, manifest, draws=300)
    assert conf["confirmed"] and conf["reversed"] == [] and conf["changed_to_greedy"] == []
    assert all(e["confirmation"]["recordings"] == 319 for e in conf["models"].values())
    assert conf["final_decoding"] == fr.DECODING
    rec = fl.decision_record(conf, "abc")
    assert rec["decoding"] == fr.DECODING and rec["confirmed"] is True

    # beam5 significantly WORSE than greedy for a beam5 proposal: reversed, stop, no decision file
    bad = dict(good, **{turbo: False})
    conf = fl.confirmation(_confirmation_results(manifest, bad), pilot_results, manifest, draws=300)
    assert conf["reversed"] == [turbo] and not conf["confirmed"]
    with pytest.raises(ValueError):
        fl.decision_record(conf, "abc")
    # beam5 significantly better for the greedy proposal (base): reversed
    flip_base = dict(good, **{base: True})
    conf = fl.confirmation(_confirmation_results(manifest, flip_base), pilot_results, manifest, draws=300)
    assert conf["reversed"] == [base]
    md = fl.render_confirmation(conf)
    assert "REVERSED" in md and "Written before the confirmation run" in md


def test_an_interval_that_includes_zero_gives_greedy_without_stopping(manifest):
    pilot_results = [r for r in pilot_results_cached() if r["config"] in ("greedy", "beam5")]
    same = []
    for c in fl.scope_of("c1_confirm", manifest):
        for m, cfgs in fr.RUNS["c1_confirm"]["plan"].items():
            for cfg in cfgs:
                same.append({"model": m, "config": cfg, "recording_id": c["recording_id"], "dataset": c["dataset"],
                             "hypothesis": c["reference"], "seconds": 0.5, "audio_seconds": float(c["duration_s"])})
    conf = fl.confirmation(same, pilot_results, manifest, draws=200)
    assert conf["confirmed"] and conf["reversed"] == []
    assert conf["final_decoding"]["openai/whisper-base"] == "greedy"
    for m in ("openai/whisper-large-v3-turbo", "bangla-speech-processing/BanglaASR", "openai/whisper-large-v3"):
        assert conf["final_decoding"][m] == "greedy" and m in conf["changed_to_greedy"]
        assert conf["models"][m]["interval_includes_zero"] is True
    rec = fl.decision_record(conf, "x")
    assert rec["changed_to_greedy"] == conf["changed_to_greedy"] and rec["proposal"] == fr.DECODING
    assert "(changed)" in fl.render_confirmation(conf)


_PILOT = []


def pilot_results_cached():
    if not _PILOT:
        _PILOT.extend(json.loads(l) for l in (P2 / "pilot_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    return _PILOT


def test_rule_text_matches_what_the_code_does():
    for needle in ("strict-view", "319", "whole interval is below zero", "includes zero", "REVERSAL", "owner's addition"):
        assert needle in fl.RULE


# ------------------------------------------------------------- scoring and the report
def test_score_with_intervals_and_report_on_a_small_run(manifest):
    res = _fake_results(manifest, "t3_xlsr", hyp=lambda c, cfg: c["reference"])
    res = res[:300]                                  # the first 300 by recording_id: all BanglaMUSE
    iv = fl.score_with_intervals(res, manifest, draws=200)
    key = ("arijitx/wav2vec2-xls-r-300m-bengali", "ctc_greedy", "all", "strict")
    assert iv[key]["rates"]["wer"] == 0 and iv[key]["ci95"]["wer"] == [0.0, 0.0]
    scopes = {k[2] for k in iv}
    assert {"all", fr.BM} <= scopes
    spec = [s for s in pilot.MODELS if s["id"] == key[0]]
    rows = pilot.summarise(res, [], manifest, spec)
    repl = fl.replication_rows(res, manifest, iv)
    assert repl and repl[0]["within"] is False                              # perfect hypotheses are far from 0.276
    md = fl.render_test_report(["t3_xlsr"], rows, iv, {"t3_xlsr": {"records": len(res), "expected": len(res), "missing": [], "duplicates": [],
                               "unexpected": [], "asr_dev_records": 0, "excluded_records": 0, "empty_hypotheses": 0, "ok": True}},
                               {"t3_xlsr": _env()}, repl, ["note"])
    for needle in ("WER and CER, both views", "Primary WER", "Strict WER", "banglamuse", "replication", "Contamination",
                   "Software and hardware"):
        assert needle in md


# ------------------------------------------------- the notebook cells against a fake /kaggle tree
def _flac(path, seconds):
    sf.write(str(path), np.zeros(int(round(seconds * 16000)), dtype="float32"), 16000, format="FLAC")


def test_notebook_smoke_run_end_to_end_with_stub_models(tmp_path, monkeypatch, manifest, ids):
    """Executes the notebook's code cells with the paths pointed at a temporary tree and the model stubbed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("jiwer")
    pilot_ids, excluded = ids
    inp, work, temp = tmp_path / "input", tmp_path / "working", tmp_path / "temp"
    code_dir = inp / "datasets" / "u" / "code"
    audio_dir = inp / "notebooks" / "u" / "nb01"
    for d in (code_dir, audio_dir, work, temp):
        d.mkdir(parents=True)
    src = ROOT / "research" / "m2"
    for f in ("fullrun.py", "pilot.py", "pilot_asr.py", "m2_common.py", "m2_numparse.py"):
        (code_dir / f).write_bytes((src / f).read_bytes())
    (code_dir / "manifest.csv").write_bytes((P1 / "manifest.csv").read_bytes())
    (code_dir / "pilot_clips.csv").write_bytes((P2 / "pilot_clips.csv").read_bytes())
    (code_dir / "excluded_over_30s.csv").write_bytes((P1 / "excluded_over_30s.csv").read_bytes())
    (code_dir / "pilot_environment.json").write_bytes((P2 / "environment.json").read_bytes())
    (audio_dir / "audio_index.csv").write_text("recording_id\n")
    (audio_dir / "materialise_summary.json").write_text(json.dumps({"manifest_sha256": pilot.sha256_file(P1 / "manifest.csv"), "complete": True}))

    scope = fr.scope_clips(manifest, "confirm", None, pilot_ids, excluded)
    smoke = [c for ds in sorted({c["dataset"] for c in scope}) for c in [x for x in scope if x["dataset"] == ds][:3]]
    for ds, name in ((fr.BM, "audio_banglamuse.tar"), (fr.SIB, "audio_sib_fleurs_bn.tar")):
        with tarfile.open(audio_dir / name, "w") as tar:
            for c in smoke:
                if c["dataset"] == ds:
                    p = tmp_path / f"{c['recording_id']}.flac"
                    _flac(p, float(c["duration_s"]))
                    tar.add(p, arcname=f"audio/{ds}/{c['recording_id']}.flac")

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cells[0] = cells[0].replace("SMOKE = False", "SMOKE = True")
    code = "\n".join(c for c in cells).replace("%pip install -q jiwer regex", "pass")
    for old, new in (('Path("/kaggle/input")', repr(str(inp)).join(["Path(", ")"])),
                     ('Path("/kaggle/working")', repr(str(work)).join(["Path(", ")"])),
                     ('Path("/kaggle/temp")', repr(str(temp)).join(["Path(", ")"]))):
        assert old in code
        code = code.replace(old, new)

    import research.m2.pilot_asr as pa
    monkeypatch.syspath_prepend(str(code_dir))
    for mod in ("pilot", "pilot_asr", "fullrun", "m2_common", "m2_numparse"):
        sys.modules.pop(mod, None)

    class Stub:
        dtype_name, load_seconds, prompt_path = "float32", 0.01, "language_task"

        def __init__(self, spec):
            self.spec = spec

        def transcribe(self, audio, config):
            return {"hypothesis": "আমি", "seconds": 0.01, "n_output_tokens": 3}

        def warm_up(self, audio, config):
            return self.transcribe(audio, config)

        def probe_prompt(self, audio, config):
            return "<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>"

    ns = {"__name__": "nb"}
    import importlib
    flat_pa = importlib.import_module("pilot_asr")
    monkeypatch.setattr(flat_pa, "resolve_revision", lambda repo, prefix, allow=False: prefix + "0" * 32)
    monkeypatch.setattr(flat_pa, "load_model", lambda spec, device, revision: Stub(spec))
    monkeypatch.setattr(flat_pa, "free_model", lambda lm: None)
    exec(compile(code, "notebook03", "exec"), ns)

    status = json.loads((work / "status_c1_confirm.json").read_text())
    assert status["smoke"] is True and status["complete"] is True
    assert status["verify"]["records"] == 6 and status["verify"]["ok"] is True
    rec = [json.loads(l) for l in (work / "results_c1_confirm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rec) == 6 and {r["config"] for r in rec} == {"greedy"} and len({r["model"] for r in rec}) == 1
    env = json.loads((work / "environment.json").read_text())
    assert env["run_tag"] == "c1_confirm" and "pilot" in env["flags"] and set(env["packages"]) == set(fr.KEY_PACKAGES)
    assert (work / "summary_c1_confirm.json").exists()
    meta = [json.loads(l) for l in (work / "meta_c1_confirm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert meta[0]["decoder_prompt"].startswith("<|startoftranscript|><|bn|><|transcribe|>")
    for mod in ("pilot", "pilot_asr", "fullrun", "m2_common", "m2_numparse"):
        sys.modules.pop(mod, None)
    assert pa is not None


# ------------------------------------------------ empty hypotheses are full deletions, never dropped
@pytest.mark.parametrize("hyp", ["", "   ", "।", None])
def test_an_empty_hypothesis_is_a_full_deletion_in_every_view(hyp):
    for view in ("primary", "strict"):
        e = mc.utterance_errors("আমি ভাত খাই", hyp, view)
        assert (e["word_del"], e["word_sub"], e["word_ins"], e["word_total"]) == (3, 0, 0, 3)
        assert e["char_del"] == e["char_total"] and e["char_ins"] == 0
        assert e["grapheme_del"] == e["grapheme_total"] and e["grapheme_ins"] == 0


def test_empty_hypotheses_stay_in_the_pooled_and_group_scores(manifest):
    pooled = mc.pooled_error_rates(["আমি ভাত খাই", "তুমি যাও"], ["", "তুমি যাও"], "strict")
    assert pooled["word_total"] == 5 and pooled["word_errors"] == 3 and pooled["wer"] == pytest.approx(0.6)
    res = _fake_results(manifest, "t3_xlsr")[:200]
    res[0] = dict(res[0], hypothesis="")
    ref = {r["recording_id"]: r["reference"] for r in manifest}
    iv = fl.score_with_intervals(res, manifest, draws=50)
    key = ("arijitx/wav2vec2-xls-r-300m-bengali", "ctc_greedy", "all", "strict")
    n_ref_words = len(mc.normalise(ref[res[0]["recording_id"]], "strict").split())
    total = sum(len(mc.normalise(ref[r["recording_id"]], "strict").split()) for r in res)
    assert iv[key]["rates"]["wer"] == pytest.approx(n_ref_words / total)        # only the empty one is wrong
    rows = pilot.summarise(res, [], manifest, [s for s in pilot.MODELS if s["id"] == key[0]])
    assert rows[0]["empty_hypotheses"] == 1 and rows[0]["scopes"]["all"]["strict"]["word_total"] == total
