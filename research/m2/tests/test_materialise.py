"""Tests for the Kaggle audio materialisation step, on synthetic audio only."""
import csv
import hashlib
import io
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from research.m2 import materialise as mt

FIELDS = ["recording_id", "dataset", "duration_s", "source_path", "source_sha256"]


def _tone(seconds, sr, channels=1, fmt="WAV", subtype="PCM_16"):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    if channels == 2:
        x = np.stack([x, x], axis=1)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt, subtype=subtype)
    return buf.getvalue()


def _manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_to_mono_16k_downmixes_and_resamples():
    audio, sr = mt.to_mono_16k(_tone(1.0, 48000, channels=2))
    assert sr == 48000 and audio.ndim == 1 and len(audio) == 16000
    audio, sr = mt.to_mono_16k(_tone(0.5, 16000))
    assert sr == 16000 and len(audio) == 8000


def test_to_mono_16k_decodes_by_content_not_extension():
    ogg = _tone(1.0, 16000, fmt="OGG", subtype="OPUS")
    assert ogg[:4] == b"OggS"
    audio, _ = mt.to_mono_16k(ogg)                       # no file name involved at all
    assert abs(len(audio) - 16000) < 400


@pytest.fixture
def workspace(tmp_path):
    muse_a, muse_b = _tone(1.0, 48000, channels=2), _tone(2.0, 44100)
    zpath = tmp_path / "muse.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("Voice_folder/f1_voice_folder/0001_f1.mp3", muse_a)
        z.writestr("Voice_folder/m1_voice_folder/0002_m1.mp3", muse_b)
    sib_a, sib_b, sib_c = _tone(1.5, 16000), _tone(0.75, 16000), _tone(1.0, 16000)
    table = pa.table({
        "index_id": [7, 9],
        "filename": [["111.wav", "222.wav"], ["333.wav"]],
        "audio": [[{"bytes": sib_a, "path": "111.wav"}, {"bytes": sib_b, "path": "222.wav"}],
                  [{"bytes": sib_c, "path": "333.wav"}]],
    })
    ppath = tmp_path / "test-00000-of-00001.parquet"
    pq.write_table(table, ppath)
    rows = [
        {"recording_id": "muse_0001_f1", "dataset": "banglamuse", "duration_s": "1.0",
         "source_path": "Voice_folder/f1_voice_folder/0001_f1.mp3",
         "source_sha256": hashlib.sha256(muse_a).hexdigest()},
        {"recording_id": "muse_0002_m1", "dataset": "banglamuse", "duration_s": "2.0",
         "source_path": "Voice_folder/m1_voice_folder/0002_m1.mp3",
         "source_sha256": hashlib.sha256(muse_b).hexdigest()},
        {"recording_id": "sib_7_111", "dataset": "sib_fleurs_bn", "duration_s": "1.5",
         "source_path": "", "source_sha256": ""},
        {"recording_id": "sib_7_222", "dataset": "sib_fleurs_bn", "duration_s": "0.75",
         "source_path": "", "source_sha256": ""},
        {"recording_id": "sib_9_333", "dataset": "sib_fleurs_bn", "duration_s": "1.0",
         "source_path": "", "source_sha256": ""},
    ]
    return tmp_path, zpath, ppath, rows


def test_run_writes_every_recording_as_16k_mono_flac(workspace):
    tmp, zpath, ppath, rows = workspace
    _manifest(tmp / "manifest.csv", rows)
    out = tmp / "out"
    out.mkdir()
    summary = mt.run(tmp / "manifest.csv", out, muse_zip=zpath, sib_parquet_files=[ppath])
    assert summary["complete"] and summary["materialised"] == 5
    assert summary["datasets"]["banglamuse"]["recordings"] == 2
    for r in rows:
        ds = r["dataset"]
        info = sf.info(out / "audio" / ds / f"{r['recording_id']}.flac")
        assert (info.samplerate, info.channels, info.format) == (16000, 1, "FLAC")
        assert abs(info.frames - float(r["duration_s"]) * 16000) <= 1
    index = list(csv.DictReader(open(out / "audio_index.csv", encoding="utf-8")))
    assert [i["recording_id"] for i in index] == sorted(r["recording_id"] for r in rows)


def test_wrong_source_hash_is_an_error(workspace):
    tmp, zpath, ppath, rows = workspace
    rows[0]["source_sha256"] = "0" * 64
    _manifest(tmp / "manifest.csv", rows)
    with pytest.raises(RuntimeError, match="manifest hash"):
        mt.run(tmp / "manifest.csv", tmp, muse_zip=zpath)


def test_wrong_sib_length_and_missing_recording_are_errors(workspace):
    tmp, zpath, ppath, rows = workspace
    rows[2]["duration_s"] = "1.6"
    _manifest(tmp / "manifest.csv", rows)
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        mt.run(tmp / "manifest.csv", tmp, sib_parquet_files=[ppath])
    rows[2]["duration_s"] = "1.5"
    rows.append({"recording_id": "sib_9_444", "dataset": "sib_fleurs_bn", "duration_s": "1.0",
                 "source_path": "", "source_sha256": ""})
    _manifest(tmp / "manifest.csv", rows)
    with pytest.raises(RuntimeError, match="not found in the parquet"):
        mt.run(tmp / "manifest.csv", tmp, sib_parquet_files=[ppath])
