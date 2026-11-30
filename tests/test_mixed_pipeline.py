"""
The Mixed (routed) result through core.pipeline: the choice reaches transcribe_audio, the result is experimental and skips
the English-only stages, the Bangla analysis runs only for a Bangla-dominant result and gets only Bangla text, the routing
details are passed on only when the transcription produced them, and a normal result keeps exactly its keys.
"""

import pytest

import core.pipeline as pipeline
from core.language import MIXED_NOTICE, language_notice, language_status
from tests.test_english_unchanged import ENGLISH_KEYS
from tests.test_language_gate import forbid_english_only_stages, lang, run_clip, stages  # noqa: F401  (fixtures)
from tests.test_pipeline_resilience import SEGMENTS, TRANSCRIPT

RUNS = [{"start": 0.0, "end": 5.0, "lang": "bn", "p_bn": 0.98}, {"start": 6.0, "end": 11.0, "lang": "en", "p_bn": 0.02}]
SHARES = {"bn": 0.5, "en": 0.5}
ROUTING = {"mode": "segment", "segments": 2, "runs": 2}


def routed_result(language="mixed", **extra):
    return {"success": True, "transcript": TRANSCRIPT, "segments": SEGMENTS, "language": language, "duration": 11.0,
            "word_count": 7, "processing_time": 0.1, "language_runs": RUNS, "language_shares": SHARES, "routing": ROUTING, **extra}


@pytest.fixture
def transcription(monkeypatch):
    """Replaces transcribe_audio with a fake that records its call and returns what the test sets."""
    state = type("S", (), {"calls": [], "result": routed_result()})()
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda path, **kwargs: (state.calls.append(kwargs), state.result)[1])
    return state


def test_the_mixed_choice_reaches_transcribe_audio(stages, transcription, tmp_path):
    pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "mixed")
    assert transcription.calls == [{"language": "mixed"}]


def test_a_mixed_result_is_experimental_skips_the_english_only_stages_and_carries_the_routing_details(stages, transcription, tmp_path, monkeypatch):
    forbid_english_only_stages(monkeypatch)
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: pytest.fail("Bangla analysis must not run for a mixed result"))

    result = pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "mixed")

    assert result["success"] is True
    assert result["language"] == "mixed" and result["language_status"] == "experimental" and result["nlp_skipped"] is True
    assert result["category"] == "Unknown" and result["keywords"] == [] and result["summary"] == ""
    assert (result["language_runs"], result["language_shares"], result["routing"]) == (RUNS, SHARES, ROUTING)
    assert "bangla_analysis" not in result and "routing_fallback" not in result
    assert result["subtitle_path"] and result["subtitle_error"] is None            # the subtitles are written as for any language


def test_a_bangla_dominant_routed_result_runs_the_bangla_analysis_on_the_bangla_segments_only(stages, transcription, tmp_path, monkeypatch):
    seen = []
    transcription.result = routed_result("bn", asr_segments=[{"start": 0, "end": 5, "text": "এক"}], asr_model={"repo": "r", "revision": "v"})
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: (seen.append(texts), {"success": True, "status": "Experimental"})[1])

    result = pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "mixed")

    assert seen == [["এক"]] and result["language"] == "bn" and result["asr_model"] == {"repo": "r", "revision": "v"}
    assert result["language_runs"] == RUNS


def test_an_english_dominant_routed_result_takes_the_english_pathway(stages, transcription, tmp_path, monkeypatch):
    transcription.result = routed_result("en")
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: pytest.fail("no Bangla analysis for English"))

    result = pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "mixed")

    assert result["language_status"] == "supported" and result["nlp_skipped"] is False and result["category"] == "News"


def test_a_fallback_reason_is_passed_on_and_nothing_else_is_added(stages, transcription, tmp_path):
    transcription.result = {"success": True, "transcript": TRANSCRIPT, "segments": SEGMENTS, "language": "en", "duration": 1.5,
                            "word_count": 7, "processing_time": 0.1, "routing_fallback": "every segment's language is uncertain"}

    result = pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "mixed")

    assert result["routing_fallback"] == "every segment's language is uncertain"
    assert not {"language_runs", "language_shares", "routing"} & set(result)


def test_a_normal_result_has_none_of_the_routing_keys(stages, lang, tmp_path):
    result = run_clip(tmp_path)
    assert len(result) == 21 and set(result) == ENGLISH_KEYS
    assert not {"language_runs", "language_shares", "routing", "routing_fallback"} & set(result)


# ------------------------------------------------------------------------------------------- the language entry
def test_mixed_is_experimental_with_its_own_notice():
    assert language_status("mixed") == "experimental" and language_status("MIXED") == "experimental"
    notice = language_notice("mixed", "experimental")
    assert notice == MIXED_NOTICE
    assert "Mixed Bangla and English" in notice and "not available for mixed audio" in notice
    assert "not validated" not in notice                    # the generic experimental text says mixed audio is not validated


def test_the_bangla_and_generic_notices_are_unchanged():
    assert language_notice("bn", "experimental").startswith("Bangla support is experimental")
    assert language_notice("hi", "experimental").startswith("Experimental language (")
