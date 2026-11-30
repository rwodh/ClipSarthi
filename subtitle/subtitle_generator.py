import os
import re
from utils.logger import get_logger

logger = get_logger(__name__)


def format_timestamp(seconds):

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds - int(seconds)) * 1000)

    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def generate_srt(segments, output_path):

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as srt_file:
            for index, segment in enumerate(segments, start=1):
                start = format_timestamp(segment["start"])
                end = format_timestamp(segment["end"])
                text = segment["text"].strip()

                srt_file.write(f"{index}\n")
                srt_file.write(f"{start} --> {end}\n")
                srt_file.write(f"{text}\n\n")

        return {"success": True, "subtitle_path": output_path}

    except Exception as e:
        logger.exception("Subtitle generation failed for: %s", output_path)
        return {"success": False, "error": str(e)}

_SRT_TIME = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def _srt_seconds(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_srt(text):
    """
    Cues from the text of an .srt file: [{"start", "end", "text"}], times in seconds.
    The inverse of generate_srt(). Accepts \\n or \\r\\n; a cue's text lines are joined
    with a space; a block without a timing line is skipped.
    """
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").strip()):
        lines = [line for line in block.split("\n") if line.strip()]
        for i, line in enumerate(lines):
            m = _SRT_TIME.search(line)
            if m:
                g = m.groups()
                cues.append({
                    "start": _srt_seconds(*g[0:4]),
                    "end":   _srt_seconds(*g[4:8]),
                    "text":  " ".join(t.strip() for t in lines[i + 1:]),
                })
                break
    return cues


def format_clock(seconds):
    """[mm:ss]: whole seconds, minutes not wrapped at 60 (75 minutes 3 seconds is [75:03])."""
    total = max(0, int(seconds))
    return f"[{total // 60:02d}:{total % 60:02d}]"


def timestamped_lines(cues):
    """One "[mm:ss] text" line per cue that has text."""
    return [f"{format_clock(c['start'])} {c['text']}" for c in cues if c["text"].strip()]


MIN_CUE_SECONDS = 0.04


def cues_from_word_offsets(segment_words, max_words=8):
    """
    Subtitle cues from CTC word offsets (Bangla pathway).

    ``segment_words`` is a list of {"start", "end", "words": [{"text", "start", "end"}]},
    one entry per speech segment, times in seconds from the start of the audio.
    Each segment's words are split into groups of at most ``max_words``; a cue runs from
    its first word's start to its last word's end, clamped to the segment. Cues are
    ordered and never overlap (a cue that would start before the previous one ended starts
    when it ended), and every cue is at least MIN_CUE_SECONDS long.
    Returns [{"start", "end", "text"}], the shape generate_srt() takes.
    """
    cues = []
    prev_end = 0.0
    for seg in segment_words:
        words = [w for w in seg.get("words", []) if w.get("text")]
        for k in range(0, len(words), max_words):
            group = words[k:k + max_words]
            start = min(max(group[0]["start"], seg["start"]), seg["end"])
            end = min(max(group[-1]["end"], seg["start"]), seg["end"])
            start, end = place_cue(start, end, prev_end)
            cues.append({"start": start, "end": end, "text": " ".join(w["text"] for w in group)})
            prev_end = end
    return cues


def place_cue(start, end, prev_end):
    """(start, end) of a cue that follows one ending at ``prev_end``: it starts no earlier than ``prev_end`` and lasts at
    least MIN_CUE_SECONDS. The rule cues_from_word_offsets() has always applied, shared with merge_cues()."""
    start = max(start, prev_end)
    end = max(end, start + MIN_CUE_SECONDS)
    return start, end


def merge_cues(*cue_lists):
    """Cues from several sources (for example English and Bangla runs) as one ordered list: sorted by start time, then placed
    with place_cue() so none overlaps the previous one and every cue is at least MIN_CUE_SECONDS long. Other keys of a cue
    (such as "lang") are kept; the inputs are not modified."""
    merged = sorted((c for cues in cue_lists for c in cues), key=lambda c: (c["start"], c["end"]))
    out, prev_end = [], 0.0
    for cue in merged:
        start, end = place_cue(cue["start"], cue["end"], prev_end)
        out.append({**cue, "start": start, "end": end})
        prev_end = end
    return out
