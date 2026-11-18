import os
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
            start = max(start, prev_end)
            end = max(end, start + MIN_CUE_SECONDS)
            cues.append({"start": start, "end": end, "text": " ".join(w["text"] for w in group)})
            prev_end = end
    return cues
