import os
import re
import shutil

import yt_dlp
from config import OUTPUTS_VIDEO
from utils.logger import get_logger

logger = get_logger(__name__)


# ── yt-dlp shared options ──────────────────────────────────────────────────────

def _base_ydl_opts() -> dict:
    """
    Options shared by every yt-dlp call.

    YouTube now needs a JavaScript runtime to solve its "n" challenge; without
    one the stream URLs come back throttled/blocked (HTTP 403). yt-dlp only
    auto-detects deno, so if node or bun is installed we enable it explicitly.
    """
    opts: dict = {}
    runtimes = {}
    for name in ("deno", "node", "bun"):
        path = shutil.which(name)
        if path:
            runtimes[name] = {"path": path}
    if runtimes:
        opts["js_runtimes"] = runtimes
    else:
        logger.warning(
            "No JavaScript runtime (deno/node/bun) found on PATH — "
            "YouTube downloads may fail with HTTP 403."
        )
    return opts


# Pre-merged stream first (format 18). When YouTube's JS challenge fails it
# drops that stream, so fall back to merging a separate video (≤480p, enough
# for transcription) and audio stream. Also the quality selector's fallback.
VIDEO_FALLBACK_SELECTOR = "b/bv*[height<=480]+ba/bv*+ba"


# ── Filename helpers ───────────────────────────────────────────────────────────

def sanitize_filename(filename):
    filename = re.sub(r'[<>:"/\\|?*]', '', filename)
    filename = filename.replace(" ", "_")
    filename = re.sub(r'_+', '_', filename)
    filename = filename[:80].strip("_")
    return f"ClipSarthi_{filename}"


def get_unique_filepath(folder, filename, extension):
    filepath = os.path.join(folder, f"{filename}.{extension}")
    counter  = 1
    while os.path.exists(filepath):
        filepath = os.path.join(folder, f"{filename} ({counter}).{extension}")
        counter += 1
    return filepath


# ── Format metadata ────────────────────────────────────────────────────────────

def fetch_available_formats(url: str) -> dict:
    """
    Fetches available video and audio formats from a URL without downloading.
    Returns structured video and audio format lists for the quality selector UI.
    Fast — typically 1-2 seconds, no file download.
    """

    ydl_opts = {
        **_base_ydl_opts(),
        "quiet":      True,
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        raw_formats = info.get("formats", [])
        title       = info.get("title", "Unknown")

        # ── Video formats ──────────────────────────────────────────────────────
        # Keep formats that have both video and audio streams, or video-only.
        # Group by height — keep the best (highest tbr) per resolution.

        video_by_height = {}

        for f in raw_formats:
            height = f.get("height")
            vcodec = f.get("vcodec", "none")
            ext    = f.get("ext", "mp4")

            if not height or vcodec in (None, "none"):
                continue

            tbr = f.get("tbr") or 0

            if height not in video_by_height or tbr > video_by_height[height]["tbr"]:
                video_by_height[height] = {
                    "label":     f"{height}p",
                    "format_id": f["format_id"],
                    "ext":       ext,
                    "filesize":  f.get("filesize") or f.get("filesize_approx"),
                    "tbr":       tbr,
                    "has_audio": f.get("acodec") not in (None, "none"),
                }

        # Sort highest resolution first
        # Re-sort using label since height key was dropped
        video_formats = sorted(
            video_by_height.values(),
            key=lambda x: int(x["label"].replace("p", "")),
            reverse=True
        )
        # Clean tbr from output
        video_formats = [
            {k: v for k, v in f.items() if k != "tbr"}
            for f in video_formats
        ]

        # ── Audio formats ──────────────────────────────────────────────────────
        # Keep audio-only formats, map bitrate to human label.

        audio_formats = []
        seen_abr      = set()

        for f in raw_formats:
            vcodec = f.get("vcodec", "none")
            acodec = f.get("acodec", "none")

            if vcodec not in (None, "none"):
                continue
            if acodec in (None, "none"):
                continue

            abr = f.get("abr") or 0
            abr = round(abr)

            if abr in seen_abr:
                continue
            seen_abr.add(abr)

            if abr >= 192:
                label = f"High quality ({abr}kbps)"
            elif abr >= 128:
                label = f"Medium quality ({abr}kbps)"
            elif abr > 0:
                label = f"Standard quality ({abr}kbps)"
            else:
                label = "Audio (unknown bitrate)"

            audio_formats.append({
                "label":     label,
                "format_id": f["format_id"],
                "ext":       f.get("ext", "m4a"),
                "abr":       abr,
            })

        # Sort highest bitrate first
        audio_formats.sort(key=lambda x: x["abr"], reverse=True)

        # Always add a safe "best available" fallback at the top
        audio_formats.insert(0, {
            "label":     "Best available",
            "format_id": "bestaudio",
            "ext":       "m4a",
            "abr":       9999,
        })

        logger.info(
            "Formats fetched for '%s' — %d video, %d audio",
            title, len(video_formats), len(audio_formats)
        )

        return {
            "success":       True,
            "title":         title,
            "video_formats": video_formats,
            "audio_formats": audio_formats,
        }

    except Exception as e:
        logger.exception("Format fetch failed for: %s", url)
        return {
            "success":       False,
            "error":         str(e),
            "video_formats": [],
            "audio_formats": [],
        }


# ── Download ───────────────────────────────────────────────────────────────────

def download_video(url, output_path=str(OUTPUTS_VIDEO)):
    """
    Downloads the best available quality of a video.
    Uses a single extract_info call — fixes the previous double-fetch bug.
    """

    os.makedirs(output_path, exist_ok=True)

    ydl_opts = {
        **_base_ydl_opts(),
        "format":              VIDEO_FALLBACK_SELECTOR,
        "merge_output_format": "mp4",
        "quiet":      False,
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            # Single extract_info call — get metadata and download in one pass
            info      = ydl.extract_info(url, download=False)
            title     = info.get("title", "video")
            extension = info.get("ext", "mp4")
            safe_title = sanitize_filename(title)
            filepath   = get_unique_filepath(output_path, safe_title, extension)

            ydl_opts["outtmpl"] = filepath

        # Download with the final opts
        with yt_dlp.YoutubeDL(ydl_opts) as downloader:
            downloader.download([url])

        logger.info("Download complete: %s", filepath)

        return {
            "success":  True,
            "title":    safe_title,
            "filepath": filepath,
        }

    except Exception as e:
        logger.exception("Download failed for: %s", url)
        return {"success": False, "error": str(e)}

    
def download_video_format(
    url:         str,
    format_id:   str,
    ext:         str,
    title:       str = "video",
    output_path: str = str(OUTPUTS_VIDEO),
    has_audio:   bool = True,
    fallback:    str = VIDEO_FALLBACK_SELECTOR,
) -> dict:
    """
    Downloads a specific quality format by format_id.
    Used by the quality selector — called after the user picks a quality.

    A video-only format (has_audio=False) is merged with the best audio.
    If format_id is no longer offered (YouTube drops formats when its JS
    challenge fails), ``fallback`` is downloaded instead and the result
    says so via ``fell_back`` and ``got_label``.
    """

    os.makedirs(output_path, exist_ok=True)

    safe_title = sanitize_filename(title)
    filepath   = get_unique_filepath(output_path, f"{safe_title}_{format_id}", ext)
    requested  = format_id if has_audio else f"{format_id}+ba"

    ydl_opts = {
        **_base_ydl_opts(),
        "format":              f"{requested}/{fallback}",
        "merge_output_format": "mp4",
        "quiet":    True,
        "noplaylist": True,
        # %(ext)s: the merged or fallback file may not have the requested ext
        "outtmpl":  os.path.splitext(filepath)[0] + ".%(ext)s",
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        filepath  = info["requested_downloads"][0]["filepath"]
        got_id    = (info.get("format_id") or "").split("+")[0]
        fell_back = format_id not in ("best", "bestaudio") and got_id != format_id
        if info.get("height"):
            got_label = f"{info['height']}p"
        elif info.get("abr"):
            got_label = f"{round(info['abr'])}kbps"
        else:
            got_label = got_id

        if fell_back:
            logger.warning("Format %s unavailable — fell back to %s", format_id, info.get("format_id"))
        logger.info("Format download complete: %s (format_id=%s)", filepath, info.get("format_id"))
        return {
            "success":   True,
            "filepath":  filepath,
            "fell_back": fell_back,
            "got_label": got_label,
        }

    except Exception as e:
        logger.exception("Format download failed — url=%s format_id=%s", url, format_id)
        return {"success": False, "error": str(e)}