"""
Pins fetch_available_formats with a fake yt_dlp.YoutubeDL. No network.
"""

import utils.downloader as downloader

INFO = {
    "title": "A video",
    "formats": [
        {"format_id": "18",  "height": 360,  "vcodec": "avc1", "acodec": "mp4a", "ext": "mp4", "tbr": 500, "filesize": 1000},
        {"format_id": "18b", "height": 360,  "vcodec": "avc1", "ext": "mp4",  "tbr": 300,  "filesize": 900},
        {"format_id": "22",  "height": 720,  "vcodec": "avc1", "ext": "mp4",  "tbr": 1500, "filesize": 5000},
        {"format_id": "22b", "height": 720,  "vcodec": "avc1", "ext": "webm", "tbr": 2000, "filesize_approx": 6000},
        {"format_id": "137", "height": 1080, "vcodec": "avc1", "ext": "mp4",  "tbr": 4000},
        {"format_id": "a1", "vcodec": "none", "acodec": "opus", "ext": "webm", "abr": 160},
        {"format_id": "a2", "vcodec": "none", "acodec": "mp4a", "ext": "m4a",  "abr": 128.4},
        {"format_id": "a3", "vcodec": "none", "acodec": "opus", "ext": "webm", "abr": 256},
        {"format_id": "a4", "vcodec": "none", "acodec": "mp4a", "ext": "m4a",  "abr": None},
        {"format_id": "a5", "vcodec": "none", "acodec": "mp4a", "ext": "m4a",  "abr": 128},
    ],
}


class FakeYoutubeDL:
    def __init__(self, options):
        self.options = options

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=True):
        assert download is False
        return INFO


def test_fetch_available_formats_exact_output(monkeypatch):
    monkeypatch.setattr(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)

    assert downloader.fetch_available_formats("https://example.invalid/v") == {
        "success": True,
        "title":   "A video",
        "video_formats": [
            {"label": "1080p", "format_id": "137", "ext": "mp4",  "filesize": None, "has_audio": False},
            {"label": "720p",  "format_id": "22b", "ext": "webm", "filesize": 6000, "has_audio": False},
            {"label": "360p",  "format_id": "18",  "ext": "mp4",  "filesize": 1000, "has_audio": True},
        ],
        "audio_formats": [
            {"label": "Best available",           "format_id": "bestaudio", "ext": "m4a",  "abr": 9999},
            {"label": "High quality (256kbps)",   "format_id": "a3",        "ext": "webm", "abr": 256},
            {"label": "Medium quality (160kbps)", "format_id": "a1",        "ext": "webm", "abr": 160},
            {"label": "Medium quality (128kbps)", "format_id": "a2",        "ext": "m4a",  "abr": 128},
            {"label": "Audio (unknown bitrate)",  "format_id": "a4",        "ext": "m4a",  "abr": 0},
        ],
    }
