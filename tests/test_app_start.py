"""App start check: app.py runs to the end in Streamlit's test runner, with no exception and the page's tabs in place."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_the_app_starts_without_an_exception():
    at = AppTest.from_file(APP, default_timeout=120).run()

    assert not at.exception
    assert len(at.tabs) == 3
