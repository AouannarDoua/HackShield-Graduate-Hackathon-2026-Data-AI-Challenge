"""L'interface Streamlit tourne sur les 16 dossiers et affiche la decision reelle du pipeline."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_runs_every_case_and_matches_expected():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    labels = at.sidebar.selectbox[0].options
    assert len(labels) == 16
    for label in labels:
        at.sidebar.selectbox[0].select(label).run()
        assert not at.exception, label
        captions = [c.value for c in at.caption if c.value.startswith("Attendu")]
        assert captions and "NON conforme" not in captions[0], label


def test_photo_page_opens():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Photo (Vision Agent)").run()
    assert not at.exception
