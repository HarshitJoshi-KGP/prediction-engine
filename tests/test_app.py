from pathlib import Path

import pytest


def test_dashboard_runs_offline():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    assert at.metric
