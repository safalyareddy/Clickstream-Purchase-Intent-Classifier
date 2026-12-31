from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from purchase_intent import artifacts, charts

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture(autouse=True)
def cold_start(tmp_path, monkeypatch):
    """Clear caches and leave the repository folder, so paths cannot depend on it."""
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.chdir(tmp_path)


def start():
    return AppTest.from_file(APP, default_timeout=120).run()


def widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_cold_start_shows_the_form(model):
    app = start()
    assert not app.exception and not app.error
    assert [b.label for b in app.button] == ["Predict"]


def test_prediction_end_to_end(model):
    app = start()
    widget(app.slider, "Page value").set_value(50.0)
    app.button[0].click().run()
    assert not app.exception
    assert "Likely to purchase" in app.success[0].value
    assert "Why did the model predict this?" in [h.value for h in app.header]


def test_invalid_input_gives_a_useful_message(model):
    app = start()
    widget(app.number_input, "Product pages visited").set_value(0)
    app.button[0].click().run()
    assert not app.exception
    assert "Product time must be 0" in app.warning[0].value


def test_unavailable_model_hides_internal_details(monkeypatch):
    def unavailable():
        raise artifacts.ArtifactError("internal detail")

    monkeypatch.setattr(artifacts, "load_model", unavailable)
    app = start()
    assert not app.exception
    assert "unavailable" in app.error[0].value
    assert "internal detail" not in app.error[0].value


def test_chart_failure_keeps_the_prediction_and_hides_the_traceback(model, monkeypatch):
    def broken(explanation):
        raise IndexError("internal detail")

    monkeypatch.setattr(charts, "waterfall_png", broken)
    app = start()
    app.button[0].click().run()
    assert not app.exception
    assert "Likely to purchase" in app.success[0].value
    assert "could not be drawn" in app.warning[0].value
