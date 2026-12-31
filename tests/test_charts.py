import threading
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import pytest

from purchase_intent.charts import waterfall, waterfall_png
from purchase_intent.predictor import predict


@pytest.fixture
def explanation(model, explainer, typical_session):
    return predict(model, explainer, typical_session).explanation


def test_bars_lead_from_the_base_value_to_the_probability(explanation):
    bars = waterfall(explanation, max_rows=10).axes[0].patches
    assert len(bars) == 10
    assert bars[0].get_x() == pytest.approx(explanation.base_values)
    assert bars[-1].get_x() + bars[-1].get_width() == pytest.approx(
        explanation.base_values + explanation.values.sum()
    )


def test_strongest_feature_is_on_top_with_the_entered_value(explanation):
    labels = [t.get_text() for t in waterfall(explanation).axes[0].get_yticklabels()]
    assert labels[-1] == "5 = PageValues"
    assert labels[0] == "51 other features"


def test_other_users_closing_figures_does_not_break_a_chart(explanation):
    """Streamlit calls plt.close("all") whenever any user's script run ends."""
    done = threading.Event()

    def close_figures():
        while not done.wait(0.001):
            plt.close("all")

    closer = threading.Thread(target=close_figures)
    closer.start()
    try:
        with ThreadPoolExecutor(4) as pool:
            images = list(pool.map(waterfall_png, [explanation] * 12))
    finally:
        done.set()
        closer.join()
    assert len(set(images)) == 1
