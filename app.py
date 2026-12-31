"""Streamlit dashboard: predict whether a session ends in a purchase, and why.

Run with: streamlit run app.py
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from purchase_intent.artifacts import ArtifactError, load_model
from purchase_intent.charts import waterfall_png
from purchase_intent.features import MONTHS, VISITOR_TYPES, Session
from purchase_intent.predictor import build_explainer, predict

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Purchase Intention Predictor", page_icon="🛒")


@st.cache_resource(show_spinner="Loading the model (first run downloads about 54 MB)...")
def get_model_and_explainer():
    model = load_model()
    return model, build_explainer(model)


@st.cache_resource
def get_worker():
    """One thread that does all scoring and drawing.

    Streamlit runs every visitor in a new thread. Doing the heavy work there made
    memory grow with the number of visitors, because the allocator keeps separate
    pools for each thread.
    """
    return ThreadPoolExecutor(max_workers=1)


def predict_and_draw(model, explainer, session):
    result = predict(model, explainer, session)
    try:
        chart = waterfall_png(result.explanation)
    except Exception:
        logger.exception("Chart failed")
        chart = None
    return result.will_purchase, result.probability, chart


@st.cache_data(max_entries=128, show_spinner="Scoring the session...")
def score(session):
    model, explainer = get_model_and_explainer()
    return get_worker().submit(predict_and_draw, model, explainer, session).result()


def session_form():
    """Return the submitted session, or None before the first submission."""
    with st.form("session"):
        st.header("Session details")
        left, right = st.columns(2)
        with left:
            administrative = st.number_input("Administrative pages visited", 0, 30, 2)
            administrative_duration = st.number_input(
                "Administrative page time (seconds)", 0, 3500, 60
            )
            informational = st.number_input("Informational pages visited", 0, 30, 1)
            informational_duration = st.number_input(
                "Informational page time (seconds)", 0, 3000, 30
            )
            product_related = st.number_input("Product pages visited", 0, 750, 20)
            product_related_duration = st.number_input(
                "Product page time (seconds)", 0, 65000, 600
            )
        with right:
            exit_rate = st.slider(
                "Exit rate", 0.0, 0.2, 0.02, step=0.001, format="%.3f",
                help="Average share of views of the visited pages that were the last in a session.",
            )
            page_values = st.slider(
                "Page value", 0.0, 365.0, 5.0, step=0.5,
                help="Google Analytics average value of the pages visited before a transaction.",
            )
            special_day = st.slider(
                "Special day closeness (0 = far, 1 = very close)", 0.0, 1.0, 0.0, step=0.2
            )
            weekend = st.checkbox("Session on a weekend?")
            month = st.selectbox("Month", MONTHS)
            visitor_type = st.selectbox(
                "Visitor type", VISITOR_TYPES, format_func=lambda v: v.replace("_", " ")
            )
        st.caption(
            "Browser, operating system and traffic type are fixed at their most "
            "common values to keep the form short."
        )
        if not st.form_submit_button("Predict", type="primary"):
            return None
    return Session(
        administrative=administrative,
        administrative_duration=administrative_duration,
        informational=informational,
        informational_duration=informational_duration,
        product_related=product_related,
        product_related_duration=product_related_duration,
        exit_rate=exit_rate,
        page_values=page_values,
        special_day=special_day,
        weekend=weekend,
        month=month,
        visitor_type=visitor_type,
    )


def show_result(will_purchase, probability, chart):
    st.header("Result")
    if will_purchase:
        st.success(f"✅ Likely to purchase (model probability {probability:.1%})")
    else:
        st.error(f"❌ Unlikely to purchase (model probability {probability:.1%})")
    st.caption(
        "The model was trained with balanced class weights and is not calibrated, so "
        "read this as a relative score, not the real chance of a sale."
    )

    st.header("Why did the model predict this?")
    if chart is None:
        st.warning("The explanation chart could not be drawn for this session.")
        return
    st.image(chart)
    st.caption(
        "Red bars push the prediction toward a purchase and blue bars push it away. "
        "Longer bars had more influence on this prediction."
    )


def main():
    st.title("🛒 Online Shopper Purchase Intention Predictor")
    st.write(
        "Describe a website visit and click **Predict** to see whether the model "
        "expects it to end in a purchase, and why."
    )

    try:
        get_model_and_explainer()
    except ArtifactError:
        logger.exception("Model unavailable")
        st.error("The prediction model is unavailable right now. Please try again shortly.")
        st.button("Try again")
        return

    session = session_form()
    if session is None:
        return
    try:
        result = score(session)
    except ValueError as error:
        st.warning(str(error))
        return
    except Exception:
        logger.exception("Prediction failed")
        st.error("Something went wrong while scoring this session. Please try again.")
        return
    show_result(*result)


main()
