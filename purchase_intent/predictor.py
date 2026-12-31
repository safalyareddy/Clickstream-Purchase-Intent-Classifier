"""Prediction and SHAP explanation for a single session."""

from dataclasses import dataclass

import shap

from purchase_intent.features import FEATURE_COLUMNS, raw_features, scale


@dataclass(frozen=True)
class Prediction:
    will_purchase: bool
    probability: float  # model.predict_proba for class 1, "purchase"
    explanation: shap.Explanation


def build_explainer(model):
    """Build the explainer from the model.

    This gives the same SHAP values as the published shap_explainer.pkl without
    an extra 80 MB download or a second pickle to trust.
    """
    return shap.TreeExplainer(model)


def predict(model, explainer, session):
    raw = raw_features(session)
    scaled = scale(raw)
    probability = float(model.predict_proba(scaled)[0, 1])
    explanation = shap.Explanation(
        values=explainer.shap_values(scaled)[0, :, 1],
        base_values=float(explainer.expected_value[1]),
        # Label the plot with the values the user entered, not standardized ones.
        data=raw.iloc[0].to_numpy(),
        feature_names=FEATURE_COLUMNS,
    )
    return Prediction(bool(model.predict(scaled)[0]), probability, explanation)
