from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from purchase_intent.features import raw_features, scale
from purchase_intent.predictor import predict


def test_pipeline_reproduces_the_reported_metrics(model, holdout, holdout_sessions):
    """Raw sessions through the app's own preprocessing must score as published.

    This fails if scaling, encoding, column order or class mapping drift.
    """
    rows = scale(pd.concat([raw_features(s) for s in holdout_sessions]))
    probability = model.predict_proba(rows)[:, 1]
    predicted = model.predict(rows)
    actual = holdout["Revenue"].astype(int)

    assert roc_auc_score(actual, probability) == pytest.approx(0.930, abs=5e-4)
    assert precision_score(actual, predicted) == pytest.approx(0.677, abs=5e-4)
    assert recall_score(actual, predicted) == pytest.approx(0.720, abs=5e-4)
    assert f1_score(actual, predicted) == pytest.approx(0.698, abs=5e-4)


def test_probability_and_label_agree(model, explainer, typical_session):
    likely = predict(model, explainer, replace(typical_session, page_values=50.0))
    unlikely = predict(model, explainer, replace(typical_session, page_values=0.0))
    assert likely.will_purchase and 0.5 < likely.probability <= 1
    assert not unlikely.will_purchase and 0 <= unlikely.probability < 0.5


def test_shap_values_add_up_to_the_probability(model, explainer, typical_session):
    result = predict(model, explainer, typical_session)
    explanation = result.explanation
    assert explanation.values.shape == (len(explanation.feature_names),)
    assert explanation.base_values + np.sum(explanation.values) == pytest.approx(
        result.probability
    )


def test_explanation_shows_the_values_the_user_entered(model, explainer, typical_session):
    explanation = predict(model, explainer, typical_session).explanation
    shown = dict(zip(explanation.feature_names, explanation.data))
    assert shown["PageValues"] == 5.0
    assert shown["ProductRelated_Duration"] == 600
