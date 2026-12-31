from pathlib import Path

import pandas as pd
import pytest

from purchase_intent.artifacts import load_model
from purchase_intent.features import Session
from purchase_intent.predictor import build_explainer

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def model():
    """The real published model, downloaded on first use."""
    return load_model()


@pytest.fixture(scope="session")
def explainer(model):
    return build_explainer(model)


@pytest.fixture(scope="session")
def holdout():
    """The 2,441 sessions of the original 20% test split, in raw units."""
    return pd.read_csv(FIXTURES / "holdout_sessions.csv")


def session_from_row(row):
    return Session(
        administrative=row.Administrative,
        administrative_duration=row.Administrative_Duration,
        informational=row.Informational,
        informational_duration=row.Informational_Duration,
        product_related=row.ProductRelated,
        product_related_duration=row.ProductRelated_Duration,
        exit_rate=row.ExitRates,
        page_values=row.PageValues,
        special_day=row.SpecialDay,
        weekend=row.Weekend,
        month=row.Month,
        visitor_type=row.VisitorType,
        operating_system=row.OperatingSystems,
        browser=row.Browser,
        traffic_type=row.TrafficType,
    )


@pytest.fixture(scope="session")
def holdout_sessions(holdout):
    return [session_from_row(row) for row in holdout.itertuples()]


@pytest.fixture
def typical_session():
    return Session(
        administrative=2, administrative_duration=60,
        informational=1, informational_duration=30,
        product_related=20, product_related_duration=600,
        exit_rate=0.02, page_values=5.0, special_day=0.0,
        weekend=False, month="Nov", visitor_type="New_Visitor",
    )
