"""Turn a visitor session into the feature row the model was trained on."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Written by scripts/build_preprocessing.py: the training column order and the
# mean and standard deviation of each numeric feature on the training split.
_PREPROCESSING = json.loads(
    Path(__file__).with_name("preprocessing.json").read_text(encoding="utf-8")
)
FEATURE_COLUMNS = _PREPROCESSING["feature_columns"]
SCALER = _PREPROCESSING["scaler"]

# The dataset has no sessions from January or April.
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["New_Visitor", "Returning_Visitor", "Other"]


@dataclass(frozen=True)
class Session:
    """One website visit, in the original units of the UCI dataset."""

    administrative: int
    administrative_duration: float
    informational: int
    informational_duration: float
    product_related: int
    product_related_duration: float
    exit_rate: float
    page_values: float
    special_day: float
    weekend: bool
    month: str
    visitor_type: str
    # Not asked for in the form; 2 is the most common value of each.
    operating_system: int = 2
    browser: int = 2
    traffic_type: int = 2


def validate(session):
    """Raise ValueError with a user-readable message if the session is invalid."""
    numbers = {
        "Administrative pages": session.administrative,
        "Administrative time": session.administrative_duration,
        "Informational pages": session.informational,
        "Informational time": session.informational_duration,
        "Product pages": session.product_related,
        "Product time": session.product_related_duration,
        "Exit rate": session.exit_rate,
        "Page value": session.page_values,
        "Special day closeness": session.special_day,
    }
    for name, value in numbers.items():
        if value is None or not math.isfinite(value):
            raise ValueError(f"{name} is missing.")
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
    if session.exit_rate > 1 or session.special_day > 1:
        raise ValueError("Exit rate and special day closeness must be between 0 and 1.")

    for name, pages, seconds in (
        ("Administrative", session.administrative, session.administrative_duration),
        ("Informational", session.informational, session.informational_duration),
        ("Product", session.product_related, session.product_related_duration),
    ):
        if pages == 0 and seconds > 0:
            raise ValueError(f"{name} time must be 0 when no {name.lower()} pages were visited.")

    if session.month not in MONTHS:
        raise ValueError(f"Unknown month: {session.month}")
    if session.visitor_type not in VISITOR_TYPES:
        raise ValueError(f"Unknown visitor type: {session.visitor_type}")


def raw_features(session):
    """Encode a session as a one-row frame in training column order, unscaled."""
    validate(session)
    values = {
        "Administrative": session.administrative,
        "Administrative_Duration": session.administrative_duration,
        "Informational": session.informational,
        "Informational_Duration": session.informational_duration,
        "ProductRelated": session.product_related,
        "ProductRelated_Duration": session.product_related_duration,
        "ExitRates": session.exit_rate,
        "PageValues": session.page_values,
        "SpecialDay": session.special_day,
        "Weekend": session.weekend,
        "IsHolidaySeason": session.month in ("Nov", "Dec"),
    }
    # The first level of each category (Aug, New_Visitor, and 1 for the numeric
    # codes) was dropped in training, so it has no column and stays all zeros.
    for column in (
        f"Month_{session.month}",
        f"VisitorType_{session.visitor_type}",
        f"OperatingSystems_{session.operating_system}",
        f"Browser_{session.browser}",
        f"TrafficType_{session.traffic_type}",
    ):
        if column in FEATURE_COLUMNS:
            values[column] = 1
    row = pd.DataFrame([values]).reindex(columns=FEATURE_COLUMNS, fill_value=0)
    return row.astype(float)


def scale(raw):
    """Standardize numeric features with the training mean and deviation."""
    scaled = raw.copy()
    for column, stats in SCALER.items():
        scaled[column] = (raw[column] - stats["mean"]) / stats["scale"]
    return scaled
