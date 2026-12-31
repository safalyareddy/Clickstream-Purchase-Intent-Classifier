from dataclasses import replace

import pytest

from purchase_intent.features import FEATURE_COLUMNS, SCALER, raw_features, scale


def test_row_has_the_training_columns_in_order(typical_session):
    assert list(raw_features(typical_session).columns) == FEATURE_COLUMNS


def test_category_encoding(typical_session):
    row = raw_features(typical_session).iloc[0]
    encoded = {c for c in FEATURE_COLUMNS[len(SCALER):] if row[c] == 1}
    assert encoded == {
        "IsHolidaySeason", "Month_Nov",
        "OperatingSystems_2", "Browser_2", "TrafficType_2",
    }


def test_baseline_categories_are_all_zeros(typical_session):
    session = replace(
        typical_session, month="Aug", operating_system=1, browser=1, traffic_type=1
    )
    assert raw_features(session).iloc[0, len(SCALER):].sum() == 0


def test_only_numeric_features_are_scaled(typical_session):
    raw = raw_features(typical_session)
    scaled = scale(raw)
    page_values = SCALER["PageValues"]
    assert scaled["PageValues"][0] == pytest.approx(
        (5.0 - page_values["mean"]) / page_values["scale"]
    )
    others = [c for c in FEATURE_COLUMNS if c not in SCALER]
    assert scaled[others].equals(raw[others])


@pytest.mark.parametrize(
    "change, message",
    [
        ({"page_values": None}, "missing"),
        ({"page_values": float("nan")}, "missing"),
        ({"product_related": -1}, "negative"),
        ({"exit_rate": 1.5}, "between 0 and 1"),
        ({"product_related": 0}, "must be 0"),
        ({"month": "Jan"}, "Unknown month"),
        ({"visitor_type": "Robot"}, "Unknown visitor type"),
    ],
)
def test_invalid_sessions_are_rejected(typical_session, change, message):
    with pytest.raises(ValueError, match=message):
        raw_features(replace(typical_session, **change))
