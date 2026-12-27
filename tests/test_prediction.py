import numpy as np
import pandas as pd
import pytest
from prediction import EXAMPLE, clean_dataset, encode, haversine, load_model, predict, validate


@pytest.fixture(scope="module")
def bundle():
    return load_model()


def test_haversine():
    assert haversine(0, 0, 0, 0) == 0
    assert haversine(0, 0, 0, 1) == pytest.approx(111.195, abs=.01)


def test_training_data():
    data = clean_dataset()
    assert len(data) == 45162
    assert (data.distance_km < 100).all()
    assert data["Time_taken(min)"].notna().all()


def test_feature_order(bundle):
    data = pd.DataFrame([EXAMPLE, {**EXAMPLE, "Road_traffic_density": "Jam"}])
    encoded = encode(data)
    assert list(encoded.columns) == list(bundle["feature_names"])
    assert encoded.shape == (2, 21)
    assert encoded["Road_traffic_density"].tolist() == [1, 3]


def test_prediction_and_batch(bundle):
    row = pd.DataFrame([EXAMPLE])
    single = predict(row, bundle)
    batch = predict(pd.concat([row, row]), bundle)
    assert np.isfinite(batch).all() and (batch > 0).all()
    assert batch == pytest.approx([single[0], single[0]])
    assert bundle["metadata"]["r2"] > .8
    assert bundle["metadata"]["rmse"] < 4.1


@pytest.mark.parametrize("changes", [
    {"Road_traffic_density": "unknown"}, {"distance_km": 100}, {"order_hour": 24},
    {"Delivery_person_Ratings": 5.1}, {"multiple_deliveries": .5},
    {"Type_of_vehicle": None}, {"City": "invalid"}, {"Festival": "Maybe"}
])
def test_bad_inputs(changes):
    with pytest.raises(ValueError, match="Row 1"):
        validate(pd.DataFrame([{**EXAMPLE, **changes}]))


def test_missing_column():
    with pytest.raises(ValueError, match="Missing columns"):
        validate(pd.DataFrame([EXAMPLE]).drop(columns=["City"]))


def test_input_reordering(bundle):
    row = pd.DataFrame([EXAMPLE])
    assert predict(row, bundle) == pytest.approx(predict(row[row.columns[::-1]], bundle))
