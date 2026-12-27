from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_single_order():
    at = AppTest.from_file(str(APP)).run(timeout=45)
    assert not at.exception
    assert at.main.title[0].value == "Food delivery time prediction"
    at.button[0].click().run(timeout=45)
    assert not at.exception
    assert "estimate" in at.session_state
    assert at.session_state["estimate"][1] > 0


def test_coordinate_mode():
    at = AppTest.from_file(str(APP)).run(timeout=45)
    at.main.radio[0].set_value("Calculate from coordinates").run(timeout=45)
    assert not at.exception
    at.button[0].click().run(timeout=45)
    assert not at.exception
    row, eta = at.session_state["estimate"]
    assert 2 < row["distance_km"] < 4
    assert eta > 0


def test_other_pages():
    at = AppTest.from_file(str(APP)).run(timeout=45)
    at.sidebar.radio[0].set_value("Batch predictions").run(timeout=45)
    assert not at.exception
    assert at.main.title[0].value == "Batch delivery predictions"
    at.sidebar.radio[0].set_value("Model insights").run(timeout=45)
    assert not at.exception
    assert at.main.title[0].value == "Model insights"
