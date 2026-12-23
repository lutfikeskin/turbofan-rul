"""Streamlit akışı yalnızca eğitim örneklerini ve kayıtlı sonuçları kullanır."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.components.v2.component_manager import BidiComponentManager
from streamlit.testing.v1 import AppTest, app_test

from src.features import FEATURE_SENSORS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def component_registry():
    # Streamlit 1.51 AppTest, v2 kayıt defteri yerine boş bir Mock oluşturuyor.
    # Sunucudaki gibi aynı gerçek kayıt defterini her etkileşimde yeniden kullan.
    runtime = partial(MagicMock, bidi_component_registry=BidiComponentManager())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app_test, "MagicMock", runtime)
        yield


def run_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.error
    return app


def horizon(app):
    return next(x.proto.body for x in app.get("html") if 'class="horizon"' in x.proto.body)


def test_replay_contains_only_selected_engine_and_observed_cycles():
    app = run_app()
    sample = pd.read_csv(ROOT / "data" / "ornek_motorlar.csv")
    for unit, cycle in [(1, 134), (1, 170), (2, 1)]:
        app.selectbox[0].set_value(unit).run()
        app.slider[0].set_value(cycle).run()
        plate = json.loads(app.get("bidi_component")[0].proto.json)
        assert plate["unit"] == f"{unit:03d}"
        assert plate["sensor"] == app.selectbox[1].value
        assert len(plate["rul"]) == cycle
        assert set(plate["channels"]) == set(FEATURE_SENSORS)
        expected = sample.loc[sample.unit == unit].head(cycle)
        for key, channel in plate["channels"].items():
            assert channel["values"] == pytest.approx(expected[key].tolist())
        if cycle == 170:
            assert round(plate["rul"][133], 1) == 65.5
            assert round(plate["rul"][-1], 1) == 29.0


def test_engine_controls_and_predictions():
    app = run_app()
    assert [t.label for t in app.tabs] == ["Motor inceleme", "Model sonuçları"]
    assert app.selectbox[0].value == 1 and app.slider[0].value == 134
    assert app.selectbox[1].value == "s_11"
    initial = horizon(app)
    assert "65,5" in initial
    app.selectbox[1].set_value("s_21").run()
    assert horizon(app) == initial
    assert app.subheader[0].value == "s_21 sensör geçmişi"
    app.selectbox[0].set_value(2).run()
    assert app.slider[0].max == 287
    app.slider[0].set_value(1).run()
    assert not app.error and not app.exception
    assert "1. döngü" in horizon(app)
    assert len(app.get("arrow_vega_lite_chart")) == 2
    for graph in app.get("arrow_vega_lite_chart"):
        assert json.loads(graph.proto.spec)["encoding"]["x"]["axis"]["values"] == [1]
    assert [x.proto.label for x in app.get("download_button")] == [
        "Örnek CSV indir",
        "Tahminleri indir",
    ]


def test_results_separate_validation_and_test():
    app = run_app()
    assert [x.value for x in app.metric[:3]] == ["Random Forest", "36,69 döngü", "24,65 döngü"]
    table, worst = (x.value for x in app.dataframe)
    assert len(table) == 12 and table["Motor RMSE"].is_monotonic_increasing
    assert list(table.Model).count("LSTM") == 2
    assert len(worst) == 5 and worst.iloc[0]["Motor"] == 69
    assert any("25,59" in x.value and "18,45" in x.value for x in app.markdown)


def test_same_cut_comparison_uses_out_of_fold_predictions():
    app = run_app()
    assert app.selectbox[2].value == "lstm" and app.selectbox[3].value == 69
    assert app.metric[3].label == "Gerçek ömür · 28. döngü"
    assert [x.value for x in app.metric[3:]] == ["334 döngü", "155,85 döngü", "233,32 döngü"]
    assert any("**52**" in x.value and "**48**" in x.value for x in app.markdown)
    app.selectbox[2].set_value("linear85").run()
    app.selectbox[3].set_value(64).run()
    assert not app.error and not app.exception
    assert [x.value for x in app.metric[3:]] == ["10 döngü", "6,65 döngü", "-50,30 döngü"]
