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

from demo.themes import BACKGROUNDS, PALETTES, rul_status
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
    return next(x.proto.body for x in app.get("html") if 'class="horizon' in x.proto.body)


def selectbox_by_label(app, prefix):
    return next(box for box in app.selectbox if box.label.startswith(prefix))


def test_replay_contains_only_selected_engine_and_observed_cycles():
    app = run_app()
    sample = pd.read_csv(ROOT / "data" / "ornek_motorlar.csv")
    for unit, cycle in [(1, 134), (1, 170), (2, 1)]:
        selectbox_by_label(app, "Motor ·").set_value(unit).run()
        app.slider[0].set_value(cycle).run()
        plate = json.loads(app.get("bidi_component")[0].proto.json)
        assert plate["unit"] == f"{unit:03d}"
        assert plate["sensor"] == selectbox_by_label(app, "Sensör").value
        assert len(plate["rul"]) == cycle
        assert set(plate["channels"]) == set(FEATURE_SENSORS)
        expected = sample.loc[sample.unit == unit].head(cycle)
        for key, channel in plate["channels"].items():
            assert channel["values"] == pytest.approx(expected[key].tolist())
        if cycle == 170:
            assert round(plate["rul"][133], 1) == 65.5
            assert round(plate["rul"][-1], 1) == 29.0


def test_engine_controls_predictions_and_rul_reddening():
    app = run_app()
    assert [t.label for t in app.tabs] == [
        "Problem ve veri",
        "Model sonuçları",
        "Motor inceleme",
    ]
    motor_box = selectbox_by_label(app, "Motor ·")
    sensor_box = selectbox_by_label(app, "Sensör")
    assert motor_box.value == 1 and app.slider[0].value == 134
    assert sensor_box.value == "s_11"

    initial = horizon(app)
    assert "65,5" in initial
    assert "is-critical" not in initial

    # 170. döngüde RUL ~29,0'a düşer -> kritik kırmızı uyarı aktif olmalı.
    app.slider[0].set_value(170).run()
    critical_html = horizon(app)
    assert "29,0" in critical_html
    assert "is-critical" in critical_html
    assert ">Kritik<" in critical_html

    # Sensör değiştirince RUL göstergesi değişmemeli, sensör alt başlığı güncellenmeli.
    app.slider[0].set_value(134).run()
    selectbox_by_label(app, "Sensör").set_value("s_21").run()
    assert horizon(app) == initial
    assert any(h.value == "s_21 sensör geçmişi" for h in app.subheader)

    selectbox_by_label(app, "Motor ·").set_value(2).run()
    assert app.slider[0].max == 287
    app.slider[0].set_value(1).run()
    assert not app.error and not app.exception
    assert "1. döngü" in horizon(app)
    # 1 ömür histogramı + 2 canlı motor grafiği = 3 Vega-Lite grafiği
    charts = app.get("arrow_vega_lite_chart")
    assert len(charts) == 3
    for graph in charts[1:]:
        assert json.loads(graph.proto.spec)["encoding"]["x"]["axis"]["values"] == [1]
    assert [x.proto.label for x in app.get("download_button")] == [
        "Örnek CSV indir",
        "Tahminleri indir",
    ]


def test_locked_blueprint_theme_and_rul_status():
    app = run_app()
    assert not any(box.label in {"Renk paleti", "Arka plan"} for box in app.selectbox)
    plate = json.loads(app.get("bidi_component")[0].proto.json)
    assert plate["theme"]["light"] is True
    assert plate["theme"]["vars"]["panel"] == PALETTES["blueprint"]["plate"]["panel"]
    assert plate["theme"]["vars"]["live"] == PALETTES["blueprint"]["plate"]["live"]
    assert BACKGROUNDS["grid"]["bg_css"] in "".join(x.proto.body for x in app.get("html"))

    # RUL düştükçe renk uyarı şiddeti artmalı ve <=30 kritik işaretlenmeli.
    safe = rul_status(120, on_light=True)
    mid = rul_status(45, on_light=True)
    crit = rul_status(15, on_light=True)
    assert safe["level"] == "safe" and not safe["critical"]
    assert mid["urgency"] > safe["urgency"]
    assert crit["critical"] and crit["urgency"] > mid["urgency"]


def test_results_separate_validation_and_test():
    app = run_app()
    metric_values = {m.label: m.value for m in app.metric}
    assert metric_values["Seçilen model"] == "Random Forest"
    assert metric_values["Doğrulama RMSE"] == "36,69 döngü"
    assert metric_values["Doğrulama MAE"] == "24,65 döngü"
    tables = [x.value for x in app.dataframe]
    # tables: 14 sensör tablosu (expander), 12 model tablosu, en büyük 5 hata tablosu
    model_table = next(t for t in tables if "Motor RMSE" in t.columns)
    worst = next(t for t in tables if "Gerçek ömür" in t.columns)
    assert len(model_table) == 12 and model_table["Motor RMSE"].is_monotonic_increasing
    assert list(model_table.Model).count("LSTM") == 2
    assert len(worst) == 5 and worst.iloc[0]["Motor"] == 69
    assert any("25,59" in x.value and "18,45" in x.value for x in app.markdown)


def test_same_cut_comparison_uses_out_of_fold_predictions():
    app = run_app()
    challenger_box = selectbox_by_label(app, "Random Forest ile karşılaştır")
    unit_box = selectbox_by_label(app, "Doğrulama motoru")
    assert challenger_box.value == "lstm" and unit_box.value == 69
    metric_values = {m.label: m.value for m in app.metric}
    assert metric_values["Gerçek ömür · 28. döngü"] == "334 döngü"
    assert metric_values["Random Forest"] == "155,85 döngü"
    assert metric_values["LSTM"] == "233,32 döngü"
    assert any("**52**" in x.value and "**48**" in x.value for x in app.markdown)

    challenger_box.set_value("linear85").run()
    selectbox_by_label(app, "Doğrulama motoru").set_value(64).run()
    assert not app.error and not app.exception
    updated = {m.label: m.value for m in app.metric}
    truth_metric = next(v for k, v in updated.items() if k.startswith("Gerçek ömür ·"))
    assert truth_metric == "10 döngü"
    assert updated["Random Forest"] == "6,65 döngü"
    assert updated["Doğrusal regresyon (85)"] == "-50,30 döngü"
