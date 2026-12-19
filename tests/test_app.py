"""Streamlit akışı yalnızca eğitim örneklerini ve kayıtlı sonuçları kullanır."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def run_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.error
    return app


def horizon(app):
    return next(x.proto.body for x in app.get("html") if 'class="horizon"' in x.proto.body)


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
