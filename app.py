"""Çalıştırmak için proje kökünde streamlit run app.py kullanın."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from demo.plate import engine_plate, sensor_label, sensor_panel
from src.charts import trace
from src.data import load_cycles
from src.features import FEATURE_SENSORS
from src.predict import check_history, predict_history

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "fd001.joblib"
REPORTS = ROOT / "reports"
TRAIN = ROOT / "data" / "raw" / "train_FD001.txt"
SAMPLE = ROOT / "data" / "ornek_motorlar.csv"
NAMES = {
    "mean": "Eğitim ortalaması",
    "linear14": "Doğrusal regresyon (14)",
    "linear15": "Doğrusal regresyon (15)",
    "linear85": "Doğrusal regresyon (85)",
    "pca95": "Doğrusal regresyon + PCA",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lstm": "LSTM",
}


def model_name(key):
    return NAMES[key.removesuffix("_125")]


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


@st.cache_resource(show_spinner=False)
def load_bundle(modified, expected_digest):
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != expected_digest:
        raise ValueError("Model ile kayıtlı final sonucu uyuşmuyor.")
    return joblib.load(MODEL)


@st.cache_data(show_spinner=False)
def examples(full):
    df = load_cycles("train") if full else pd.read_csv(SAMPLE)
    return df[["unit", "cycle", *FEATURE_SENSORS]]


def horizon(cycle, remaining, model):
    share = 100 * cycle / (cycle + max(remaining, 0))
    st.html(f"""
        <section class="horizon">
          <div class="overline" lang="tr">Tahmini kalan ömür <b>RUL</b></div>
          <div class="estimate"><strong>{number(remaining, 1)}</strong> döngü</div>
          <div class="timeline">
            <div class="range"><i style="width:{share:.3f}%"></i></div>
            <div class="times"><span>{cycle}. döngü</span><span>Tahmini son {number(cycle + remaining, 1)}</span></div>
          </div>
          <div class="model">{model} · {len(FEATURE_SENSORS)} sensör</div>
        </section>
    """)
    if remaining < 0:
        st.warning("Model negatif bir ömür öngördü. Bu sonuç fiziksel olarak geçersiz.")


def demo(bundle, importer):
    full = TRAIN.is_file()
    available = full or SAMPLE.is_file()
    with importer.popover("CSV yükle", icon=":material/upload:", width="stretch"):
        st.write(
            "Virgülle ayrılmış CSV’de her motorun ilk döngüsünden itibaren tüm ölçümler bulunmalı."
        )
        if available:
            st.download_button(
                "Örnek CSV indir",
                examples(full).head(100).to_csv(index=False),
                "motor_ornegi.csv",
                "text/csv",
                on_click="ignore",
            )
        uploaded = st.file_uploader("Ölçüm dosyası", type="csv")
    if uploaded is None:
        if not available:
            st.info("Ölçüm dosyanı yükle veya örnek motorlar için proje klasöründe veriyi indir.")
            st.code("python src/download_data.py", language="bash")
            return
        df = examples(full)
        source = "Eğitim verisi"
    else:
        try:
            df = pd.read_csv(uploaded)
            check_history(df)
        except (ValueError, OverflowError) as exc:
            st.error(f"Dosya okunamadı. {exc}")
            return
        source = "Yüklenen CSV"
    controls = st.container(key="controls").columns([1, 1, 2.35], gap="medium")
    unit = controls[0].selectbox(
        f"Motor · {source}",
        sorted(df["unit"].unique()),
        format_func=lambda u: f"Motor {int(u):03d}",
    )
    st.session_state.setdefault("channel", "s_11")
    sensor = controls[1].selectbox(
        "Sensör", FEATURE_SENSORS, key="channel", format_func=sensor_label
    )
    engine = df.loc[df["unit"] == unit].sort_values("cycle")
    end = int(engine["cycle"].max())
    default = end if uploaded is not None else min(134, end)
    if end == 1:
        controls[2].write("Tek ölçüm var. İlk döngü gösteriliyor.")
        cycle = 1
    else:
        cycle = controls[2].slider("Son gözlem döngüsü", 1, end, default)
    observed = engine.loc[engine["cycle"] <= cycle].copy()
    try:
        prediction = predict_history(bundle, observed)
    except (ValueError, OverflowError):
        st.error("Bu ölçümlerle tahmin üretilemedi. Sensör değerlerini ve birimlerini kontrol et.")
        return
    with st.container(key="instrument"):
        scene, panel = st.columns([2.23, 1], gap=None, vertical_alignment="center")
        with scene:
            engine_plate(unit, sensor, observed, prediction, source)
        with panel:
            horizon(
                cycle,
                float(prediction["prediction"].iloc[-1]),
                model_name(bundle["name"]),
            )
            sensor_panel(sensor, observed)
    st.caption(
        "Aynı parçaya tekrar basarak sensör değiştirin. Fan hareketi ve hava akışı temsilidir. "
        "Tahmin, seçili döngüye kadar 14 sensörden alınan ölçümlere dayanır."
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader(f"{sensor} sensör geçmişi")
        observed["Ölçüm"] = observed[sensor]
        observed["20 döngülük ortalama"] = observed[sensor].rolling(20, min_periods=1).mean()
        trace(observed, ["Ölçüm", "20 döngülük ortalama"], "Sensör değeri")
    with right:
        st.subheader("Kalan ömür tahminleri")
        trace(
            prediction.rename(columns={"prediction": "Tahmin"}),
            ["Tahmin"],
            "Kalan döngü",
        )
    st.download_button(
        "Tahminleri indir",
        prediction.to_csv(index=False),
        f"motor_{int(unit):03d}_tahmin.csv",
        "text/csv",
        on_click="ignore",
    )


def compare_engines(cuts, winner, candidates):
    """Karşılaştırma, her motorun eğitim dışında kaldığı turdaki tahminlerini kullanır."""
    st.subheader("Aynı motorda iki model")
    by_unit = cuts.set_index("unit")
    baseline = (by_unit[winner] - by_unit["rul"]).abs()
    left, right = st.columns(2)

    def label(name):
        return model_name(name) + (" · 125 döngü sınırı" if name.endswith("_125") else "")

    challenger = left.selectbox(
        f"{label(winner)} ile karşılaştır",
        candidates,
        format_func=label,
        index=candidates.index("lstm"),
    )
    units = by_unit.index.tolist()
    unit = right.selectbox(
        "Doğrulama motoru",
        units,
        index=units.index(baseline.idxmax()),
        format_func=lambda u: f"Motor {u:03d}",
    )
    other = (by_unit[challenger] - by_unit["rul"]).abs()
    wins = int((baseline < other).sum())
    losses = int((other < baseline).sum())
    ties = len(by_unit) - wins - losses
    comparison = (
        f"{len(by_unit)} sabit kesimin **{wins}** tanesinde {label(winner)}, "
        f"**{losses}** tanesinde {label(challenger)} gerçek ömre daha yakın tahmin verdi."
    )
    if ties:
        comparison += f" {ties} motorda mutlak hatalar eşit."
    st.write(comparison)
    row = by_unit.loc[unit]
    truth, first, second = st.columns(3)
    truth.metric(f"Gerçek ömür · {int(row.cycle)}. döngü", f"{int(row.rul)} döngü")
    truth.caption(f"Doğrulama turu {int(row.fold)} / 5")
    for cell, name in ((first, winner), (second, challenger)):
        cell.metric(label(name), f"{number(row[name])} döngü")
        cell.caption(f"Mutlak hata {number(abs(row[name] - row.rul))} döngü")
    st.caption(
        "Bu motoru eğitimde görmeyen modellerin tahminleri gösteriliyor. "
        "Motor inceleme sekmesindeki model 100 motorun tamamıyla yeniden eğitildi."
    )


def evaluation(bundle, final):
    results = pd.read_csv(REPORTS / "validation.csv").sort_values("engine_rmse")
    cuts = pd.read_csv(REPORTS / "cuts.csv")
    winner = bundle["name"]
    st.subheader("Motor başına tek tahmin")
    st.write(
        "Beş turda her motor yalnızca bir kez doğrulamaya girdi. "
        "100 sabit kesimde en düşük RMSE değerini veren modeli seçtik."
    )
    best = results.loc[results["model"] == winner].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Seçilen model", model_name(winner))
    b.metric("Doğrulama RMSE", number(best.engine_rmse) + " döngü")
    c.metric("Doğrulama MAE", number(best.engine_mae) + " döngü")
    table = pd.DataFrame(
        {
            "Model": results.model.map(model_name),
            "Eğitim sınırı": results.cap.map(lambda n: "Yok" if pd.isna(n) else f"{int(n)} döngü"),
            "Motor RMSE": results.engine_rmse,
            "Motor MAE": results.engine_mae,
            "Tüm döngüler RMSE": results.row_rmse,
            "Tüm döngüler MAE": results.row_mae,
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=38 + 35 * len(table),
        column_config={
            column: st.column_config.NumberColumn(format="%.2f") for column in table.columns[2:]
        },
    )
    st.caption("Tüm hatalar döngü cinsindendir. Üst sınır yalnızca eğitim hedefini etkiler.")
    compare_engines(cuts, winner, [name for name in results.model if name != winner])
    st.subheader("En büyük beş doğrulama hatası")
    errors = cuts[["unit", "cycle", "rul", winner]].copy()
    errors["Hata"] = errors[winner] - errors["rul"]
    errors.columns = ["Motor", "Döngü", "Gerçek ömür", "Tahmin", "Hata"]
    st.dataframe(
        errors.sort_values("Hata", key=abs, ascending=False).head(),
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(format="%.2f") for column in ("Tahmin", "Hata")
        },
    )
    st.caption("Pozitif hata, modelin kalan ömrü olduğundan uzun tahmin ettiğini gösterir.")
    st.subheader("Bağımsız final testi")
    st.write(
        f"{final['engines']} test motorunun son ölçümünde RMSE "
        f"**{number(final['rmse'])}** ve MAE **{number(final['mae'])}** döngü."
    )
    st.caption(
        "Doğrulamada gözlem döngüsünü rastgele seçtik. Testte NASA’nın verdiği son döngüyü kullandık. "
        "Bu nedenle iki hata arasındaki fark tek başına modelin iyileştiğini göstermez."
    )


def main():
    st.set_page_config(page_title="Turbofan | Kalan ömür", layout="wide")
    st.html(ROOT / "style.css")
    header, importer = st.container(key="header").columns([6, 1], vertical_alignment="center")
    header.html("""
        <header class="mast"><i aria-hidden="true"></i>
        <h1>Turbofan motor ömrü</h1><span>NASA C-MAPSS / FD001</span></header>
    """)
    try:
        final = json.loads((REPORTS / "final.json").read_text())
        bundle = load_bundle(MODEL.stat().st_mtime_ns, final["model_sha256"])
        analysis, validation = st.tabs(["Motor inceleme", "Model sonuçları"])
        with analysis:
            demo(bundle, importer)
        with validation:
            evaluation(bundle, final)
    except FileNotFoundError as exc:
        st.error(f"Eksik dosya: {Path(exc.filename).name}")
        st.info("Bu dala ait models/ ve reports/ klasörlerini birlikte kullanın.")
    except (ValueError, KeyError) as exc:
        st.error(f"Kayıtlı veriler doğrulanamadı. {exc}")
        st.info("Bu dala ait models/ ve reports/ klasörlerini birlikte kullanın.")
    st.divider()
    st.caption(
        "FD001 simülasyonu tek çalışma koşulunu ve tek arıza türünü kapsar. "
        "Gerçek uçuş veya bakım kararlarında kullanılamaz."
    )


if __name__ == "__main__":
    main()
