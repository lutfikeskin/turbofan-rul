"""Çalıştırmak için proje kökünde streamlit run app.py kullanın."""

import hashlib
import json
from base64 import b64encode
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from demo.plate import SENSORS, engine_plate, sensor_label, sensor_panel
from demo.themes import BACKGROUNDS, PALETTES, rul_status, theme_css
from src.charts import trace
from src.data import load_cycles
from src.features import FEATURE_SENSORS
from src.predict import check_history, predict_history

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "fd001.joblib"
REPORTS = ROOT / "reports"
TRAIN = ROOT / "data" / "raw" / "train_FD001.txt"
SAMPLE = ROOT / "data" / "ornek_motorlar.csv"
ASSETS = ROOT / "demo" / "assets"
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


def lifetime_chart(cuts: pd.DataFrame, palette: dict, bg: dict):
    lifetimes = pd.DataFrame({"life": cuts["cycle"] + cuts["rul"]})
    spec = {
        "height": 205,
        "background": "transparent",
        "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3, "color": palette["accent"]},
        "encoding": {
            "x": {
                "field": "life",
                "bin": {"maxbins": 14},
                "title": "Toplam ömür (döngü)",
                "axis": {"grid": False},
            },
            "y": {"aggregate": "count", "title": "Motor"},
            "tooltip": [
                {"field": "life", "bin": {"maxbins": 14}, "title": "Ömür aralığı"},
                {"aggregate": "count", "title": "Motor sayısı"},
            ],
        },
        "config": {
            "view": {"stroke": None},
            "axis": {
                "gridColor": bg["chart_grid"],
                "domain": False,
                "ticks": False,
                "labelPadding": 6,
                "labelColor": bg["chart_axis"],
                "titleColor": bg["chart_axis"],
                "titlePadding": 8,
                "titleFontWeight": 400,
            },
        },
    }
    st.vega_lite_chart(lifetimes, spec, width="stretch", theme=None)


@st.cache_data(show_spinner=False)
def _photo_data_uri(name: str) -> str:
    raw = (ASSETS / name).read_bytes()
    return "data:image/jpeg;base64," + b64encode(raw).decode()


def photo_frame(name: str, caption: str, *, tall: bool = False):
    cls = "slide-photo is-tall" if tall else "slide-photo"
    st.html(f"""
        <figure class="{cls}">
          <img src="{_photo_data_uri(name)}" alt="{caption}"/>
          <figcaption>{caption}</figcaption>
        </figure>
    """)


def overview(cuts: pd.DataFrame, palette: dict, bg: dict):
    lifetimes = cuts["cycle"] + cuts["rul"]
    intro_l, intro_r = st.columns([1.28, 1], gap="large", vertical_alignment="center")
    with intro_l:
        st.html(f"""
            <div class="slide-head">
              <h2>Uçak motoru arızalanmadan ne kadar önce görebiliriz?</h2>
              <p>
                Havacılıkta motoru <b>erken sökmek</b> sağlam parça ömrünü ve yüksek bakım bütçesini boşa harcar;
                <b>geç kalmak</b> ise plansız sefer iptali (AOG) ve kritik emniyet riski doğurur.
                NASA C-MAPSS FD001 sensör geçmişinden kalan kullanım ömrünü (<b>RUL</b>) öngörerek bakımı tam zamanında planlamayı hedefliyoruz.
              </p>
            </div>
            <div class="stakes-row">
              <div><b>Erken müdahale</b><span>Gereksiz parça &amp; maliyet</span></div>
              <div><b>Geç müdahale</b><span>Plansız arıza &amp; risk</span></div>
              <div class="is-goal"><b>Kestirimci bakım</b><span>Veriyle doğru zamanlama</span></div>
            </div>
            <div class="stat-grid">
              <div class="stat-tile is-primary"><b>100 motor</b><span>20.631 döngü satırı</span></div>
              <div class="stat-tile"><b>{int(lifetimes.min())}–{int(lifetimes.max())}</b><span>Ömür aralığı (medyan {int(lifetimes.median())})</span></div>
              <div class="stat-tile"><b>14 / 21</b><span>Seçilen sensör (7 sabit + s_6 hariç)</span></div>
              <div class="stat-tile"><b>85 özellik</b><span>Rolling/diff · LSTM 20×15</span></div>
            </div>
        """)
    with intro_r:
        photo_frame("nasa_turbofan.jpg", "NASA Glenn · Yüksek baypaslı turbofan testi (GRC-2015-C-04209)", tall=True)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.subheader("100 eğitim motorunun ömür dağılımı")
        lifetime_chart(cuts, palette, bg)
        st.html("""
            <div class="eq-line">
              <span>Motor 001 hedef hesabı</span>
              <code>192 − 134 = <b>58 döngü</b></code>
            </div>
        """)

    with right:
        st.subheader("Veri ve doğrulama kuralları")
        st.html("""
            <dl class="spec-list">
              <div><dt>Özellikler</dt><dd>Son 5 ve 20 döngülük ortalama/std + anlık fark (85 sütun); LSTM ham 20×15 pencere alır.</dd></div>
              <div><dt>Bölme</dt><dd>5 gruplu GroupKFold: aynı motor hem eğitimde hem doğrulamada yer almaz.</dd></div>
              <div><dt>Ölçekleme</dt><dd>Scaler ve PCA yalnızca eğitim katında fit edilir (Pipeline).</dd></div>
              <div><dt>Ölçüm</dt><dd>Her doğrulama motorundan tek sabit kesim (100 tahmin). Test seti seçimde açılmaz.</dd></div>
            </dl>
        """)
        with st.expander("Kullanılan 14 sensör"):
            rows = [
                {"Kod": k, "Sembol": sym, "Ölçüm": lbl, "Birim": unit or "—"}
                for k, (sym, lbl, unit) in SENSORS.items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=250)


def horizon(cycle, remaining, model, *, on_light=False):
    share = 100 * cycle / (cycle + max(remaining, 0))
    status = rul_status(remaining, on_light=on_light)
    tone = status["color"]
    crit_cls = " is-critical" if status["critical"] else ""
    st.html(f"""
        <section class="horizon{crit_cls}" style="--rul-color:{tone};">
          <div class="overline" lang="tr">
            <span>Tahmini kalan ömür <b>RUL</b></span>
            <span class="rul-state">{status["label"]}</span>
          </div>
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


def demo(bundle, importer, palette: dict, bg: dict):
    full = TRAIN.is_file()
    available = full or SAMPLE.is_file()
    with importer.popover("CSV yükle", icon=":material/upload:", width="stretch"):
        st.write("İlk döngüden itibaren tüm ölçümleri içeren CSV yükleyin.")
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
            st.info("Ölçüm dosyanı yükle veya örnek motorlar için veriyi indir.")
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
        st.error("Bu ölçümlerle tahmin üretilemedi. Sensör değerlerini kontrol edin.")
        return

    latest_rul = float(prediction["prediction"].iloc[-1])
    plate_theme = {"vars": palette["plate"], "light": palette["instrument_light"]}
    rul_chart_tone = rul_status(latest_rul, on_light=not bg["dark"])["color"]

    with st.container(key="instrument"):
        scene, panel = st.columns([2.23, 1], gap=None, vertical_alignment="center")
        with scene:
            engine_plate(unit, sensor, observed, prediction, source, theme=plate_theme)
        with panel:
            horizon(
                cycle,
                latest_rul,
                model_name(bundle["name"]),
                on_light=palette["instrument_light"],
            )
            sensor_panel(
                sensor,
                observed,
                stroke=palette["plate"]["live"],
                grid=palette["plate"]["stroke"],
                dot=palette["plate"]["live"],
            )

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader(f"{sensor} sensör geçmişi")
        observed["Ölçüm"] = observed[sensor]
        observed["20 döngülük ortalama"] = observed[sensor].rolling(20, min_periods=1).mean()
        trace(
            observed,
            ["Ölçüm", "20 döngülük ortalama"],
            "Sensör değeri",
            colors=[palette["secondary"], palette["accent"]],
            grid_color=bg["chart_grid"],
            axis_color=bg["chart_axis"],
        )
    with right:
        st.subheader("Kalan ömür tahminleri")
        trace(
            prediction.rename(columns={"prediction": "Tahmin"}),
            ["Tahmin"],
            "Kalan döngü",
            colors=[rul_chart_tone],
            grid_color=bg["chart_grid"],
            axis_color=bg["chart_axis"],
            critical_threshold=30.0,
        )

    foot_l, foot_r = st.columns([1, 3], vertical_alignment="center")
    with foot_l:
        st.download_button(
            "Tahminleri indir",
            prediction.to_csv(index=False),
            f"motor_{int(unit):03d}_tahmin.csv",
            "text/csv",
            on_click="ignore",
        )
    with foot_r:
        st.html("""
            <div class="foot-notes">
              <span><b>Sınırlar:</b> FD001 tek çalışma koşulu ve tek arıza modunu kapsar; gerçek uçuşta kullanılmaz.</span>
              <span><b>Sonraki adımlar:</b> Asimetrik NASA kaybı, 30 pencereli / 125 sınırlı LSTM, FD002–FD004.</span>
            </div>
        """)


def compare_engines(cuts, winner, candidates):
    """Karşılaştırma, her motorun eğitim dışında kaldığı turdaki tahminlerini kullanır."""
    st.subheader("Aynı motorda iki model")
    by_unit = cuts.set_index("unit")
    baseline = (by_unit[winner] - by_unit["rul"]).abs()
    left, right = st.columns(2)

    def label(name):
        return model_name(name) + (" · 125 sınırı" if name.endswith("_125") else "")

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
        f"100 kesimde **{wins}** {label(winner)}, **{losses}** {label(challenger)} daha yakın."
    )
    if ties:
        comparison += f" ({ties} eşit)"
    st.write(comparison)
    row = by_unit.loc[unit]
    truth, first, second = st.columns(3)
    truth.metric(f"Gerçek ömür · {int(row.cycle)}. döngü", f"{int(row.rul)} döngü")
    truth.caption(f"Tur {int(row.fold)} / 5")
    for cell, name in ((first, winner), (second, challenger)):
        cell.metric(label(name), f"{number(row[name])} döngü")
        cell.caption(f"Hata {number(abs(row[name] - row.rul))}")


def evaluation(bundle, final, cuts: pd.DataFrame):
    results = pd.read_csv(REPORTS / "validation.csv").sort_values("engine_rmse")
    winner = bundle["name"]
    best = results.loc[results["model"] == winner].iloc[0]

    top_l, top_r = st.columns([1.35, 0.95], gap="large", vertical_alignment="center")
    with top_l:
        with st.container(key="kpi-grid"):
            r1 = st.columns(2, gap="medium")
            r1[0].metric("Seçilen model", model_name(winner))
            r1[1].metric("Doğrulama RMSE", number(best.engine_rmse) + " döngü")
            r2 = st.columns(2, gap="medium")
            r2[0].metric("Doğrulama MAE", number(best.engine_mae) + " döngü")
            r2[1].metric("Final testi RMSE", number(final["rmse"]) + " döngü")
    with top_r:
        photo_frame("nasa_control_room.jpg", "NASA Glenn · Propulsion Systems Lab kontrol odası (GRC-2025-C-06932)")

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
    st.caption(
        "100 sabit kesimde 85 özellikli Random Forest (36,69) birinci; XGBoost 37,66, LSTM 40,68. "
        "125 üst sınırı dört modelin tamamında doğrulama RMSE'sini artırdı."
    )

    col_cmp, col_err = st.columns([1.05, 1], gap="large")
    with col_cmp:
        compare_engines(cuts, winner, [name for name in results.model if name != winner])

    with col_err:
        err = cuts[winner] - cuts["rul"]
        abs_err = err.abs()
        near = cuts["rul"] <= 30
        young = cuts["rul"] > 125
        top5_share = 100 * (err.pow(2).nlargest(5).sum() / err.pow(2).sum())
        near_over = int((err[near] > 0).sum())

        st.subheader("Hata analizi (100 kesim)")
        st.html(f"""
            <dl class="spec-list compact">
              <div><dt class="danger">1–30 döngü ({int(near.sum())} motor)</dt><dd>MAE <b>{number(abs_err[near].mean())}</b> · {near_over}/{int(near.sum())} fazla tahmin (geç bakım riski)</dd></div>
              <div><dt>125+ döngü ({int(young.sum())} motor)</dt><dd>MAE <b>{number(abs_err[young].mean())}</b> · en büyük 5 hata kare hatanın %{number(top5_share, 1)}'ü</dd></div>
              <div><dt>Negatif tahmin</dt><dd>Doğrusal regresyon 3 motor · Random Forest <b>0</b></dd></div>
            </dl>
        """)
        errors = cuts[["unit", "cycle", "rul", winner]].copy()
        errors["Hata"] = errors[winner] - errors["rul"]
        errors.columns = ["Motor", "Döngü", "Gerçek ömür", "Tahmin", "Hata"]
        st.dataframe(
            errors.sort_values("Hata", key=abs, ascending=False).head(),
            hide_index=True,
            width="stretch",
            height=212,
            column_config={
                column: st.column_config.NumberColumn(format="%.2f") for column in ("Tahmin", "Hata")
            },
        )

    st.write(
        f"**Bağımsız final testi ({final['engines']} motor):** "
        f"RMSE **{number(final['rmse'])}**, MAE **{number(final['mae'])}** döngü."
    )
    st.caption(
        "Doğrulamada kesim rastgele, testte NASA'nın son döngüsü kullanıldı; iki skor farklı kesim dağılımlarına dayanır."
    )


def main():
    st.set_page_config(page_title="Turbofan | Kalan ömür", layout="wide")
    st.html(ROOT / "style.css")
    palette_key, bg_key = "blueprint", "grid"
    palette = PALETTES[palette_key]
    bg = BACKGROUNDS[bg_key]
    st.html(theme_css(palette_key, bg_key))

    header, importer = st.container(key="header").columns([6, 1], vertical_alignment="center")
    header.html("""
        <header class="mast"><i aria-hidden="true"></i>
        <h1>Turbofan motor ömrü</h1><span>FD001</span></header>
    """)
    try:
        final = json.loads((REPORTS / "final.json").read_text())
        bundle = load_bundle(MODEL.stat().st_mtime_ns, final["model_sha256"])
        cuts = pd.read_csv(REPORTS / "cuts.csv")
        tab_intro, tab_results, tab_demo = st.tabs(
            ["Problem ve veri", "Model sonuçları", "Motor inceleme"]
        )
        with tab_intro:
            overview(cuts, palette, bg)
        with tab_results:
            evaluation(bundle, final, cuts)
        with tab_demo:
            demo(bundle, importer, palette, bg)
    except FileNotFoundError as exc:
        st.error(f"Eksik dosya: {Path(exc.filename).name}")
        st.info("Bu dala ait models/ ve reports/ klasörlerini birlikte kullanın.")
    except (ValueError, KeyError) as exc:
        st.error(f"Kayıtlı veriler doğrulanamadı. {exc}")
        st.info("Bu dala ait models/ ve reports/ klasörlerini birlikte kullanın.")


if __name__ == "__main__":
    main()
