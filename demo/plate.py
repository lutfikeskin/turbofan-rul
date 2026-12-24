"""Etkileşimli motor kesiti ile Streamlit sensör seçimini eşleştirir."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

# C-MAPSS kanal sırası. Bölümler gezinme içindir, arıza konumu tahmini değildir.
# https://doi.org/10.1109/PHM.2008.4711414
SENSORS = {
    "s_8": ("Nf", "Fan devri", "rpm"),
    "s_13": ("NRf", "Düzeltilmiş fan devri", "rpm"),
    "s_15": ("BPR", "Baypas oranı", ""),
    "s_2": ("T24", "Çıkış toplam sıcaklığı", "°R"),
    "s_11": ("Ps30", "Çıkış statik basıncı", "psia"),
    "s_3": ("T30", "Çıkış toplam sıcaklığı", "°R"),
    "s_7": ("P30", "Çıkış toplam basıncı", "psia"),
    "s_9": ("Nc", "Çekirdek devri", "rpm"),
    "s_14": ("NRc", "Düzeltilmiş çekirdek devri", "rpm"),
    "s_17": ("htBleed", "Çekilen havanın entalpisi", ""),
    "s_12": ("φ", "Yakıt debisi / Ps30", "pps/psi"),
    "s_4": ("T50", "Alçak basınç türbini çıkış sıcaklığı", "°R"),
    "s_20": ("W31", "Yüksek basınç türbini soğutma debisi", "lbm/s"),
    "s_21": ("W32", "Alçak basınç türbini soğutma debisi", "lbm/s"),
}


def sensor_label(sensor):
    return f"{sensor}  ·  {SENSORS[sensor][0]}"


def _select_sensor():
    sensor = st.session_state.engine_plate.sensor
    if sensor in SENSORS:
        st.session_state.channel = sensor


@st.cache_resource(show_spinner=False)
def _register(page):
    # Aynı HTML dosyası diskten tek başına da açılabilir.
    html, script = page.split('<script type="module">')
    return st.components.v2.component(
        "turbofan_plate",
        html=html.split("<body>")[1],
        css=html.split("<style>")[1].split("</style>")[0],
        js=script.split("</script>")[0],
    )


PAGE = Path(__file__).with_name("turbofan.html")


def engine_plate(unit, sensor, observed, prediction, source, theme=None):
    # Sunumda yalnızca seçili motora ait gözlenen geçmiş oynatılabilir.
    figure = _register(PAGE.read_text(encoding="utf-8"))
    figure(
        key="engine_plate",
        data={
            "unit": f"{int(unit):03d}",
            "sensor": sensor,
            "source": source,
            "theme": theme,
            "rul": prediction["prediction"].tolist(),
            "channels": {
                key: {
                    "symbol": symbol,
                    "label": label,
                    "scale": scale,
                    "values": observed[key].tolist(),
                }
                for key, (symbol, label, scale) in SENSORS.items()
            },
        },
        on_sensor_change=_select_sensor,
    )


def sensor_panel(sensor, observed, *, stroke="#eceeee", grid="#383a3c", dot="white"):
    symbol, label, scale = SENSORS[sensor]
    values = observed[sensor].tail(20).astype(float).tolist()
    low, high = min(values), max(values)
    points = [
        (
            294 - (len(values) - i - 1) * 288 / max(1, len(values) - 1),
            28 if low == high else 50 - 44 * (v - low) / (high - low),
        )
        for i, v in enumerate(values)
    ]
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    current = f"{values[-1]:.4f}".rstrip("0").rstrip(".").replace(".", ",")
    mean = f"{sum(values) / len(values):.2f}".replace(".", ",")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 56" preserveAspectRatio="none">
      <path d="M0 6H300 M0 28H300 M0 50H300" fill="none" stroke="{grid}" stroke-dasharray="3 4"/>
      <polyline points="{line}" stroke="{stroke}" fill="none" stroke-width="1.8" stroke-linejoin="round"/>
      <circle cx="294" cy="{points[-1][1]:.2f}" r="3.5" fill="{dot}"/>
    </svg>"""
    image = b64encode(svg.encode()).decode()
    st.html(f"""
        <section class="channel">
          <div class="overline" lang="tr">Seçili sensör <b>{sensor} · {symbol}</b></div>
          <div class="sensor-title">{label}</div>
          <div class="value">{current} <span>{scale}</span></div>
          <img class="trace" src="data:image/svg+xml;base64,{image}" alt=""/>
          <div class="channel-key"><span>Son {len(values)} döngü</span>
            <span>Ort. {mean}</span></div>
        </section>
    """)
