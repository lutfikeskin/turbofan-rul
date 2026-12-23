"""Döngü grafiklerinde ortak eksen, imleç ve renkler."""

import pandas as pd
import streamlit as st


def trace(frame: pd.DataFrame, columns: list[str], axis: str):
    """Yalnızca görünen döngüleri Streamlit'in Vega-Lite grafiğine gönder."""
    data = frame[["cycle", *columns]]
    end = int(data["cycle"].max())
    ticks = {"values": list(range(1, end + 1))} if end <= 6 else {"tickCount": 6}
    x = {
        "field": "cycle",
        "type": "quantitative",
        "title": "Döngü",
        "scale": {"domain": [0, max(end, 2)], "nice": False},
        "axis": {"grid": False, "format": "d", **ticks},
    }
    low, high = data[columns].min().min(), data[columns].max().max()
    padding = (high - low) * 0.06 or max(0.01, abs(high) * 0.005)
    lower = min(0, low) if axis == "Kalan döngü" else low - padding
    limits = [float(lower), float(high + padding)]
    colors = ["#7892A4", "#006D68"] if len(columns) == 2 else ["#006D68"]
    series = {
        "y": {
            "field": "value",
            "type": "quantitative",
            "title": axis,
            "scale": {"domain": limits, "nice": True, "zero": False},
        },
        "color": {
            "field": "series",
            "type": "nominal",
            "scale": {"domain": columns, "range": colors},
            "legend": {"title": None, "orient": "bottom", "direction": "horizontal"}
            if len(columns) > 1
            else None,
        },
        "strokeWidth": {
            "condition": {"test": "datum.series === 'Ölçüm'", "value": 1.3},
            "value": 2.6,
        },
    }
    fold = {"fold": columns, "as": ["series", "value"]}
    tooltip = [{"field": "cycle", "type": "quantitative", "title": "Döngü", "format": "d"}]
    tooltip.extend({"field": c, "type": "quantitative", "format": ".2f"} for c in columns)
    cursor = {
        "name": "inspected_cycle",
        "select": {
            "type": "point",
            "fields": ["cycle"],
            "nearest": True,
            "on": "pointerover",
            "clear": "pointerout",
        },
    }
    spec = {
        "height": 260,
        "encoding": {"x": x},
        "layer": [
            {"mark": "line", "transform": [fold], "encoding": series},
            {
                "mark": {"type": "point", "opacity": 0},
                "encoding": {"tooltip": tooltip},
                "params": [cursor],
            },
            {
                "mark": {"type": "point", "filled": True, "size": 60},
                "transform": [fold, {"filter": {"field": "cycle", "equal": end}}],
                "encoding": series,
            },
            {
                "mark": {"type": "rule", "color": "#4F6577", "strokeDash": [3, 3]},
                "transform": [{"filter": {"param": cursor["name"], "empty": False}}],
                "encoding": {"tooltip": tooltip},
            },
        ],
        "config": {
            "view": {"stroke": None},
            "axis": {
                "gridColor": "#E1E9ED",
                "domain": False,
                "ticks": False,
                "labelPadding": 6,
                "labelColor": "#496374",
                "titleColor": "#496374",
                "titlePadding": 10,
                "titleFontWeight": 400,
            },
        },
    }
    st.vega_lite_chart(data, spec, width="stretch", theme=None)
