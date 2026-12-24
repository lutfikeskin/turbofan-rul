"""Döngü grafiklerinde ortak eksen, imleç ve renkler."""

import pandas as pd
import streamlit as st


def trace(
    frame: pd.DataFrame,
    columns: list[str],
    axis: str,
    *,
    colors: list[str] | None = None,
    grid_color: str = "#E1E9ED",
    axis_color: str = "#496374",
    critical_threshold: float | None = None,
):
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
    if colors is None:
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
            "legend": {"title": None, "orient": "bottom", "direction": "horizontal", "labelColor": axis_color}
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
    layers = []
    if critical_threshold is not None and limits[1] > 0:
        cap = min(float(critical_threshold), limits[1])
        layers.append(
            {
                "data": {"values": [{"y0": 0.0, "y1": cap}]},
                "mark": {"type": "rect", "color": "#EF4444", "opacity": 0.08},
                "encoding": {
                    "x": {"value": 0},
                    "x2": {"value": "width"},
                    "y": {"field": "y0", "type": "quantitative"},
                    "y2": {"field": "y1", "type": "quantitative"},
                },
            }
        )
        layers.append(
            {
                "data": {"values": [{"threshold": float(critical_threshold)}]},
                "mark": {
                    "type": "rule",
                    "color": "#EF4444",
                    "strokeDash": [4, 4],
                    "strokeWidth": 1.2,
                    "opacity": 0.7,
                },
                "encoding": {"y": {"field": "threshold", "type": "quantitative"}},
            }
        )
    layers.extend(
        [
            {"mark": "line", "transform": [fold], "encoding": series},
            {
                "mark": {"type": "point", "opacity": 0},
                "encoding": {"tooltip": tooltip},
                "params": [cursor],
            },
            {
                "mark": {"type": "point", "filled": True, "size": 64},
                "transform": [fold, {"filter": {"field": "cycle", "equal": end}}],
                "encoding": series,
            },
            {
                "mark": {"type": "rule", "color": axis_color, "strokeDash": [3, 3]},
                "transform": [{"filter": {"param": cursor["name"], "empty": False}}],
                "encoding": {"tooltip": tooltip},
            },
        ]
    )
    spec = {
        "height": 260,
        "background": "transparent",
        "encoding": {"x": x},
        "layer": layers,
        "config": {
            "view": {"stroke": None},
            "axis": {
                "gridColor": grid_color,
                "domain": False,
                "ticks": False,
                "labelPadding": 6,
                "labelColor": axis_color,
                "titleColor": axis_color,
                "titlePadding": 10,
                "titleFontWeight": 400,
            },
        },
    }
    st.vega_lite_chart(data, spec, width="stretch", theme=None)
