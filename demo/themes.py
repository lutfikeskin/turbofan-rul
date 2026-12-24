"""Sunum arayüzü için renk paletleri, sayfa arka planları ve RUL uyarı renkleri."""

from __future__ import annotations

PALETTES: dict[str, dict] = {
    "graphite": {
        "label": "Kokpit Grafit",
        "swatches": ("#141516", "#006D68", "#7892A4"),
        "accent": "#006D68",
        "secondary": "#7892A4",
        "instrument_light": False,
        "plate": {
            "panel": "#141516",
            "body": "#1b1c1d",
            "deck": "#2b2c2d",
            "line": "#a7a9ab",
            "detail": "#65676a",
            "live": "#fafafa",
            "grid": "#303133",
            "ink": "#101112",
            "sub": "#b5b7b9",
            "stroke": "#383a3c",
        },
    },
    "radar": {
        "label": "Gece Radarı",
        "swatches": ("#0D1821", "#0D9488", "#38E4C8"),
        "accent": "#0D9488",
        "secondary": "#5D8AA8",
        "instrument_light": False,
        "plate": {
            "panel": "#0D1821",
            "body": "#13222F",
            "deck": "#1C3142",
            "line": "#94B4C6",
            "detail": "#4F6E82",
            "live": "#38E4C8",
            "grid": "#1F3446",
            "ink": "#091219",
            "sub": "#9BB8C9",
            "stroke": "#243C50",
        },
    },
    "amber": {
        "label": "Avionik Kehribar",
        "swatches": ("#161411", "#B86B11", "#F2B138"),
        "accent": "#B86B11",
        "secondary": "#7E868C",
        "instrument_light": False,
        "plate": {
            "panel": "#161411",
            "body": "#201C18",
            "deck": "#302922",
            "line": "#B8AA96",
            "detail": "#6F6456",
            "live": "#F2B138",
            "grid": "#322C24",
            "ink": "#110F0D",
            "sub": "#BEB2A0",
            "stroke": "#3D352B",
        },
    },
    "cobalt": {
        "label": "Kutup Çeliği",
        "swatches": ("#101622", "#2563EB", "#70B8FF"),
        "accent": "#2563EB",
        "secondary": "#7490B2",
        "instrument_light": False,
        "plate": {
            "panel": "#101622",
            "body": "#172033",
            "deck": "#23314A",
            "line": "#9AB0CE",
            "detail": "#546A8A",
            "live": "#70B8FF",
            "grid": "#24334D",
            "ink": "#0B101A",
            "sub": "#A2B6D1",
            "stroke": "#293A57",
        },
    },
    "blueprint": {
        "label": "Teknik Kâğıt (Açık)",
        "swatches": ("#F1F5F9", "#0F5C6E", "#7C929E"),
        "accent": "#0F5C6E",
        "secondary": "#7A93A4",
        "instrument_light": True,
        "plate": {
            "panel": "#F1F5F9",
            "body": "#E7EEF4",
            "deck": "#D7E1EB",
            "line": "#334155",
            "detail": "#7C8E9E",
            "live": "#0F5C6E",
            "grid": "#CBD5E1",
            "ink": "#FFFFFF",
            "sub": "#4B5E6F",
            "stroke": "#D5DFE8",
        },
    },
}

BACKGROUNDS: dict[str, dict] = {
    "white": {
        "label": "Beyaz",
        "dark": False,
        "bg_css": "#FFFFFF",
        "surface": "#F7F8F9",
        "ink": "#17191B",
        "muted": "#5C646B",
        "rule": "#E2E6E9",
        "chart_grid": "#E5ECEF",
        "chart_axis": "#4F6472",
    },
    "paper": {
        "label": "Sıcak Kâğıt",
        "dark": False,
        "bg_css": "#F6F4EE",
        "surface": "#EFECE3",
        "ink": "#1C1A17",
        "muted": "#615B52",
        "rule": "#DED8CA",
        "chart_grid": "#E5E0D4",
        "chart_axis": "#5A5349",
    },
    "grid": {
        "label": "Milimetrik Izgara",
        "dark": False,
        "bg_css": (
            "radial-gradient(#CFD8E3 1px, transparent 1px) 0 0 / 24px 24px, "
            "#F7F9FC"
        ),
        "surface": "#EEF3F8",
        "ink": "#151D26",
        "muted": "#536270",
        "rule": "#D8E1EA",
        "chart_grid": "#DFE7F0",
        "chart_axis": "#4B6073",
    },
    "mist": {
        "label": "Buz Grisi",
        "dark": False,
        "bg_css": "linear-gradient(180deg, #EDF3F7 0%, #F8FAFC 45%, #FFFFFF 100%)",
        "surface": "#EDF3F7",
        "ink": "#141D24",
        "muted": "#526472",
        "rule": "#D7E1E8",
        "chart_grid": "#E0E9EF",
        "chart_axis": "#4B6273",
    },
    "night": {
        "label": "Koyu Kokpit",
        "dark": True,
        "bg_css": "#0E1218",
        "surface": "#161C26",
        "ink": "#EEF2F6",
        "muted": "#92A0B0",
        "rule": "#253040",
        "chart_grid": "#222D3C",
        "chart_axis": "#92A0B0",
    },
}


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def _lerp_hex(start: str, end: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_to_rgb(start)
    r2, g2, b2 = _hex_to_rgb(end)
    return f"#{round(r1 + (r2 - r1) * t):02x}{round(g1 + (g2 - g1) * t):02x}{round(b1 + (b2 - b1) * t):02x}"


def rul_status(remaining: float, *, on_light: bool = False) -> dict[str, str | float | bool]:
    """Kalan ömür azaldıkça sakin renkten kehribara ve kırmızıya geçen durum."""
    value = float(remaining)
    if on_light:
        c_safe, c_warn, c_high, c_crit = "#0F766E", "#B45309", "#DC2626", "#991B1B"
    else:
        c_safe, c_warn, c_high, c_crit = "#34D399", "#F59E0B", "#F97316", "#FF3B30"

    if value >= 95:
        color, level, label = c_safe, "safe", "Sağlıklı"
    elif value >= 55:
        color = _lerp_hex(c_safe, c_warn, (95.0 - value) / 40.0)
        level = "watch" if value < 75 else "safe"
        label = "İzleme" if value < 75 else "Sağlıklı"
    elif value >= 30:
        color = _lerp_hex(c_warn, c_high, (55.0 - value) / 25.0)
        level, label = "warn", "Dikkat"
    else:
        color = _lerp_hex(c_high, c_crit, (30.0 - max(value, 0.0)) / 30.0)
        level, label = "critical", "Kritik"

    urgency = max(0.0, min(1.0, (95.0 - value) / 85.0))
    return {
        "color": color,
        "level": level,
        "label": label,
        "urgency": urgency,
        "critical": value <= 30.0,
    }


def theme_css(palette_key: str, bg_key: str) -> str:
    """Seçili renk paleti ve arka plan için temiz dinamik CSS üret."""
    palette = PALETTES[palette_key]
    bg = BACKGROUNDS[bg_key]
    plate = palette["plate"]
    inst_fg = plate["line"] if palette["instrument_light"] else "#fafafa"
    inst_strong = "#11161A" if palette["instrument_light"] else "#ffffff"
    inst_border = f"1px solid {plate['stroke']}" if palette["instrument_light"] or bg["dark"] else "none"
    control_bg = bg["surface"] if bg["dark"] else "#ffffff"
    accent_tab = palette["plate"]["live"] if bg["dark"] and not palette["instrument_light"] else palette["accent"]

    dark_css = ""
    if bg["dark"]:
        dark_css = f"""
        [data-testid="stHeader"] {{ background: transparent !important; }}
        .stMain, .stMain p, .stMain li, .stMain label p, .stMain h1, .stMain h2, .stMain h3 {{
            color: {bg["ink"]};
        }}
        .stMain [data-testid="stCaptionContainer"] p,
        .stMain [data-testid="stMetricLabel"] p {{ color: {bg["muted"]}; }}
        .stMain [data-testid="stMetricValue"] {{ color: {bg["ink"]}; }}
        .stMain [data-baseweb="tab"] {{ color: {bg["muted"]}; }}
        .stMain [data-baseweb="select"] > div,
        .stMain button[kind="secondary"] {{
            background: {bg["surface"]};
            border-color: {bg["rule"]};
            color: {bg["ink"]};
        }}
        """

    return f"""<style>
    .stApp {{ background: {bg["bg_css"]} !important; background-attachment: fixed; }}
    .stMain {{
        --ink: {bg["ink"]};
        --muted: {bg["muted"]};
        --rule: {bg["rule"]};
        --surface: {bg["surface"]};
        --accent: {palette["accent"]};
        --accent-tab: {accent_tab};
    }}
    .mast i {{
        background: radial-gradient(circle, {palette["accent"]} 16%, {bg["surface"]} 17% 23%, transparent 24%),
            repeating-conic-gradient({bg["ink"]} 0deg 13deg, transparent 13deg 22.5deg);
        border-color: {bg["ink"]};
    }}
    .stMain [data-baseweb="tab-highlight"] {{ background-color: var(--accent-tab) !important; }}
    .stMain [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--accent-tab) !important; font-weight: 600; }}
    .st-key-controls [data-baseweb="select"] > div {{ border-color: var(--rule); background: {control_bg}; }}
    .st-key-instrument {{
        background: {plate["panel"]} !important;
        color: {inst_fg} !important;
        border: {inst_border};
        --sub: {plate["sub"]};
        --stroke: {plate["stroke"]};
        --inst-fg: {inst_fg};
        --inst-strong: {inst_strong};
    }}
    .st-key-instrument .horizon, .st-key-instrument .channel {{ color: var(--inst-fg); }}
    .st-key-instrument .overline b, .st-key-instrument .times span:first-child {{ color: var(--inst-strong); }}
    .st-key-instrument .range i {{ border-right-color: {plate["panel"]}; }}
    .st-key-instrument .range i:after {{ background: var(--inst-strong); }}
    {dark_css}
    </style>"""
