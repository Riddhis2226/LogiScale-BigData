"""LogiScale Control Tower: Executive Supply Chain Analytics & AI Operations Platform.

Run locally:
    uv run streamlit run app.py
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from google.genai.errors import APIError
from plotly.subplots import make_subplots

from src.appwrite_store import AppwriteGoldStore
from src.gemini_copilot import ExecutiveBrief, GeminiSupplyChainCopilot

st.set_page_config(
    page_title="LogiScale Control Tower",
    page_icon=":truck:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _stretch_kwargs() -> dict[str, Any]:
    """Use `width='stretch'` on Streamlit >= 1.50; `use_container_width=True` earlier."""
    match = re.match(r"(\d+)\.(\d+)", st.__version__)
    if match is None:
        return {"width": "stretch"}
    version = (int(match.group(1)), int(match.group(2)))
    return {"width": "stretch"} if version >= (1, 50) else {"use_container_width": True}


STRETCH: dict[str, Any] = _stretch_kwargs()

# --------------------------------------------------------------------------------------
# Business constants
# --------------------------------------------------------------------------------------
OTIF_TARGET_PCT = 85.0
HOLDING_COST_PER_UNIT_USD = 2.5
LATE_RISK_THRESHOLD_PCT = 75.0
TOP_N_ROUTES = 10
TOP_N_CORRIDORS = 5
QUEUE_ROWS = 80
WEBGL_SCATTER_THRESHOLD = 2_000
ADVISOR_HISTORY_LIMIT = 12

HORIZONS: dict[str, int] = {"Full Year (365 Days)": 0, "Last 90 Days": 90, "Last 30 Days": 30}

SERVICE_LEVELS: dict[str, float] = {
    "90% Service Level": 1.28,
    "95% Service Level (Standard)": 1.645,
    "97.5% Service Level": 1.96,
    "99% Service Level (Critical)": 2.33,
}
DEFAULT_SERVICE_LEVEL = "95% Service Level (Standard)"

# Theme-neutral, colorblind-safe accents that stay crisp on both Light and Dark Streamlit themes.
ACCENT = {
    "sky": "#0284c7",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#e11d48",
    "indigo": "#6366f1",
    "slate": "#64748b",
    "corridor": "rgba(225, 29, 72, 0.58)",
    "band": "rgba(2, 132, 199, 0.14)",
}
GRID_COLOR = "rgba(128, 128, 128, 0.16)"

# Stable colour per region so a region keeps its colour whichever filter is active.
REGION_COLORS: dict[str, str] = {
    "North": ACCENT["sky"],
    "South": ACCENT["indigo"],
    "West": ACCENT["amber"],
    "East": ACCENT["rose"],
    "Central": ACCENT["emerald"],
}

CHART_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}

FEATURE_LABELS: dict[str, str] = {
    "weather": "Weather Conditions",
    "carrier": "Carrier Partner",
    "region": "Operating Region",
    "route_id": "Shipping Route",
    "distance_km": "Route Distance (km)",
    "planned_transit_min": "Scheduled Transit Time",
    "gps_ping_count": "GPS Signal Coverage",
    "experience_years": "Driver Experience",
    "safety_score": "Driver Safety Rating",
    "dow": "Day of Week",
    "month": "Season / Month",
    "is_weekend": "Weekend Dispatch",
}

MODEL_LABELS: dict[str, str] = {
    "SMA_7D": "7-Day Moving Avg",
    "LightGBM": "ML Demand Model",
    "PyTorch_TFT": "Deep Learning Range",
}

QUICK_PROMPTS: list[str] = [
    "Which 3 routes have the worst delays and highest detention costs?",
    "Compare all 5 regions on OTIF rate, detention cost, and stockout risk.",
    "Which carriers and weather conditions drive the highest predicted delays?",
    "Which warehouses need urgent restocking right now and what is their 14-day outlook?",
]


@dataclass(frozen=True)
class ScaleSpec:
    """Projected infrastructure footprint for a shipment-volume tier."""

    storage: str
    cluster: str
    runtime: str
    cost: str
    note: str


SCALE_TIERS: dict[str, ScaleSpec] = {
    "1x Current (5M Shipments)": ScaleSpec(
        "70.3 MB compressed",
        "Single-Node Dev Cluster",
        "35.4 sec daily batch",
        "$0 / month",
        "Current verified benchmark with 100% row parity.",
    ),
    "10x Regional Growth (50M Shipments)": ScaleSpec(
        "~0.70 GB compressed",
        "1 Driver + 4 Spot Workers (16 GB each)",
        "~2.1 min daily batch",
        "$14 - $28 / month",
        "Estimate: single-machine pandas runs out of RAM; adaptive cloud Spark handles skew seamlessly.",
    ),
    "100x Enterprise (500M Shipments)": ScaleSpec(
        "~7.0 GB compressed",
        "1 Driver + 16 Spot Workers (32 GB each)",
        "~6.5 min daily batch",
        "$120 - $210 / month",
        "Estimate: date-partitioned incremental loads keep executive dashboards sub-second.",
    ),
}

REGION_HUBS: dict[str, list[tuple[str, float, float]]] = {
    "North": [
        ("New Delhi", 28.6139, 77.2090),
        ("Gurugram", 28.4595, 77.0266),
        ("Noida", 28.5355, 77.3910),
        ("Jaipur", 26.9124, 75.7873),
        ("Chandigarh", 30.7333, 76.7794),
        ("Lucknow", 26.8467, 80.9462),
        ("Ludhiana", 30.9010, 75.8573),
        ("Kanpur", 26.4499, 80.3319),
        ("Amritsar", 31.6340, 74.8723),
        ("Agra", 27.1767, 78.0081),
        ("Dehradun", 30.3165, 78.0322),
        ("Varanasi", 25.3176, 82.9739),
    ],
    "South": [
        ("Bengaluru", 12.9716, 77.5946),
        ("Chennai", 13.0827, 80.2707),
        ("Hyderabad", 17.3850, 78.4867),
        ("Kochi", 9.9312, 76.2673),
        ("Coimbatore", 11.0168, 76.9558),
        ("Visakhapatnam", 17.6868, 83.2185),
        ("Mysuru", 12.2958, 76.6394),
        ("Madurai", 9.9252, 78.1198),
        ("Vijayawada", 16.5062, 80.6480),
        ("Thiruvananthapuram", 8.5241, 76.9366),
        ("Mangaluru", 12.9141, 74.8560),
        ("Tiruchirappalli", 10.7905, 78.7047),
    ],
    "West": [
        ("Mumbai", 19.0760, 72.8777),
        ("Pune", 18.5204, 73.8567),
        ("Ahmedabad", 23.0225, 72.5714),
        ("Surat", 21.1702, 72.8311),
        ("Vadodara", 22.3072, 73.1812),
        ("Nashik", 19.9975, 73.7898),
        ("Rajkot", 22.3039, 70.8022),
        ("Thane", 19.2183, 72.9781),
        ("Aurangabad", 19.8762, 75.3433),
        ("Panaji", 15.4909, 73.8278),
        ("Kolhapur", 16.7050, 74.2433),
        ("Bhavnagar", 21.7645, 72.1519),
    ],
    "East": [
        ("Kolkata", 22.5726, 88.3639),
        ("Bhubaneswar", 20.2961, 85.8245),
        ("Patna", 25.5941, 85.1376),
        ("Ranchi", 23.3441, 85.3096),
        ("Guwahati", 26.1445, 91.7362),
        ("Jamshedpur", 22.8046, 86.2029),
        ("Siliguri", 26.7271, 88.3953),
        ("Durgapur", 23.5204, 87.3119),
        ("Cuttack", 20.4625, 85.8830),
        ("Asansol", 23.6889, 86.9661),
        ("Silchar", 24.8333, 92.7789),
        ("Puri", 19.8135, 85.8312),
    ],
    "Central": [
        ("Indore", 22.7196, 75.8577),
        ("Bhopal", 23.2599, 77.4126),
        ("Nagpur", 21.1458, 79.0882),
        ("Raipur", 21.2514, 81.6296),
        ("Jabalpur", 23.1815, 79.9864),
        ("Gwalior", 26.2183, 78.1828),
        ("Bilaspur", 22.0797, 82.1391),
        ("Ujjain", 23.1765, 75.7885),
        ("Bhilai", 21.1938, 81.3509),
        ("Sagar", 23.8388, 78.7378),
        ("Satna", 24.6005, 80.8322),
        ("Korba", 22.3595, 82.7501),
    ],
}


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _assign_accurate_hub_coords(wh: pd.DataFrame) -> pd.DataFrame:
    """Map each warehouse deterministically to a real Indian city inside its true region."""
    df = wh.sort_values(["region", "warehouse_id"]).copy()
    cities: list[str] = []
    lats: list[float] = []
    lons: list[float] = []
    region_counters: dict[str, int] = {}
    for row in df.itertuples(index=False):
        reg = str(row.region)
        idx = region_counters.get(reg, 0)
        region_counters[reg] = idx + 1
        hub_list = REGION_HUBS.get(reg, REGION_HUBS["Central"])
        city, lat, lon = hub_list[idx % len(hub_list)]
        cities.append(city)
        lats.append(lat)
        lons.append(lon)
    df["hub_city"] = cities
    df["lat"] = lats
    df["lon"] = lons
    return df


def _scope(df: pd.DataFrame, region: str) -> pd.DataFrame:
    """Restrict a frame with a `region` column to the selected scope."""
    return df if region == "ALL" else df[df["region"] == region]


def _is_native_dark_theme() -> bool:
    """Read Streamlit's active native theme without overriding it."""
    ctx = getattr(st, "context", None)
    theme_info = getattr(ctx, "theme", None)
    return str(getattr(theme_info, "type", "light")).lower() == "dark"


def _clean_feature_name(raw: str) -> str:
    return FEATURE_LABELS.get(raw, raw.replace("_", " ").title())


def _clean_model_name(raw: str) -> str:
    return MODEL_LABELS.get(raw, raw.replace("_", " "))


def _md_safe(text: str) -> str:
    """Escape bare dollar signs so st.markdown renders currency instead of LaTeX."""
    return re.sub(r"(?<!\\)\$", r"\\$", str(text))


def _padded_range(
    values: pd.Series | list[float],
    *,
    min_pad: float = 0.5,
    pad_frac: float = 0.15,
    floor: float | None = 0.0,
    cap: float | None = None,
) -> list[float] | None:
    """Return a padded [lo, hi] axis range, or None when there is nothing to plot."""
    series = pd.Series(values, dtype="float64").dropna()
    if series.empty:
        return None
    lo, hi = float(series.min()), float(series.max())
    pad = max((hi - lo) * pad_frac, min_pad)
    lo, hi = lo - pad, hi + pad
    if floor is not None:
        lo = max(floor, lo)
    if cap is not None:
        hi = min(cap, hi)
    return [lo, hi]


def _format_brief_markdown(brief: ExecutiveBrief, region: str) -> str:
    """Format an ExecutiveBrief as a clean downloadable Markdown report."""
    scope = "All Regions" if region == "ALL" else f"{region} Region"
    lines = [
        f"# LogiScale Executive Disruption Brief ({scope})",
        "",
        f"**Headline:** {brief.headline}",
        "",
        "## Top Delay Risks",
        *[f"- {item}" for item in brief.top_delay_risks],
        "",
        "## Inventory & Restocking Actions",
        *[f"- {item}" for item in brief.inventory_actions],
        "",
        "## Cost-Saving Playbooks",
        *[f"- {item}" for item in brief.cost_saving_playbooks],
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
LAYOUT_CSS = """
<style>
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1560px;
    }
    /* Subtle adaptive banner using Streamlit's own CSS variables */
    .ls-banner {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 14px;
        padding: 1rem 1.35rem;
        margin-bottom: 1rem;
    }
    .ls-banner-title {
        margin: 0.35rem 0 0.15rem 0;
        font-size: clamp(1.25rem, 2.2vw, 1.75rem);
        font-weight: 700;
        line-height: 1.2;
        color: var(--text-color);
    }
    .ls-banner-sub {
        font-size: 0.85rem;
        opacity: 0.80;
        color: var(--text-color);
    }
    .ls-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #10b981;
        background: rgba(16, 185, 129, 0.13);
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .ls-live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10b981;
    }
    /* Dynamic auto-fit KPI grid: smoothly reflows 5 -> 3 -> 2 -> 1 cols on zoom */
    .ls-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .ls-kpi {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        min-width: 0;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .ls-kpi-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.35rem;
        margin-bottom: 0.45rem;
    }
    .ls-kpi-label {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
        color: var(--text-color);
    }
    .ls-kpi-val {
        font-size: clamp(1.25rem, 1.8vw, 1.55rem);
        font-weight: 700;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
        color: var(--text-color);
    }
    .ls-kpi-sub {
        font-size: 0.74rem;
        opacity: 0.72;
        margin-top: 0.35rem;
        color: var(--text-color);
    }
    .ls-badge {
        font-size: 0.64rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .ls-section-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0.35rem 0 0.5rem 0;
    }
    .ls-brief-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        color: var(--text-color);
    }
    .ls-brief-card ul {
        margin: 0.4rem 0 0 0;
        padding-left: 1.15rem;
    }
    .ls-brief-card li {
        margin-bottom: 0.25rem;
        font-size: 0.84rem;
    }
    /* Native Streamlit metrics grow evenly inside containers */
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 10px;
        padding: 0.7rem 0.95rem;
    }
    /* Dynamic column reflow when browser zooms in or viewport narrows */
    @media (max-width: 1120px) {
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 360px !important;
            min-width: 280px !important;
        }
    }
    @media (max-width: 720px) {
        .block-container {
            padding-top: 1.5rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .ls-kpi-grid {
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        }
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
    }
</style>
"""


def _inject_layout_css() -> None:
    """Inject theme-neutral layout CSS with responsive auto-fit grids for page zoom."""
    st.markdown(LAYOUT_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Services
# --------------------------------------------------------------------------------------
@st.cache_resource(ttl=3600, show_spinner="Loading live network telemetry...")
def get_services() -> tuple[AppwriteGoldStore, GeminiSupplyChainCopilot]:
    """Initialize and cache the data store and AI operations advisor."""
    data_store = AppwriteGoldStore(prefer_appwrite=True)
    advisor = GeminiSupplyChainCopilot(data_store)
    return data_store, advisor


# --------------------------------------------------------------------------------------
# Plotly helpers
# --------------------------------------------------------------------------------------
def _plotly_layout(
    title: str,
    height: int = 360,
    *,
    show_legend: bool = True,
    legend_bottom: bool = False,
    margin_r: int = 20,
) -> dict[str, Any]:
    """Clean, transparent Plotly layout that inherits Streamlit's active theme."""
    legend_cfg: dict[str, Any] = (
        {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.20,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        }
        if legend_bottom
        else {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        }
    )
    return {
        "autosize": True,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "title": {"text": title, "font": {"size": 14}, "x": 0.0, "y": 0.96, "xanchor": "left"},
        "height": height,
        "margin": {
            "l": 16,
            "r": margin_r,
            "t": 68 if (show_legend and not legend_bottom) else 48,
            "b": 56 if legend_bottom else 36,
        },
        "hovermode": "closest",
        "xaxis": {"automargin": True, "showgrid": False, "zeroline": False},
        "yaxis": {"automargin": True, "gridcolor": GRID_COLOR, "griddash": "dot", "zeroline": False},
        "showlegend": show_legend,
        "legend": legend_cfg,
    }


def _style_hbar(fig: go.Figure, title: str, x_title: str, max_value: float, height: int) -> go.Figure:
    """Shared styling for the horizontal bar charts (value labels sit outside the bars)."""
    fig.update_layout(**_plotly_layout(title, height=height, show_legend=False, margin_r=48))
    fig.update_xaxes(
        title_text=x_title,
        range=[0, max(max_value, 1.0) * 1.24],
        showgrid=True,
        gridcolor=GRID_COLOR,
        griddash="dot",
    )
    fig.update_yaxes(showgrid=False)
    return fig


def _bar_axis_style(fig: go.Figure, max_value: float, **subplot: int) -> None:
    fig.update_yaxes(
        range=[0, max(max_value, 1.0) * 1.25],
        automargin=True,
        gridcolor=GRID_COLOR,
        griddash="dot",
        **subplot,
    )


# --------------------------------------------------------------------------------------
# KPI cards
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class KpiCard:
    label: str
    value: str
    subtitle: str
    accent: str
    badge: str


def _render_kpi_grid(cards: list[KpiCard]) -> None:
    """Render a responsive auto-fit CSS Grid of KPI cards."""
    parts = ['<div class="ls-kpi-grid">']
    for card in cards:
        parts.append(
            f"""
            <div class="ls-kpi" style="border-top: 3px solid {card.accent};">
                <div class="ls-kpi-top">
                    <span class="ls-kpi-label">{html.escape(card.label)}</span>
                    <span class="ls-badge" style="color:{card.accent}; background:{card.accent}22; border:1px solid {card.accent}55;">
                        {html.escape(card.badge)}
                    </span>
                </div>
                <div class="ls-kpi-val">{html.escape(card.value)}</div>
                <div class="ls-kpi-sub">{html.escape(card.subtitle)}</div>
            </div>
            """
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _filter_daily(daily: pd.DataFrame, region: str, horizon_days: int) -> pd.DataFrame:
    df = _scope(daily, region)
    if horizon_days > 0 and not df.empty:
        cutoff = df["event_date"].max() - pd.Timedelta(days=horizon_days - 1)
        df = df[df["event_date"] >= cutoff]
    return df


# --------------------------------------------------------------------------------------
# Network map
# --------------------------------------------------------------------------------------
def _build_network_map(
    hubs: pd.DataFrame,
    all_hubs: pd.DataFrame,
    routes: pd.DataFrame,
    region: str,
    show_corridors: bool,
) -> go.Figure:
    """Render a geographically accurate MapLibre GL warehouse & corridor map.

    `hubs` are the warehouses in scope; `all_hubs` is the full network, so corridors that
    cross into another region still resolve both endpoints.
    """
    fig = go.Figure()

    if show_corridors and not routes.empty and not all_hubs.empty:
        coords = all_hubs.set_index("warehouse_id")[["lat", "lon"]].to_dict("index")
        top_corr = routes.sort_values("detention_cost_usd", ascending=False).head(TOP_N_CORRIDORS)
        lats: list[float | None] = []
        lons: list[float | None] = []
        for row in top_corr.itertuples(index=False):
            orig = coords.get(row.origin_warehouse_id)
            dest = coords.get(row.dest_warehouse_id)
            if orig and dest:
                lats.extend([float(orig["lat"]), float(dest["lat"]), None])
                lons.extend([float(orig["lon"]), float(dest["lon"]), None])
        if lats:
            fig.add_trace(
                go.Scattermap(
                    lat=lats,
                    lon=lons,
                    mode="lines",
                    line={"width": 2.2, "color": ACCENT["corridor"]},
                    name="High-Cost Corridors",
                    hoverinfo="skip",
                )
            )

    if not hubs.empty:
        max_dem = max(float(hubs["avg_demand_30d"].max()), 1.0)
        for label, sub, color, base_size in (
            ("Healthy Hub", hubs[hubs["stockout_risk"] == 0], ACCENT["emerald"], 9.0),
            ("Restock Needed", hubs[hubs["stockout_risk"] == 1], ACCENT["rose"], 13.0),
        ):
            if sub.empty:
                continue
            sizes = (sub["avg_demand_30d"] / max_dem * 12.0 + base_size).clip(9.0, 26.0)
            hover_text = [
                (
                    f"<b>{r.warehouse_id} ({r.hub_city})</b> - {r.region} Region<br>Tier: {r.capacity_tier}<br>"
                    f"Inventory Cover: <b>{r.days_of_cover:.1f} days</b><br>"
                    f"On-Hand Stock: {r.on_hand_units:,.0f} units<br>"
                    f"Reorder Point: {r.reorder_point:,.0f} units<br>"
                    f"30d Avg Demand: {r.avg_demand_30d:,.0f} units/day"
                )
                for r in sub.itertuples(index=False)
            ]
            fig.add_trace(
                go.Scattermap(
                    lat=sub["lat"],
                    lon=sub["lon"],
                    mode="markers",
                    name=f"{label} ({len(sub)})",
                    text=hover_text,
                    hoverinfo="text",
                    marker={"size": sizes, "color": color, "opacity": 0.90},
                )
            )
        center_lat = float(hubs["lat"].mean())
        center_lon = float(hubs["lon"].mean())
    else:
        center_lat, center_lon = 22.0, 79.5

    fig.update_layout(
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        title={
            "text": "Warehouse Network Coverage & High-Cost Corridors",
            "font": {"size": 14},
            "x": 0.0,
            "y": 0.97,
        },
        map={
            "style": "carto-darkmatter" if _is_native_dark_theme() else "carto-positron",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 3.8 if region == "ALL" else 5.1,
        },
        height=420,
        margin={"l": 4, "r": 4, "t": 62, "b": 4},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        },
    )
    return fig


# --------------------------------------------------------------------------------------
# Tab 1: Operations overview
# --------------------------------------------------------------------------------------
def _build_trend_figure(daily_agg: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=daily_agg["event_date"],
            y=daily_agg["rolling_7d_delay"],
            name="7-Day Avg Delay",
            line={"color": ACCENT["sky"], "width": 2.4, "shape": "spline"},
            hovertemplate="7-Day Avg Delay: %{y:.2f} min<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_agg["event_date"],
            y=daily_agg["rolling_30d_delay"],
            name="30-Day Baseline",
            line={"color": ACCENT["amber"], "width": 2.0, "dash": "dash", "shape": "spline"},
            hovertemplate="30-Day Baseline: %{y:.2f} min<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily_agg["event_date"],
            y=daily_agg["otif_smooth"],
            name="7-Day OTIF %",
            line={"color": ACCENT["emerald"], "width": 2.2, "shape": "spline"},
            hovertemplate="OTIF (7d Avg): %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    if not daily_agg.empty:
        fig.add_trace(
            go.Scatter(
                x=[daily_agg["event_date"].min(), daily_agg["event_date"].max()],
                y=[OTIF_TARGET_PCT, OTIF_TARGET_PCT],
                name=f"OTIF Target ({OTIF_TARGET_PCT:.0f}%)",
                mode="lines",
                line={"color": ACCENT["emerald"], "width": 1.4, "dash": "dot"},
                opacity=0.7,
                hoverinfo="skip",
            ),
            secondary_y=True,
        )

    layout = _plotly_layout("Delivery Delay Trend vs. On-Time In-Full (OTIF %)", height=365)
    layout["hovermode"] = "x unified"
    fig.update_layout(**layout)

    delay_range = _padded_range(pd.concat([daily_agg["rolling_7d_delay"], daily_agg["rolling_30d_delay"]]))
    fig.update_yaxes(
        title_text="Avg Delay (min)",
        secondary_y=False,
        automargin=True,
        gridcolor=GRID_COLOR,
        griddash="dot",
        range=delay_range,
    )
    otif_range = _padded_range(
        [*daily_agg["otif_smooth"].dropna().tolist(), OTIF_TARGET_PCT], min_pad=1.0, cap=100.0
    )
    fig.update_yaxes(
        title_text="OTIF (%)", secondary_y=True, automargin=True, showgrid=False, range=otif_range
    )
    return fig


def _build_top_routes_figure(routes: pd.DataFrame) -> go.Figure:
    top = routes.sort_values("detention_cost_usd", ascending=False).head(TOP_N_ROUTES).iloc[::-1]
    max_cost = float(top["detention_cost_usd"].max()) if not top.empty else 100.0
    fig = go.Figure(
        go.Bar(
            x=top["detention_cost_usd"],
            y=top["route_id"],
            orientation="h",
            marker={"color": ACCENT["rose"], "opacity": 0.88, "line": {"width": 0}},
            text=[f"${v / 1e3:,.1f}K" for v in top["detention_cost_usd"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack(
                [top["region"], top["avg_delay_min"], top["p90_delay_min"], top["otif_pct"]]
            ),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]} Region)<br>"
                "Detention Cost: <b>$%{x:,.0f}</b><br>"
                "Avg Delay: %{customdata[1]:.2f} min | P90: %{customdata[2]:.2f} min<br>"
                "OTIF Rate: %{customdata[3]:.2f}%<extra></extra>"
            ),
        )
    )
    return _style_hbar(fig, f"Top {TOP_N_ROUTES} Highest Detention Cost Routes", "Detention Cost (USD)", max_cost, 365)


def _build_burn_figure(daily: pd.DataFrame, region: str) -> go.Figure:
    fig = go.Figure()
    for reg_name, grp in daily.sort_values("event_date").groupby("region"):
        fig.add_trace(
            go.Scatter(
                x=grp["event_date"],
                y=grp["cum_detention_usd"] / 1e6,
                name=str(reg_name),
                mode="lines",
                line={"width": 2.0, "color": REGION_COLORS.get(str(reg_name), ACCENT["slate"]), "shape": "spline"},
                stackgroup="one" if region == "ALL" else None,
                hovertemplate=f"{reg_name}: $%{{y:.2f}}M<extra></extra>",
            )
        )
    layout = _plotly_layout("Cumulative Detention Cost Burn ($M)", height=458)
    layout["hovermode"] = "x unified"
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="Cumulative Detention ($M)")
    return fig


def render_overview_tab(store: AppwriteGoldStore, region: str, horizon_days: int) -> None:
    bundle = store.bundle
    daily = _filter_daily(bundle.daily_kpis, region, horizon_days)
    routes = _scope(bundle.route_kpis, region)
    all_hubs = _assign_accurate_hub_coords(bundle.warehouse_inventory)
    hubs = _scope(all_hubs, region)

    if daily.empty:
        st.info("No daily KPI records are available for this scope and reporting window.")

    daily_agg = (
        daily.groupby("event_date", as_index=False)
        .agg(
            rolling_7d_delay=("rolling_7d_delay", "mean"),
            rolling_30d_delay=("rolling_30d_delay", "mean"),
            otif_pct=("otif_pct", "mean"),
        )
        .sort_values("event_date")
    )
    daily_agg["otif_smooth"] = daily_agg["otif_pct"].rolling(7, min_periods=1).mean()

    col_left, col_right = st.columns([7, 5], gap="medium")
    with col_left, st.container(border=True):
        st.plotly_chart(_build_trend_figure(daily_agg), **STRETCH, theme="streamlit", config=CHART_CONFIG)
    with col_right, st.container(border=True):
        st.plotly_chart(_build_top_routes_figure(routes), **STRETCH, theme="streamlit", config=CHART_CONFIG)

    map_col, burn_col = st.columns([7, 5], gap="medium")
    with map_col, st.container(border=True):
        show_corridors = st.toggle(
            f"Overlay Top {TOP_N_CORRIDORS} High-Cost Shipping Corridors", value=False, key="overlay_corridors"
        )
        fig_map = _build_network_map(hubs, all_hubs, routes, region=region, show_corridors=show_corridors)
        st.plotly_chart(
            fig_map,
            **STRETCH,
            theme="streamlit",
            config={"scrollZoom": True, "displayModeBar": False, "responsive": True},
        )
    with burn_col, st.container(border=True):
        st.plotly_chart(_build_burn_figure(daily, region), **STRETCH, theme="streamlit", config=CHART_CONFIG)

    if region == "ALL":
        st.markdown("<div class='ls-section-title'>Regional Performance Scorecard</div>", unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(store.get_regional_summary()),
            **STRETCH,
            hide_index=True,
            column_config={
                "region": st.column_config.TextColumn("Region"),
                "shipments_cnt": st.column_config.NumberColumn("Shipments", format="%d"),
                "otif_pct": st.column_config.ProgressColumn("OTIF Rate", min_value=0, max_value=100, format="%.2f%%"),
                "avg_delay_min": st.column_config.NumberColumn("Avg Delay (min)", format="%.2f"),
                "p90_delay_min": st.column_config.NumberColumn("90th Pct Delay", format="%.2f"),
                "total_detention_usd": st.column_config.NumberColumn("Detention Cost", format="$%.0f"),
                "gps_anomalies": st.column_config.NumberColumn("GPS Alerts", format="%d"),
                "warehouses_at_stockout_risk": st.column_config.NumberColumn("Hubs at Risk", format="%d"),
                "warehouses_total": st.column_config.NumberColumn("Total Hubs", format="%d"),
            },
        )

    st.markdown("<div class='ls-section-title'>Route Performance Breakdown</div>", unsafe_allow_html=True)
    hub_cities = all_hubs.set_index("warehouse_id")["hub_city"].to_dict()
    display_routes = routes.sort_values("detention_cost_usd", ascending=False).copy()
    for src, dst in (("origin_warehouse_id", "origin_hub"), ("dest_warehouse_id", "dest_hub")):
        display_routes[dst] = display_routes[src].map(lambda w: f"{w} ({hub_cities.get(w, 'Unknown')})")
    st.dataframe(
        display_routes[
            [
                "route_id",
                "region",
                "origin_hub",
                "dest_hub",
                "distance_km",
                "shipments_cnt",
                "otif_pct",
                "avg_delay_min",
                "p90_delay_min",
                "detention_cost_usd",
                "gps_anomaly_cnt",
            ]
        ],
        **STRETCH,
        hide_index=True,
        height=320,
        column_config={
            "route_id": st.column_config.TextColumn("Route"),
            "region": st.column_config.TextColumn("Region"),
            "origin_hub": st.column_config.TextColumn("Origin Hub"),
            "dest_hub": st.column_config.TextColumn("Destination Hub"),
            "distance_km": st.column_config.NumberColumn("Distance (km)", format="%.0f"),
            "shipments_cnt": st.column_config.NumberColumn("Shipments", format="%d"),
            "otif_pct": st.column_config.ProgressColumn("OTIF Rate", min_value=0, max_value=100, format="%.2f%%"),
            "avg_delay_min": st.column_config.NumberColumn("Avg Delay (min)", format="%.2f"),
            "p90_delay_min": st.column_config.NumberColumn("90th Pct Delay", format="%.2f"),
            "detention_cost_usd": st.column_config.NumberColumn("Detention Cost", format="$%.0f"),
            "gps_anomaly_cnt": st.column_config.NumberColumn("GPS Alerts", format="%d"),
        },
    )


# --------------------------------------------------------------------------------------
# Tab 2: Delivery risk
# --------------------------------------------------------------------------------------
def render_risk_tab(store: AppwriteGoldStore, region: str) -> None:
    ml_metrics = store.bundle.model_metrics.get("ml_delay_risk", {})
    df = _scope(store.bundle.delay_risk_shap, region)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delay Model Accuracy (AUC)", f"{ml_metrics.get('lgbm_roc_auc', 0):.3f}")
    c2.metric("Late Detection F1 Score", f"{ml_metrics.get('lgbm_f1', 0):.3f}")
    c3.metric("Avg ETA Prediction Error", f"{ml_metrics.get('lgbm_delay_mae_min', 0):.1f} min")
    c4.metric("Route / GPS Anomalies Flagged", f"{ml_metrics.get('iso_anomalies_flagged', 0):,}")

    f1, f2, f3 = st.columns(3)
    tier = f1.selectbox("Risk Priority", ["ALL", "Critical", "High", "Moderate"])
    weather = f2.selectbox("Weather Condition", ["ALL", *sorted(df["weather"].unique().tolist())])
    carrier = f3.selectbox("Carrier Partner", ["ALL", *sorted(df["carrier"].unique().tolist())])

    filtered = df
    if tier != "ALL":
        filtered = filtered[filtered["risk_tier"] == tier]
    if weather != "ALL":
        filtered = filtered[filtered["weather"] == weather]
    if carrier != "ALL":
        filtered = filtered[filtered["carrier"] == carrier]
    filtered = filtered.sort_values("late_prob", ascending=False)

    left, right = st.columns([5, 7], gap="medium")

    with left, st.container(border=True):
        items = list(ml_metrics.get("global_shap_importance", {}).items())[::-1]
        fig_drivers = go.Figure(
            go.Bar(
                x=[v for _, v in items],
                y=[_clean_feature_name(k) for k, _ in items],
                orientation="h",
                marker={
                    "color": [v for _, v in items],
                    "colorscale": [[0.0, ACCENT["indigo"]], [0.55, ACCENT["sky"]], [1.0, ACCENT["rose"]]],
                    "line": {"width": 0},
                },
                text=[f"+{v:.1f}m" for _, v in items],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Avg Delay Impact: %{x:.2f} min<extra></extra>",
            )
        )
        _style_hbar(
            fig_drivers,
            "Primary Drivers of Delivery Delays",
            "Average Delay Impact (min)",
            max((v for _, v in items), default=1.0),
            370,
        )
        st.plotly_chart(fig_drivers, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with right, st.container(border=True):
        scatter_cls = go.Scattergl if len(filtered) > WEBGL_SCATTER_THRESHOLD else go.Scatter
        fig_quad = go.Figure()
        for tier_name, color in (("Critical", ACCENT["rose"]), ("High", ACCENT["amber"]), ("Moderate", ACCENT["emerald"])):
            sub = filtered[filtered["risk_tier"] == tier_name]
            if sub.empty:
                continue
            fig_quad.add_trace(
                scatter_cls(
                    x=sub["late_prob"] * 100.0,
                    y=sub["anomaly_score"],
                    mode="markers",
                    name=f"{tier_name} ({len(sub)})",
                    marker={"color": color, "size": 8, "opacity": 0.80, "line": {"width": 0.5, "color": "rgba(255,255,255,0.45)"}},
                    customdata=np.column_stack(
                        [
                            sub["shipment_id"],
                            sub["route_id"],
                            sub["carrier"],
                            sub["weather"],
                            sub["detention_cost_usd"],
                            sub["top_shap_driver"].map(_clean_feature_name),
                        ]
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (Route %{customdata[1]})<br>"
                        "Carrier: %{customdata[2]} | Weather: %{customdata[3]}<br>"
                        "Late Risk: %{x:.1f}% | Anomaly Score: %{y:.3f}<br>"
                        "Detention Cost: $%{customdata[4]:,.2f}<br>"
                        "Primary Driver: <b>%{customdata[5]}</b><extra></extra>"
                    ),
                )
            )
        fig_quad.add_vline(
            x=LATE_RISK_THRESHOLD_PCT,
            line_dash="dot",
            line_color=ACCENT["rose"],
            opacity=0.65,
            annotation_text=f"{LATE_RISK_THRESHOLD_PCT:.0f}% escalation line",
            annotation_position="top left",
            annotation_font_size=10,
        )
        fig_quad.update_layout(
            **_plotly_layout(f"Late Risk vs. Unusual Route Behavior ({len(filtered):,} shipments)", height=370)
        )
        fig_quad.update_xaxes(
            title_text="Predicted Late Delivery Probability (%)",
            showgrid=True,
            gridcolor=GRID_COLOR,
            griddash="dot",
        )
        fig_quad.update_yaxes(title_text="Route / GPS Anomaly Score")
        st.plotly_chart(fig_quad, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    b_left, b_right = st.columns([4, 8], gap="medium")

    with b_left, st.container(border=True):
        fig_w = go.Figure()
        max_w = 10.0
        if not filtered.empty:
            w_grp = (
                filtered.groupby("weather", as_index=False)
                .agg(avg_pred_delay=("pred_delay_min", "mean"))
                .sort_values("avg_pred_delay", ascending=True)
            )
            max_w = float(w_grp["avg_pred_delay"].max())
            fig_w.add_trace(
                go.Bar(
                    x=w_grp["avg_pred_delay"].round(1),
                    y=w_grp["weather"],
                    orientation="h",
                    marker={"color": ACCENT["indigo"], "line": {"width": 0}},
                    text=[f"{v:.1f}m" for v in w_grp["avg_pred_delay"]],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Predicted Delay: %{x:.1f} min<extra></extra>",
                )
            )
        _style_hbar(fig_w, "Expected Delay by Weather", "Predicted Delay (min)", max_w, 320)
        st.plotly_chart(fig_w, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with b_right, st.container(border=True):
        st.markdown("<div class='ls-section-title'>Priority Intervention Queue</div>", unsafe_allow_html=True)
        st.caption(f"Highest late-delivery risk first (top {QUEUE_ROWS}).")
        q_df = filtered[
            [
                "shipment_id",
                "route_id",
                "carrier",
                "weather",
                "delay_min",
                "pred_delay_min",
                "late_prob",
                "risk_tier",
                "top_shap_driver",
            ]
        ].head(QUEUE_ROWS).copy()
        q_df["late_prob"] = (q_df["late_prob"] * 100.0).round(1)
        q_df["top_shap_driver"] = q_df["top_shap_driver"].map(_clean_feature_name)
        st.dataframe(
            q_df,
            **STRETCH,
            hide_index=True,
            height=280,
            column_config={
                "shipment_id": st.column_config.TextColumn("Shipment ID"),
                "route_id": st.column_config.TextColumn("Route"),
                "carrier": st.column_config.TextColumn("Carrier"),
                "weather": st.column_config.TextColumn("Weather"),
                "delay_min": st.column_config.NumberColumn("Actual Delay (m)", format="%.1f"),
                "pred_delay_min": st.column_config.NumberColumn("Predicted Delay (m)", format="%.1f"),
                "late_prob": st.column_config.ProgressColumn("Late Risk", min_value=0, max_value=100, format="%.1f%%"),
                "risk_tier": st.column_config.TextColumn("Priority"),
                "top_shap_driver": st.column_config.TextColumn("Primary Delay Factor"),
            },
        )


# --------------------------------------------------------------------------------------
# Tab 3: Demand & reorder planner
# --------------------------------------------------------------------------------------
def _simulate_reorder(
    wh: pd.DataFrame, z_score: float, lead_shock_days: float, demand_shock_pct: float
) -> pd.DataFrame:
    """Recompute safety stock / reorder points under a service level and shock scenario."""
    sim = wh.copy()
    mult = 1.0 + demand_shock_pct / 100.0
    demand = (sim["avg_demand_30d"] * mult).round(1)
    std = sim["std_demand_30d"] * mult
    lead = (sim["avg_lead_time_days"] + lead_shock_days).clip(lower=0.0)

    safety = (z_score * std * np.sqrt(lead)).round(0)
    reorder_point = (demand * lead + safety).round(0)

    sim["sim_safety_stock"] = safety
    sim["sim_reorder_point"] = reorder_point
    sim["reorder_qty_needed"] = (reorder_point - sim["on_hand_units"]).clip(lower=0.0).round(0)
    sim["sim_days_of_cover"] = sim["on_hand_units"] / demand.replace(0, np.nan)
    sim["below_rop"] = sim["on_hand_units"] < reorder_point
    sim["status"] = np.where(sim["below_rop"], "Reorder Now", "Healthy")
    return sim


def _render_forecast_panel(store: AppwriteGoldStore, sel_wh: str, city: str) -> None:
    sub = store.bundle.demand_forecasts
    sub = sub[sub["warehouse_id"] == sel_wh].sort_values("forecast_date")
    tft = sub[sub["model_name"] == "PyTorch_TFT"]
    lgbm = sub[sub["model_name"] == "LightGBM"]
    sma = sub[sub["model_name"] == "SMA_7D"]

    if not lgbm.empty and not tft.empty:
        actual_sum = float(lgbm["actual_units"].sum())
        wmape = (
            float(np.abs(lgbm["actual_units"] - lgbm["p50_pred"]).sum() / actual_sum * 100.0)
            if actual_sum > 0
            else 0.0
        )
        coverage = float(
            ((tft["actual_units"] >= tft["p10_pred"]) & (tft["actual_units"] <= tft["p90_pred"])).mean() * 100.0
        )
        b1, b2, b3 = st.columns(3)
        b1.metric("14-Day Expected Demand", f"{float(lgbm['p50_pred'].sum()):,.0f} units")
        b2.metric("ML Forecast Error", f"{wmape:.1f}%")
        b3.metric("80% Range Reliability", f"{coverage:.0f}%")

    fig = go.Figure()
    if not tft.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([tft["forecast_date"], tft["forecast_date"][::-1]]),
                y=pd.concat([tft["p90_pred"], tft["p10_pred"][::-1]]),
                fill="toself",
                fillcolor=ACCENT["band"],
                line={"color": "rgba(0,0,0,0)", "shape": "spline"},
                name="80% Expected Range",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=tft["forecast_date"],
                y=tft["p50_pred"],
                name="Deep Learning Range",
                line={"color": ACCENT["sky"], "width": 2.2, "shape": "spline"},
            )
        )
    if not lgbm.empty:
        fig.add_trace(
            go.Scatter(
                x=lgbm["forecast_date"],
                y=lgbm["p50_pred"],
                name="ML Demand Model",
                line={"color": ACCENT["indigo"], "width": 2.4, "shape": "spline"},
            )
        )
    if not sma.empty:
        fig.add_trace(
            go.Scatter(
                x=sma["forecast_date"],
                y=sma["p50_pred"],
                name="7-Day Baseline",
                line={"color": ACCENT["slate"], "width": 1.6, "dash": "dot"},
            )
        )
    # Actuals are identical across models; take them from whichever series exists.
    actual_src = next((d for d in (sma, lgbm, tft) if not d.empty), None)
    if actual_src is not None:
        fig.add_trace(
            go.Scatter(
                x=actual_src["forecast_date"],
                y=actual_src["actual_units"],
                name="Actual Demand",
                mode="lines+markers",
                line={"color": ACCENT["emerald"], "width": 2.4, "shape": "spline"},
                marker={"size": 6},
            )
        )
    else:
        st.info("No forecast data is available for this warehouse.")

    layout = _plotly_layout(f"14-Day Daily Demand Forecast - {sel_wh} ({city})", height=340)
    layout["hovermode"] = "x unified"
    fig.update_layout(**layout)
    fig.update_yaxes(title_text="Daily Units")
    st.plotly_chart(fig, **STRETCH, theme="streamlit", config=CHART_CONFIG)


def _render_model_benchmark(store: AppwriteGoldStore) -> None:
    dl_models = store.bundle.model_metrics.get("dl_demand_forecast", {}).get("models", {})
    n_forecast_wh = int(store.bundle.demand_forecasts["warehouse_id"].nunique())
    names = [_clean_model_name(m) for m in dl_models]
    wmape = [dl_models[m].get("wmape_pct", 0.0) for m in dl_models]
    coverage = [dl_models[m].get("coverage_80_pct", 0.0) for m in dl_models]

    fig = go.Figure(
        [
            go.Bar(
                name="Error (WMAPE %)",
                x=names,
                y=wmape,
                marker={"color": ACCENT["sky"], "line": {"width": 0}},
                text=[f"{v:.1f}%" for v in wmape],
                textposition="outside",
                cliponaxis=False,
            ),
            go.Bar(
                name="Range Reliability (%)",
                x=names,
                y=coverage,
                marker={"color": ACCENT["emerald"], "line": {"width": 0}},
                text=[f"{v:.1f}%" for v in coverage],
                textposition="outside",
                cliponaxis=False,
            ),
        ]
    )
    fig.update_layout(
        **_plotly_layout(f"Forecast Accuracy Across {n_forecast_wh} Warehouses", height=320),
        barmode="group",
    )
    fig.update_yaxes(range=[0, max([*wmape, *coverage, 10.0]) * 1.24])
    st.plotly_chart(fig, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    st.dataframe(
        pd.DataFrame(
            {
                "Forecast Method": names,
                "Error (WMAPE %)": wmape,
                "Avg Error (Units)": [dl_models[m].get("mae_units", 0.0) for m in dl_models],
                "Range Reliability (%)": coverage,
            }
        ),
        **STRETCH,
        hide_index=True,
    )


def render_planner_tab(store: AppwriteGoldStore, region: str) -> None:
    wh_df = _scope(store.bundle.warehouse_inventory, region)
    if wh_df.empty:
        st.info("No warehouses are available for this region.")
        return

    wh_with_city = _assign_accurate_hub_coords(wh_df)
    city_map = wh_with_city.set_index("warehouse_id")["hub_city"].to_dict()
    wh_list = sorted(wh_df["warehouse_id"].unique().tolist())

    top_left, top_right = st.columns([7, 5], gap="medium")
    with top_left, st.container(border=True):
        sel_wh = st.selectbox(
            "Select Warehouse for 14-Day Demand Outlook",
            wh_list,
            format_func=lambda w: f"{w} - {city_map.get(w, '')}",
        )
        _render_forecast_panel(store, sel_wh, city_map.get(sel_wh, ""))
    with top_right, st.container(border=True):
        _render_model_benchmark(store)

    st.divider()
    st.markdown("<div class='ls-section-title'>Interactive Safety Stock & Reorder Planner</div>", unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    sel_service = s1.select_slider(
        "Target Stock Availability", options=list(SERVICE_LEVELS.keys()), value=DEFAULT_SERVICE_LEVEL
    )
    lead_shock = s2.slider("Supplier Delay Shock (+Days)", min_value=0.0, max_value=5.0, value=0.0, step=0.5)
    demand_shock = s3.slider("Demand Surge Scenario (%)", min_value=-10, max_value=35, value=0, step=5)

    sim = _simulate_reorder(wh_with_city, SERVICE_LEVELS[sel_service], lead_shock, demand_shock)

    base_risk = int(sim["stockout_risk"].sum())
    new_risk = int(sim["below_rop"].sum())
    delta_ss = float((sim["sim_safety_stock"] - sim["safety_stock"]).sum())
    cost_delta = delta_ss * HOLDING_COST_PER_UNIT_USD

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Warehouses Below Reorder Point",
        f"{new_risk} / {len(sim)}",
        delta=f"{new_risk - base_risk:+d} vs current",
        delta_color="inverse",
    )
    m2.metric(
        "Additional Safety Buffer Needed",
        f"{delta_ss:+,.0f} units",
        delta=f"${cost_delta:+,.0f}/mo holding est.",
        delta_color="off",
    )
    m3.metric("Immediate Replenishment Order", f"{float(sim['reorder_qty_needed'].sum()):,.0f} units")

    plan_view = sim.sort_values(["reorder_qty_needed", "sim_days_of_cover"], ascending=[False, True])[
        [
            "warehouse_id",
            "hub_city",
            "region",
            "on_hand_units",
            "avg_demand_30d",
            "sim_safety_stock",
            "sim_reorder_point",
            "reorder_qty_needed",
            "sim_days_of_cover",
            "status",
        ]
    ]
    st.dataframe(
        plan_view,
        **STRETCH,
        hide_index=True,
        height=310,
        column_config={
            "warehouse_id": st.column_config.TextColumn("Warehouse"),
            "hub_city": st.column_config.TextColumn("City"),
            "region": st.column_config.TextColumn("Region"),
            "on_hand_units": st.column_config.NumberColumn("On-Hand Units", format="%.0f"),
            "avg_demand_30d": st.column_config.NumberColumn("30d Avg Demand", format="%.0f"),
            "sim_safety_stock": st.column_config.NumberColumn("Target Safety Stock", format="%.0f"),
            "sim_reorder_point": st.column_config.NumberColumn("Target Reorder Point", format="%.0f"),
            "reorder_qty_needed": st.column_config.NumberColumn("Suggested Order Qty", format="%.0f"),
            "sim_days_of_cover": st.column_config.NumberColumn("Days Cover (Scenario)", format="%.1f"),
            "status": st.column_config.TextColumn("Inventory Status"),
        },
    )
    st.download_button(
        "Download Reorder Plan (CSV)",
        data=plan_view.to_csv(index=False).encode("utf-8"),
        file_name=f"logiscale_reorder_plan_{region.lower()}.csv",
        mime="text/csv",
    )


# --------------------------------------------------------------------------------------
# Tab 4: AI operations advisor
# --------------------------------------------------------------------------------------
def _advisor_history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Trim chat state to what the model needs: role/content only, no failed turns, bounded length."""
    clean: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        if msg.get("error"):
            continue
        nxt = messages[idx + 1] if idx + 1 < len(messages) else None
        if msg["role"] == "user" and nxt is not None and nxt.get("error"):
            continue  # drop the question whose answer failed
        clean.append({"role": msg["role"], "content": msg["content"]})
    return clean[-ADVISOR_HISTORY_LIMIT:]


def _brief_card(title: str, color: str, items: list[str]) -> str:
    bullets = "".join(f"<li>{html.escape(str(item))}</li>" for item in items)
    return f"<div class='ls-brief-card'><b style='color:{color};'>{html.escape(title)}</b><ul>{bullets}</ul></div>"


def render_advisor_tab(advisor: GeminiSupplyChainCopilot, region: str) -> None:
    st.session_state.setdefault("advisor_messages", [])
    st.session_state.setdefault("latest_brief", None)

    chat_col, brief_col = st.columns([7, 5], gap="large")

    with chat_col:
        h_left, h_right = st.columns([8, 2])
        h_left.markdown("<div class='ls-section-title'>LogiScale AI Operations Advisor</div>", unsafe_allow_html=True)
        if h_right.button("Clear Chat", **STRETCH):
            st.session_state["advisor_messages"] = []
            st.rerun()

        st.caption("Ask natural-language questions grounded directly in live shipment, route, carrier, and inventory telemetry.")

        q_cols = st.columns(2)
        selected_prompt: str | None = None
        for idx, q_text in enumerate(QUICK_PROMPTS):
            if q_cols[idx % 2].button(q_text, key=f"qp_{idx}", **STRETCH):
                selected_prompt = q_text

        chat_box = st.container(height=410, border=True)
        with chat_box:
            if not st.session_state["advisor_messages"]:
                st.caption("Select a quick prompt above or type a question below to query live network telemetry.")
            for msg in st.session_state["advisor_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(_md_safe(msg["content"]))

        typed = st.chat_input("Ask about delayed routes, regional comparisons, carriers, or warehouse stockouts...")
        active_question = selected_prompt or typed

        if active_question:
            history = _advisor_history(st.session_state["advisor_messages"])
            st.session_state["advisor_messages"].append({"role": "user", "content": active_question})
            is_error = False
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(_md_safe(active_question))
                with st.chat_message("assistant"), st.spinner("Analyzing live network data..."):
                    try:
                        reply = advisor.ask(active_question, region=region, history=history)
                    except (APIError, RuntimeError, ValueError, OSError) as exc:
                        reply = f"The AI Operations Advisor is temporarily unavailable: {exc}"
                        is_error = True
                    st.markdown(_md_safe(reply))
            st.session_state["advisor_messages"].append({"role": "assistant", "content": reply, "error": is_error})

    with brief_col:
        st.markdown("<div class='ls-section-title'>Executive Disruption Brief</div>", unsafe_allow_html=True)
        st.caption("Generate a structured daily briefing summarizing top delay risks, stockout actions, and cost-saving playbooks.")
        if st.button("Generate Daily Briefing", type="primary", **STRETCH):
            with st.spinner("Compiling executive briefing..."):
                try:
                    st.session_state["latest_brief"] = {
                        "region": region,
                        "brief": advisor.generate_executive_brief(region=region),
                    }
                except (APIError, RuntimeError, ValueError, OSError) as exc:
                    st.error(f"Could not generate briefing: {exc}")

        saved = st.session_state.get("latest_brief")
        if saved is not None:
            brief: ExecutiveBrief = saved["brief"]
            brief_region: str = saved["region"]
            brief_scope = "All Regions" if brief_region == "ALL" else f"{brief_region} Region"
            if brief_region != region:
                st.warning(f"This briefing was generated for **{brief_scope}**. Regenerate it for the current scope.")
            st.info(_md_safe(brief.headline))
            if getattr(brief, "generated_by", "ai") == "telemetry":
                st.caption("Built directly from live telemetry (AI engine under temporary high demand).")
            st.markdown(_brief_card("Top Delay Risks", ACCENT["rose"], brief.top_delay_risks), unsafe_allow_html=True)
            st.markdown(
                _brief_card("Inventory & Restocking Actions", ACCENT["amber"], brief.inventory_actions),
                unsafe_allow_html=True,
            )
            st.markdown(
                _brief_card("Cost-Saving Playbooks", ACCENT["emerald"], brief.cost_saving_playbooks),
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download Briefing (.md)",
                data=_format_brief_markdown(brief, brief_region).encode("utf-8"),
                file_name=f"logiscale_brief_{brief_region.lower()}.md",
                mime="text/markdown",
                **STRETCH,
            )


# --------------------------------------------------------------------------------------
# Tab 5: Data engine & scale
# --------------------------------------------------------------------------------------
def render_scale_tab(store: AppwriteGoldStore) -> None:
    eng = pd.DataFrame(store.bundle.engine_benchmark.get("results", []))
    dag = store.bundle.spark_dag_metrics
    base = dag.get("baseline", {})
    opt = dag.get("optimized", {})

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        fig_eng = make_subplots(rows=1, cols=2, subplot_titles=("Total Runtime (sec)", "Peak Memory Delta (MB)"))
        if not eng.empty:
            palette = [ACCENT["rose"], ACCENT["emerald"], ACCENT["sky"], ACCENT["indigo"], ACCENT["amber"]]
            colors = [palette[i % len(palette)] for i in range(len(eng))]
            for col, (field, fmt) in enumerate((("total_sec", "{:.2f}s"), ("ram_delta_mb", "{:.0f} MB")), start=1):
                fig_eng.add_trace(
                    go.Bar(
                        x=eng["engine"],
                        y=eng[field],
                        marker={"color": colors, "line": {"width": 0}},
                        text=[fmt.format(v) for v in eng[field]],
                        textposition="outside",
                        cliponaxis=False,
                        showlegend=False,
                    ),
                    row=1,
                    col=col,
                )
                _bar_axis_style(fig_eng, float(eng[field].max()), row=1, col=col)
        fig_eng.update_layout(**_plotly_layout("Data Engine Benchmark (5,000,000 Shipments)", height=365, show_legend=False))
        fig_eng.update_layout(margin={"l": 18, "r": 18, "t": 68, "b": 42})
        st.plotly_chart(fig_eng, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with right, st.container(border=True):
        fig_dag = make_subplots(rows=1, cols=2, subplot_titles=("Query Runtime (sec)", "Join Plan Breakdown"))
        b_sec = float(base.get("elapsed_sec", 0))
        o_sec = float(opt.get("elapsed_sec", 0))
        fig_dag.add_trace(
            go.Bar(
                x=["Unoptimized", "Tuned"],
                y=[b_sec, o_sec],
                marker={"color": [ACCENT["rose"], ACCENT["emerald"]], "line": {"width": 0}},
                text=[f"{b_sec:.2f}s", f"{o_sec:.2f}s"],
                textposition="outside",
                cliponaxis=False,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        join_counts: list[int] = []
        for label, plan, color in (("Unoptimized", base, ACCENT["rose"]), ("Tuned", opt, ACCENT["emerald"])):
            counts = [int(plan.get("sort_merge_joins", 0)), int(plan.get("broadcast_joins", 0))]
            join_counts.extend(counts)
            fig_dag.add_trace(
                go.Bar(
                    name=label,
                    x=["Heavy Shuffle", "Fast Broadcast"],
                    y=counts,
                    marker={"color": color, "line": {"width": 0}},
                    text=[str(c) for c in counts],
                    textposition="outside",
                    cliponaxis=False,
                ),
                row=1,
                col=2,
            )
        _bar_axis_style(fig_dag, max(b_sec, o_sec), row=1, col=1)
        _bar_axis_style(fig_dag, float(max(join_counts, default=1)) * 1.06, row=1, col=2)
        fig_dag.update_layout(
            **_plotly_layout(
                f"Distributed Query Optimization ({dag.get('speedup_x', '-')}x Faster)",
                height=365,
                legend_bottom=True,
            ),
            barmode="group",
        )
        fig_dag.update_layout(margin={"l": 18, "r": 18, "t": 68, "b": 62})
        st.plotly_chart(fig_dag, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    st.divider()
    st.markdown("<div class='ls-section-title'>Enterprise Cloud Scaling Estimator (1x to 100x Volume)</div>", unsafe_allow_html=True)

    tier = st.radio("Projected Shipment Volume", list(SCALE_TIERS.keys()), horizontal=True)
    spec = SCALE_TIERS[tier]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Storage Footprint", spec.storage)
    c2.metric("Recommended Compute", spec.cluster)
    c3.metric("Estimated Batch Time", spec.runtime)
    c4.metric("Estimated Cloud Cost", spec.cost)
    st.info(spec.note)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def main() -> None:
    _inject_layout_css()

    try:
        store, advisor = get_services()
    except (RuntimeError, OSError, ValueError) as exc:
        st.error(f"LogiScale could not load its data: {exc}")
        st.stop()

    regions = ["ALL", *store.regions]

    with st.sidebar:
        st.markdown("### LogiScale Controls")
        sel_region = st.selectbox("Operating Region", regions, format_func=lambda r: "All Regions" if r == "ALL" else r)
        sel_horizon_label = st.selectbox("Reporting Window", list(HORIZONS.keys()))
        horizon_days = HORIZONS[sel_horizon_label]

        st.divider()
        st.download_button(
            "Download Route Report (CSV)",
            data=_scope(store.bundle.route_kpis, sel_region).to_csv(index=False).encode("utf-8"),
            file_name=f"logiscale_routes_{sel_region.lower()}.csv",
            mime="text/csv",
            **STRETCH,
        )

        st.divider()
        sync_label = "Cloud Sync Active" if store.bundle.source == "Appwrite Cloud" else "Local Data Active"
        advisor_label = "AI Advisor Online" if advisor.is_configured else "AI Advisor Offline"
        st.caption(f"Data Sync: **{sync_label}**")
        st.caption(f"Assistant: **{advisor_label}**")
        st.caption(
            f"Coverage: **{len(store.bundle.warehouse_inventory)} Warehouses | {len(store.bundle.route_kpis)} Routes**"
        )
        if st.button("Refresh Data", **STRETCH):
            get_services.clear()
            st.rerun()

    region_display = "All Regions" if sel_region == "ALL" else f"{sel_region} Region"
    st.markdown(
        f"""
        <div class="ls-banner">
            <span class="ls-live-pill"><span class="ls-live-dot"></span>LIVE NETWORK MONITOR</span>
            <h1 class="ls-banner-title">LogiScale Supply Chain Control Tower</h1>
            <div class="ls-banner-sub">
                Active Scope: <b>{html.escape(region_display)}</b> &middot;
                Trend Window: <b>{html.escape(sel_horizon_label)}</b> &middot;
                KPI cards cover the full reporting period
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    snap = store.get_executive_snapshot(region=sel_region)
    routes = _scope(store.bundle.route_kpis, sel_region)
    wh = _scope(store.bundle.warehouse_inventory, sel_region)
    total_shipments = snap["total_shipments"]
    cost_per_ship = snap["total_detention_usd"] / total_shipments if total_shipments > 0 else 0.0
    otif_gap = round(snap["otif_pct"] - OTIF_TARGET_PCT, 1)
    min_doc = float(wh["days_of_cover"].min()) if len(wh) else 0.0
    at_risk = snap["warehouses_at_stockout_risk"]

    _render_kpi_grid(
        [
            KpiCard(
                "Shipments Monitored",
                f"{total_shipments:,}",
                f"Across {len(routes)} active routes",
                ACCENT["sky"],
                region_display,
            ),
            KpiCard(
                "On-Time In-Full",
                f"{snap['otif_pct']:.2f}%",
                f"Avg delay: {snap['avg_delay_min']:.1f} min",
                ACCENT["emerald"] if snap["otif_pct"] >= OTIF_TARGET_PCT else ACCENT["amber"],
                f"{otif_gap:+.1f}% vs target",
            ),
            KpiCard(
                "Severe Delay (P90)",
                f"{snap['p90_delay_min']:.1f} min",
                f"Extreme tail (P99): {snap['p99_delay_min']:.1f} min",
                ACCENT["amber"],
                "SLA Tail",
            ),
            KpiCard(
                "Detention Exposure",
                f"${snap['total_detention_usd'] / 1e6:.2f}M",
                f"${cost_per_ship:.2f}/shipment | {snap['gps_anomalies']:,} GPS alerts",
                ACCENT["rose"],
                "Cost Impact",
            ),
            KpiCard(
                "Stockout Watch",
                f"{at_risk} / {snap['warehouses_total']}",
                f"Lowest inventory cover: {min_doc:.1f} days",
                ACCENT["rose"] if at_risk > 0 else ACCENT["emerald"],
                "Below Reorder",
            ),
        ]
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Operations Overview",
            "Delivery Risk & Alerts",
            "Demand & Reorder Planner",
            "AI Operations Advisor",
            "Data Engine & Scale",
        ]
    )
    with tab1:
        render_overview_tab(store, sel_region, horizon_days)
    with tab2:
        render_risk_tab(store, sel_region)
    with tab3:
        render_planner_tab(store, sel_region)
    with tab4:
        render_advisor_tab(advisor, sel_region)
    with tab5:
        render_scale_tab(store)


if __name__ == "__main__":
    main()
