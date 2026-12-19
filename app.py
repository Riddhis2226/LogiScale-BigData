"""LogiScale Control Tower: Executive Supply Chain Analytics & AI Operations Platform.

Run locally:
    uv run streamlit run app.py
"""

from __future__ import annotations

import html
import math
import re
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
    try:
        major, minor = (int(p) for p in st.__version__.split(".")[:2])
    except ValueError:
        return {"width": "stretch"}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


STRETCH: dict[str, Any] = _stretch_kwargs()

OTIF_TARGET_PCT = 85.0
HOLDING_COST_PER_UNIT_USD = 2.5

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

CHART_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
}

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


def _is_native_dark_theme() -> bool:
    """Read Streamlit's active native theme without overriding it."""
    ctx = getattr(st, "context", None)
    theme_info = getattr(ctx, "theme", None)
    return str(getattr(theme_info, "type", "light")).lower() == "dark"


def _inject_layout_css() -> None:
    """Inject theme-neutral layout CSS with responsive auto-fit grids for page zoom."""
    st.markdown(
        """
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
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(ttl=3600, show_spinner="Loading live network telemetry...")
def get_services() -> tuple[AppwriteGoldStore, GeminiSupplyChainCopilot]:
    """Initialize and cache the data store and AI operations advisor."""
    data_store = AppwriteGoldStore(prefer_appwrite=True)
    advisor = GeminiSupplyChainCopilot(data_store)
    return data_store, advisor


def _clean_feature_name(raw: str) -> str:
    return FEATURE_LABELS.get(raw, raw.replace("_", " ").title())


def _clean_model_name(raw: str) -> str:
    return MODEL_LABELS.get(raw, raw.replace("_", " "))


def _md_safe(text: str) -> str:
    """Escape bare dollar signs so st.markdown renders currency instead of LaTeX."""
    return re.sub(r"(?<!\\)\$", r"\\$", str(text))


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


def _plotly_layout(
    title: str,
    height: int = 360,
    *,
    show_legend: bool = True,
    legend_bottom: bool = False,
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
        "title": {
            "text": title,
            "font": {"size": 14},
            "x": 0.0,
            "y": 0.96,
            "xanchor": "left",
        },
        "height": height,
        "margin": {
            "l": 16,
            "r": 20,
            "t": 68 if (show_legend and not legend_bottom) else 48,
            "b": 56 if legend_bottom else 36,
        },
        "hovermode": "closest",
        "xaxis": {
            "automargin": True,
            "showgrid": False,
            "zeroline": False,
        },
        "yaxis": {
            "automargin": True,
            "gridcolor": "rgba(128, 128, 128, 0.16)",
            "griddash": "dot",
            "zeroline": False,
        },
        "showlegend": show_legend,
        "legend": legend_cfg,
    }


def _render_kpi_grid(cards: list[tuple[str, str, str, str, str]]) -> None:
    """Render a responsive auto-fit CSS Grid of KPI cards."""
    parts = ['<div class="ls-kpi-grid">']
    for label, value, subtitle, accent, badge in cards:
        parts.append(
            f"""
            <div class="ls-kpi" style="border-top: 3px solid {accent};">
                <div class="ls-kpi-top">
                    <span class="ls-kpi-label">{html.escape(label)}</span>
                    <span class="ls-badge" style="color:{accent}; background:{accent}22; border:1px solid {accent}55;">
                        {html.escape(badge)}
                    </span>
                </div>
                <div class="ls-kpi-val">{html.escape(value)}</div>
                <div class="ls-kpi-sub">{html.escape(subtitle)}</div>
            </div>
            """
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _filter_daily(daily: pd.DataFrame, region: str, horizon_days: int) -> pd.DataFrame:
    df = daily if region == "ALL" else daily[daily["region"] == region]
    if horizon_days > 0 and not df.empty:
        cutoff = df["event_date"].max() - pd.Timedelta(days=horizon_days - 1)
        df = df[df["event_date"] >= cutoff]
    return df


def _build_network_map(
    wh: pd.DataFrame,
    routes: pd.DataFrame,
    region: str,
    show_corridors: bool,
) -> go.Figure:
    """Render a clean, geographically accurate MapLibre GL warehouse & corridor map."""
    fig = go.Figure()
    wh = _assign_accurate_hub_coords(wh) if not wh.empty else wh

    if show_corridors and not routes.empty and not wh.empty:
        coords = wh.set_index("warehouse_id")[["lat", "lon"]].to_dict("index")
        top_corr = routes.sort_values("detention_cost_usd", ascending=False).head(5)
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

    if not wh.empty:
        max_dem = max(float(wh["avg_demand_30d"].max()), 1.0)
        healthy = wh[wh["stockout_risk"] == 0]
        at_risk = wh[wh["stockout_risk"] == 1]

        for label, sub, color, base_size in (
            ("Healthy Hub", healthy, ACCENT["emerald"], 9.0),
            ("Restock Needed", at_risk, ACCENT["rose"], 13.0),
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
                    marker={
                        "size": sizes,
                        "color": color,
                        "opacity": 0.90,
                    },
                )
            )
        center_lat = float(wh["lat"].mean())
        center_lon = float(wh["lon"].mean())
    else:
        center_lat, center_lon = 22.0, 79.5

    map_style = "carto-darkmatter" if _is_native_dark_theme() else "carto-positron"
    zoom_level = 3.8 if region == "ALL" else 5.1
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
            "style": map_style,
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": zoom_level,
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


def render_overview_tab(store: AppwriteGoldStore, region: str, horizon_days: int) -> None:
    daily = _filter_daily(store.bundle.daily_kpis, region, horizon_days)
    routes = store.bundle.route_kpis if region == "ALL" else store.bundle.route_kpis[store.bundle.route_kpis["region"] == region]
    wh = store.bundle.warehouse_inventory if region == "ALL" else store.bundle.warehouse_inventory[store.bundle.warehouse_inventory["region"] == region]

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
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Scatter(
                x=daily_agg["event_date"],
                y=daily_agg["rolling_7d_delay"],
                name="7-Day Avg Delay",
                line={"color": ACCENT["sky"], "width": 2.4, "shape": "spline"},
                hovertemplate="7-Day Avg Delay: %{y:.2f} min<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily_agg["event_date"],
                y=daily_agg["rolling_30d_delay"],
                name="30-Day Baseline",
                line={"color": ACCENT["amber"], "width": 2.0, "dash": "dash", "shape": "spline"},
                hovertemplate="30-Day Baseline: %{y:.2f} min<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily_agg["event_date"],
                y=daily_agg["otif_smooth"],
                name="7-Day OTIF %",
                line={"color": ACCENT["emerald"], "width": 2.2, "shape": "spline"},
                hovertemplate="OTIF (7d Avg): %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        layout_t = _plotly_layout("Delivery Delay Trend vs. On-Time In-Full (OTIF %)", height=365)
        layout_t["hovermode"] = "x unified"
        fig_trend.update_layout(**layout_t)
        d_min = float(daily_agg["rolling_7d_delay"].min()) if not daily_agg.empty else 14.0
        d_max = float(daily_agg["rolling_7d_delay"].max()) if not daily_agg.empty else 16.0
        fig_trend.update_yaxes(
            title_text="Avg Delay (min)",
            secondary_y=False,
            automargin=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
            range=[max(0.0, d_min - 0.6), d_max + 0.6],
        )
        fig_trend.update_yaxes(title_text="OTIF (%)", secondary_y=True, automargin=True, showgrid=False)
        st.plotly_chart(fig_trend, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with col_right, st.container(border=True):
        top_routes = routes.sort_values("detention_cost_usd", ascending=False).head(10).iloc[::-1]
        max_cost = max(float(top_routes["detention_cost_usd"].max()), 1.0) if not top_routes.empty else 100.0
        fig_routes = go.Figure(
            go.Bar(
                x=top_routes["detention_cost_usd"],
                y=top_routes["route_id"],
                orientation="h",
                marker={"color": ACCENT["rose"], "opacity": 0.88, "line": {"width": 0}},
                text=[f"${v / 1e3:,.1f}K" for v in top_routes["detention_cost_usd"]],
                textposition="outside",
                cliponaxis=False,
                customdata=np.column_stack(
                    [top_routes["region"], top_routes["avg_delay_min"], top_routes["p90_delay_min"], top_routes["otif_pct"]]
                ),
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]} Region)<br>"
                    "Detention Cost: <b>$%{x:,.0f}</b><br>"
                    "Avg Delay: %{customdata[1]:.2f} min | P90: %{customdata[2]:.2f} min<br>"
                    "OTIF Rate: %{customdata[3]:.2f}%<extra></extra>"
                ),
            )
        )
        layout_r = _plotly_layout("Top 10 Highest Detention Cost Routes", height=365, show_legend=False)
        layout_r["margin"]["r"] = 48
        fig_routes.update_layout(**layout_r)
        fig_routes.update_xaxes(
            title_text="Detention Cost (USD)",
            range=[0, max_cost * 1.24],
            showgrid=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
        )
        fig_routes.update_yaxes(showgrid=False)
        st.plotly_chart(fig_routes, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    map_col, burn_col = st.columns([7, 5], gap="medium")

    with map_col, st.container(border=True):
        show_corridors = st.toggle("Overlay Top 5 High-Cost Shipping Corridors", value=False)
        fig_map = _build_network_map(wh, routes, region=region, show_corridors=show_corridors)
        st.plotly_chart(
            fig_map,
            **STRETCH,
            theme="streamlit",
            config={"scrollZoom": True, "displayModeBar": False, "responsive": True},
        )

    with burn_col, st.container(border=True):
        fig_det = go.Figure()
        palette = [ACCENT["sky"], ACCENT["indigo"], ACCENT["amber"], ACCENT["rose"], ACCENT["emerald"]]
        for idx, (reg_name, grp) in enumerate(daily.sort_values("event_date").groupby("region")):
            fig_det.add_trace(
                go.Scatter(
                    x=grp["event_date"],
                    y=grp["cum_detention_usd"] / 1e6,
                    name=str(reg_name),
                    mode="lines",
                    line={"width": 2.0, "color": palette[idx % len(palette)], "shape": "spline"},
                    stackgroup="one" if region == "ALL" else None,
                    hovertemplate=f"{reg_name}: $%{{y:.2f}}M<extra></extra>",
                )
            )
        layout_d = _plotly_layout("Cumulative Detention Cost Burn ($M)", height=458)
        layout_d["hovermode"] = "x unified"
        fig_det.update_layout(**layout_d)
        fig_det.update_yaxes(title_text="Cumulative Detention ($M)")
        st.plotly_chart(fig_det, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    if region == "ALL":
        reg_df = pd.DataFrame(store.get_regional_summary())
        st.markdown("<div class='ls-section-title'>Regional Performance Scorecard</div>", unsafe_allow_html=True)
        st.dataframe(
            reg_df,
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
    hub_cities = _assign_accurate_hub_coords(store.bundle.warehouse_inventory).set_index("warehouse_id")["hub_city"].to_dict()
    display_routes = routes.sort_values("detention_cost_usd", ascending=False).copy()
    display_routes["origin_hub"] = display_routes["origin_warehouse_id"].map(lambda w: f"{w} ({hub_cities.get(w, '')})")
    display_routes["dest_hub"] = display_routes["dest_warehouse_id"].map(lambda w: f"{w} ({hub_cities.get(w, '')})")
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


def render_risk_tab(store: AppwriteGoldStore, region: str) -> None:
    ml_metrics = store.bundle.model_metrics.get("ml_delay_risk", {})
    df = store.bundle.delay_risk_shap if region == "ALL" else store.bundle.delay_risk_shap[store.bundle.delay_risk_shap["region"] == region]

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

    left, right = st.columns([5, 7], gap="medium")

    with left, st.container(border=True):
        shap_imp = ml_metrics.get("global_shap_importance", {})
        items = list(shap_imp.items())[::-1]
        max_imp = max((v for _, v in items), default=1.0)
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
        layout_drv = _plotly_layout("Primary Drivers of Delivery Delays", height=370, show_legend=False)
        layout_drv["margin"]["r"] = 48
        fig_drivers.update_layout(**layout_drv)
        fig_drivers.update_xaxes(
            title_text="Average Delay Impact (min)",
            range=[0, max_imp * 1.24],
            showgrid=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
        )
        fig_drivers.update_yaxes(showgrid=False)
        st.plotly_chart(fig_drivers, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with right, st.container(border=True):
        fig_quad = go.Figure()
        for tier_name, color in (("Critical", ACCENT["rose"]), ("High", ACCENT["amber"]), ("Moderate", ACCENT["emerald"])):
            sub = filtered[filtered["risk_tier"] == tier_name]
            if sub.empty:
                continue
            drivers_clean = sub["top_shap_driver"].map(_clean_feature_name)
            fig_quad.add_trace(
                go.Scatter(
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
                            drivers_clean,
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
        fig_quad.add_vline(x=75.0, line_dash="dot", line_color=ACCENT["rose"], opacity=0.65)
        fig_quad.update_layout(
            **_plotly_layout(f"Late Risk vs. Unusual Route Behavior ({len(filtered)} shipments)", height=370)
        )
        fig_quad.update_xaxes(
            title_text="Predicted Late Delivery Probability (%)",
            showgrid=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
        )
        fig_quad.update_yaxes(title_text="Route / GPS Anomaly Score")
        st.plotly_chart(fig_quad, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    b_left, b_right = st.columns([4, 8], gap="medium")

    with b_left, st.container(border=True):
        if not filtered.empty:
            w_grp = (
                filtered.groupby("weather", as_index=False)
                .agg(avg_pred_delay=("pred_delay_min", "mean"))
                .sort_values("avg_pred_delay", ascending=True)
            )
            max_w = max(float(w_grp["avg_pred_delay"].max()), 1.0)
            fig_w = go.Figure(
                go.Bar(
                    x=w_grp["avg_pred_delay"].round(1),
                    y=w_grp["weather"],
                    orientation="h",
                    marker={"color": ACCENT["indigo"], "line": {"width": 0}},
                    text=[f"{v:.1f}m" for v in w_grp["avg_pred_delay"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
        else:
            max_w = 10.0
            fig_w = go.Figure()
        layout_w = _plotly_layout("Expected Delay by Weather", height=320, show_legend=False)
        layout_w["margin"]["r"] = 44
        fig_w.update_layout(**layout_w)
        fig_w.update_xaxes(
            title_text="Predicted Delay (min)",
            range=[0, max_w * 1.24],
            showgrid=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
        )
        fig_w.update_yaxes(showgrid=False)
        st.plotly_chart(fig_w, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with b_right, st.container(border=True):
        st.markdown("<div class='ls-section-title'>Priority Intervention Queue</div>", unsafe_allow_html=True)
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
        ].copy()
        q_df["late_prob"] = (q_df["late_prob"] * 100.0).round(1)
        q_df["top_shap_driver"] = q_df["top_shap_driver"].map(_clean_feature_name)
        st.dataframe(
            q_df.head(80),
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


def render_planner_tab(store: AppwriteGoldStore, region: str) -> None:
    wh_df = store.bundle.warehouse_inventory if region == "ALL" else store.bundle.warehouse_inventory[store.bundle.warehouse_inventory["region"] == region]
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
        fc = store.bundle.demand_forecasts
        sub = fc[fc["warehouse_id"] == sel_wh].sort_values("forecast_date")
        tft = sub[sub["model_name"] == "PyTorch_TFT"]
        lgbm = sub[sub["model_name"] == "LightGBM"]
        sma = sub[sub["model_name"] == "SMA_7D"]

        if not lgbm.empty and not tft.empty:
            total_14d = float(lgbm["p50_pred"].sum())
            actual_sum = float(lgbm["actual_units"].sum())
            wh_wmape = (
                float(np.abs(lgbm["actual_units"] - lgbm["p50_pred"]).sum() / actual_sum * 100.0)
                if actual_sum > 0
                else 0.0
            )
            wh_cov = float(((tft["actual_units"] >= tft["p10_pred"]) & (tft["actual_units"] <= tft["p90_pred"])).mean() * 100.0)
            b1, b2, b3 = st.columns(3)
            b1.metric("14-Day Expected Demand", f"{total_14d:,.0f} units")
            b2.metric("ML Forecast Error", f"{wh_wmape:.1f}%")
            b3.metric("80% Range Reliability", f"{wh_cov:.0f}%")

        fig_fc = go.Figure()
        if not tft.empty:
            fig_fc.add_trace(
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
            fig_fc.add_trace(
                go.Scatter(
                    x=tft["forecast_date"],
                    y=tft["p50_pred"],
                    name="Deep Learning Range",
                    line={"color": ACCENT["sky"], "width": 2.2, "shape": "spline"},
                )
            )
        if not lgbm.empty:
            fig_fc.add_trace(
                go.Scatter(
                    x=lgbm["forecast_date"],
                    y=lgbm["p50_pred"],
                    name="ML Demand Model",
                    line={"color": ACCENT["indigo"], "width": 2.4, "shape": "spline"},
                )
            )
        if not sma.empty:
            fig_fc.add_trace(
                go.Scatter(
                    x=sma["forecast_date"],
                    y=sma["p50_pred"],
                    name="7-Day Baseline",
                    line={"color": ACCENT["slate"], "width": 1.6, "dash": "dot"},
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=sma["forecast_date"],
                    y=sma["actual_units"],
                    name="Actual Demand",
                    mode="lines+markers",
                    line={"color": ACCENT["emerald"], "width": 2.4, "shape": "spline"},
                    marker={"size": 6},
                )
            )
        layout_fc = _plotly_layout(f"14-Day Daily Demand Forecast - {sel_wh} ({city_map.get(sel_wh, '')})", height=340)
        layout_fc["hovermode"] = "x unified"
        fig_fc.update_layout(**layout_fc)
        fig_fc.update_yaxes(title_text="Daily Units")
        st.plotly_chart(fig_fc, **STRETCH, theme="streamlit", config=CHART_CONFIG)

    with top_right, st.container(border=True):
        dl_models = store.bundle.model_metrics.get("dl_demand_forecast", {}).get("models", {})
        n_forecast_wh = int(store.bundle.demand_forecasts["warehouse_id"].nunique())
        clean_names = [_clean_model_name(m) for m in dl_models]
        max_val = max(
            [dl_models[m].get("coverage_80_pct", 0.0) for m in dl_models]
            + [dl_models[m].get("wmape_pct", 0.0) for m in dl_models]
            + [10.0]
        )
        fig_bench = go.Figure(
            [
                go.Bar(
                    name="Error (WMAPE %)",
                    x=clean_names,
                    y=[dl_models[m].get("wmape_pct", 0.0) for m in dl_models],
                    marker={"color": ACCENT["sky"], "line": {"width": 0}},
                    text=[f"{dl_models[m].get('wmape_pct', 0.0):.1f}%" for m in dl_models],
                    textposition="outside",
                    cliponaxis=False,
                ),
                go.Bar(
                    name="Range Reliability (%)",
                    x=clean_names,
                    y=[dl_models[m].get("coverage_80_pct", 0.0) for m in dl_models],
                    marker={"color": ACCENT["emerald"], "line": {"width": 0}},
                    text=[f"{dl_models[m].get('coverage_80_pct', 0.0):.1f}%" for m in dl_models],
                    textposition="outside",
                    cliponaxis=False,
                ),
            ]
        )
        fig_bench.update_layout(
            **_plotly_layout(f"Forecast Accuracy Across {n_forecast_wh} Warehouses", height=320),
            barmode="group",
        )
        fig_bench.update_yaxes(range=[0, max_val * 1.24])
        st.plotly_chart(fig_bench, **STRETCH, theme="streamlit", config=CHART_CONFIG)

        score_df = pd.DataFrame(
            [
                {
                    "Forecast Method": _clean_model_name(m),
                    "Error (WMAPE %)": dl_models[m].get("wmape_pct", 0.0),
                    "Avg Error (Units)": dl_models[m].get("mae_units", 0.0),
                    "Range Reliability (%)": dl_models[m].get("coverage_80_pct", 0.0),
                }
                for m in dl_models
            ]
        )
        st.dataframe(score_df, **STRETCH, hide_index=True)

    st.divider()
    st.markdown("<div class='ls-section-title'>Interactive Safety Stock & Reorder Planner</div>", unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    service_map = {
        "90% Service Level": 1.28,
        "95% Service Level (Standard)": 1.645,
        "97.5% Service Level": 1.96,
        "99% Service Level (Critical)": 2.33,
    }
    sel_service = s1.select_slider("Target Stock Availability", options=list(service_map.keys()), value="95% Service Level (Standard)")
    lead_shock = s2.slider("Supplier Delay Shock (+Days)", min_value=0.0, max_value=5.0, value=0.0, step=0.5)
    demand_shock = s3.slider("Demand Surge Scenario (%)", min_value=-10, max_value=35, value=0, step=5)

    z_score = service_map[sel_service]
    mult = 1.0 + demand_shock / 100.0
    sim_wh = wh_with_city.copy()
    sim_demand = (sim_wh["avg_demand_30d"] * mult).round(1)
    sim_std = sim_wh["std_demand_30d"] * mult
    sim_lead = sim_wh["avg_lead_time_days"] + lead_shock
    sim_ss = (z_score * sim_std * sim_lead.apply(math.sqrt)).round(0)
    sim_rop = (sim_demand * sim_lead + sim_ss).round(0)
    sim_risk = sim_wh["on_hand_units"] < sim_rop
    reorder_qty = (sim_rop - sim_wh["on_hand_units"]).clip(lower=0.0).round(0)

    base_risk = int(sim_wh["stockout_risk"].sum())
    new_risk = int(sim_risk.sum())
    delta_ss = float((sim_ss - sim_wh["safety_stock"]).sum())
    cost_delta = delta_ss * HOLDING_COST_PER_UNIT_USD

    m1, m2, m3 = st.columns(3)
    m1.metric("Warehouses Below Reorder Point", f"{new_risk} / {len(sim_wh)}", delta=f"{new_risk - base_risk:+d} vs current", delta_color="inverse")
    m2.metric("Additional Safety Buffer Needed", f"{delta_ss:+,.0f} units", delta=f"${cost_delta:+,.0f}/mo holding est.", delta_color="off")
    m3.metric("Immediate Replenishment Order", f"{float(reorder_qty.sum()):,.0f} units")

    sim_wh["sim_safety_stock"] = sim_ss
    sim_wh["sim_reorder_point"] = sim_rop
    sim_wh["reorder_qty_needed"] = reorder_qty
    sim_wh["status"] = sim_risk.map({True: "Reorder Now", False: "Healthy"})

    plan_view = sim_wh.sort_values(["reorder_qty_needed", "days_of_cover"], ascending=[False, True])[
        [
            "warehouse_id",
            "hub_city",
            "region",
            "on_hand_units",
            "avg_demand_30d",
            "sim_safety_stock",
            "sim_reorder_point",
            "reorder_qty_needed",
            "days_of_cover",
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
            "days_of_cover": st.column_config.NumberColumn("Days Cover", format="%.1f"),
            "status": st.column_config.TextColumn("Inventory Status"),
        },
    )
    st.download_button(
        "Download Reorder Plan (CSV)",
        data=plan_view.to_csv(index=False).encode("utf-8"),
        file_name=f"logiscale_reorder_plan_{region.lower()}.csv",
        mime="text/csv",
    )


def render_advisor_tab(advisor: GeminiSupplyChainCopilot, region: str) -> None:
    if "advisor_messages" not in st.session_state:
        st.session_state["advisor_messages"] = []
    if "latest_brief" not in st.session_state:
        st.session_state["latest_brief"] = None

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
            prior_history = list(st.session_state["advisor_messages"])
            st.session_state["advisor_messages"].append({"role": "user", "content": active_question})
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(_md_safe(active_question))
                with st.chat_message("assistant"), st.spinner("Analyzing live network data..."):
                    try:
                        reply = advisor.ask(
                            active_question,
                            region=region,
                            history=prior_history,
                        )
                    except (APIError, RuntimeError, ValueError, OSError) as exc:
                        reply = f"The AI Operations Advisor is temporarily unavailable: {exc}"
                    st.markdown(_md_safe(reply))
            st.session_state["advisor_messages"].append({"role": "assistant", "content": reply})

    with brief_col:
        st.markdown("<div class='ls-section-title'>Executive Disruption Brief</div>", unsafe_allow_html=True)
        st.caption("Generate a structured daily briefing summarizing top delay risks, stockout actions, and cost-saving playbooks.")
        if st.button("Generate Daily Briefing", type="primary", **STRETCH):
            with st.spinner("Compiling executive briefing..."):
                try:
                    st.session_state["latest_brief"] = advisor.generate_executive_brief(region=region)
                except (APIError, RuntimeError, ValueError, OSError) as exc:
                    st.error(f"Could not generate briefing: {exc}")

        brief = st.session_state.get("latest_brief")
        if brief is not None:
            st.info(_md_safe(brief.headline))
            if getattr(brief, "generated_by", "ai") == "telemetry":
                st.caption("Built directly from live telemetry (AI engine under temporary high demand).")
            st.markdown(
                f"<div class='ls-brief-card'><b style='color:{ACCENT['rose']};'>Top Delay Risks</b><ul>"
                + "".join(f"<li>{html.escape(str(item))}</li>" for item in brief.top_delay_risks)
                + "</ul></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='ls-brief-card'><b style='color:{ACCENT['amber']};'>Inventory & Restocking Actions</b><ul>"
                + "".join(f"<li>{html.escape(str(item))}</li>" for item in brief.inventory_actions)
                + "</ul></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='ls-brief-card'><b style='color:{ACCENT['emerald']};'>Cost-Saving Playbooks</b><ul>"
                + "".join(f"<li>{html.escape(str(item))}</li>" for item in brief.cost_saving_playbooks)
                + "</ul></div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                "Download Briefing (.md)",
                data=_format_brief_markdown(brief, region).encode("utf-8"),
                file_name=f"logiscale_brief_{region.lower()}.md",
                mime="text/markdown",
                **STRETCH,
            )


def render_scale_tab(store: AppwriteGoldStore) -> None:
    eng = pd.DataFrame(store.bundle.engine_benchmark.get("results", []))
    dag = store.bundle.spark_dag_metrics
    base = dag.get("baseline", {})
    opt = dag.get("optimized", {})

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        fig_eng = make_subplots(rows=1, cols=2, subplot_titles=("Total Runtime (sec)", "Peak Memory Delta (MB)"))
        if not eng.empty:
            max_sec = max(float(eng["total_sec"].max()), 1.0)
            max_ram = max(float(eng["ram_delta_mb"].max()), 10.0)
            fig_eng.add_trace(
                go.Bar(
                    x=eng["engine"],
                    y=eng["total_sec"],
                    marker={"color": [ACCENT["rose"], ACCENT["emerald"], ACCENT["sky"]], "line": {"width": 0}},
                    text=[f"{v:.2f}s" for v in eng["total_sec"]],
                    textposition="outside",
                    cliponaxis=False,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig_eng.add_trace(
                go.Bar(
                    x=eng["engine"],
                    y=eng["ram_delta_mb"],
                    marker={"color": [ACCENT["rose"], ACCENT["emerald"], ACCENT["sky"]], "line": {"width": 0}},
                    text=[f"{v:.0f} MB" for v in eng["ram_delta_mb"]],
                    textposition="outside",
                    cliponaxis=False,
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
            fig_eng.update_yaxes(
                range=[0, max_sec * 1.25],
                automargin=True,
                gridcolor="rgba(128, 128, 128, 0.16)",
                griddash="dot",
                row=1,
                col=1,
            )
            fig_eng.update_yaxes(
                range=[0, max_ram * 1.25],
                automargin=True,
                gridcolor="rgba(128, 128, 128, 0.16)",
                griddash="dot",
                row=1,
                col=2,
            )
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
        fig_dag.add_trace(
            go.Bar(
                name="Unoptimized",
                x=["Heavy Shuffle", "Fast Broadcast"],
                y=[base.get("sort_merge_joins", 0), base.get("broadcast_joins", 0)],
                marker={"color": ACCENT["rose"], "line": {"width": 0}},
                text=[str(base.get("sort_merge_joins", 0)), str(base.get("broadcast_joins", 0))],
                textposition="outside",
                cliponaxis=False,
            ),
            row=1,
            col=2,
        )
        fig_dag.add_trace(
            go.Bar(
                name="Tuned",
                x=["Heavy Shuffle", "Fast Broadcast"],
                y=[opt.get("sort_merge_joins", 0), opt.get("broadcast_joins", 0)],
                marker={"color": ACCENT["emerald"], "line": {"width": 0}},
                text=[str(opt.get("sort_merge_joins", 0)), str(opt.get("broadcast_joins", 0))],
                textposition="outside",
                cliponaxis=False,
            ),
            row=1,
            col=2,
        )
        fig_dag.update_yaxes(
            range=[0, max(b_sec, o_sec, 1.0) * 1.25],
            automargin=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
            row=1,
            col=1,
        )
        fig_dag.update_yaxes(
            range=[0, max(base.get("sort_merge_joins", 0), opt.get("broadcast_joins", 0), 1) * 1.32],
            automargin=True,
            gridcolor="rgba(128, 128, 128, 0.16)",
            griddash="dot",
            row=1,
            col=2,
        )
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

    tier = st.radio(
        "Projected Shipment Volume",
        ["1x Current (5M Shipments)", "10x Regional Growth (50M Shipments)", "100x Enterprise (500M Shipments)"],
        horizontal=True,
    )
    specs = {
        "1x Current (5M Shipments)": ("70.3 MB compressed", "Single-Node Dev Cluster", "35.4 sec daily batch", "$0 / month", "Current verified benchmark with 100% row parity."),
        "10x Regional Growth (50M Shipments)": ("~0.70 GB compressed", "1 Driver + 4 Spot Workers (16 GB each)", "~2.1 min daily batch", "$14 - $28 / month", "Single-machine pandas runs out of RAM; adaptive cloud Spark handles skew seamlessly."),
        "100x Enterprise (500M Shipments)": ("~7.0 GB compressed", "1 Driver + 16 Spot Workers (32 GB each)", "~6.5 min daily batch", "$120 - $210 / month", "Date-partitioned incremental loads keep executive dashboards sub-second."),
    }
    vol, cluster, runtime, cost, note = specs[tier]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Storage Footprint", vol)
    c2.metric("Recommended Compute", cluster)
    c3.metric("Estimated Batch Time", runtime)
    c4.metric("Estimated Cloud Cost", cost)
    st.info(note)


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
        horizon_map = {"Full Year (365 Days)": 0, "Last 90 Days": 90, "Last 30 Days": 30}
        sel_horizon_label = st.selectbox("Reporting Window", list(horizon_map.keys()))
        horizon_days = horizon_map[sel_horizon_label]

        st.divider()
        export_df = store.bundle.route_kpis if sel_region == "ALL" else store.bundle.route_kpis[store.bundle.route_kpis["region"] == sel_region]
        st.download_button(
            "Download Route Report (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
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
            st.cache_resource.clear()
            st.rerun()

    region_display = "All Regions" if sel_region == "ALL" else f"{sel_region} Region"
    st.markdown(
        f"""
        <div class="ls-banner">
            <span class="ls-live-pill"><span class="ls-live-dot"></span>LIVE NETWORK MONITOR</span>
            <h1 class="ls-banner-title">LogiScale Supply Chain Control Tower</h1>
            <div class="ls-banner-sub">
                Active Scope: <b>{html.escape(region_display)}</b> &middot; Window: <b>{html.escape(sel_horizon_label)}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    snap = store.get_executive_snapshot(region=sel_region)
    routes = store.bundle.route_kpis if sel_region == "ALL" else store.bundle.route_kpis[store.bundle.route_kpis["region"] == sel_region]
    wh = store.bundle.warehouse_inventory if sel_region == "ALL" else store.bundle.warehouse_inventory[store.bundle.warehouse_inventory["region"] == sel_region]
    p99_delay = snap["p99_delay_min"]
    cost_per_ship = snap["total_detention_usd"] / snap["total_shipments"] if snap["total_shipments"] > 0 else 0.0
    otif_gap = round(snap["otif_pct"] - OTIF_TARGET_PCT, 1)
    min_doc = float(wh["days_of_cover"].min()) if len(wh) else 0.0

    _render_kpi_grid(
        [
            ("Shipments Monitored", f"{snap['total_shipments']:,}", f"Across {len(routes)} active routes", ACCENT["sky"], region_display),
            ("On-Time In-Full", f"{snap['otif_pct']:.2f}%", f"Avg delay: {snap['avg_delay_min']:.1f} min", ACCENT["emerald"] if snap["otif_pct"] >= OTIF_TARGET_PCT else ACCENT["amber"], f"{otif_gap:+.1f}% vs target"),
            ("Severe Delay (P90)", f"{snap['p90_delay_min']:.1f} min", f"Extreme tail (P99): {p99_delay:.1f} min", ACCENT["amber"], "SLA Tail"),
            ("Detention Exposure", f"${snap['total_detention_usd'] / 1e6:.2f}M", f"${cost_per_ship:.2f}/shipment | {snap['gps_anomalies']:,} GPS alerts", ACCENT["rose"], "Cost Impact"),
            ("Stockout Watch", f"{snap['warehouses_at_stockout_risk']} / {snap['warehouses_total']}", f"Lowest inventory cover: {min_doc:.1f} days", ACCENT["rose"] if snap["warehouses_at_stockout_risk"] > 0 else ACCENT["emerald"], "Below Reorder"),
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