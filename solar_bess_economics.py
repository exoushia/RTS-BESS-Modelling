"""Streamlit app: rooftop solar + battery unit economics for Gujarat households."""

import copy

import matplotlib.pyplot as plt
import numpy as np
import numpy_financial as npf
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from scipy.interpolate import make_interp_spline

st.set_page_config(
    page_title="Solar + BESS Economics",
    page_icon="☀️",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #f8f9fa !important;
        color: #1a1a1a !important;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 100%;
        background-color: #f8f9fa;
    }
    html, body, [class*="css"] {
        font-size: 16px;
        background-color: #f8f9fa;
        color: #1a1a1a;
    }
    h1, h2, h3, h4, p, label, span {
        color: #1a1a1a;
    }
    [data-testid="stTabs"] button {
        color: #1a1a1a;
    }
    [data-baseweb="tab-panel"] {
        background-color: #f8f9fa;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
    }
    div[data-testid="stMetric"] label {
        font-size: 14px !important;
        color: #555 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        color: #1a1a1a !important;
    }
    .stSlider label, .stNumberInput label, .stSelectbox label, .stRadio label {
        font-size: 16px !important;
        font-weight: 600 !important;
        font-style: normal !important;
        color: #1a1a1a !important;
    }
    .input-label {
        font-size: 16px;
        font-weight: 600;
        font-style: normal;
        color: #1a1a1a;
        margin-bottom: 0.15rem;
        margin-top: 0.75rem;
    }
    .input-desc {
        color: #777;
        font-size: 12px;
        margin-top: -0.25rem;
        margin-bottom: 1.1rem;
        font-style: italic;
        font-weight: 400;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LIGHT_LAYOUT = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f8f9fa",
    font=dict(color="#1a1a1a", size=14),
    xaxis=dict(gridcolor="#e6e6e6", linecolor="#cccccc"),
    yaxis=dict(gridcolor="#e6e6e6", linecolor="#cccccc"),
)

SCENARIOS = {
    "S1": "Solar Only",
    "S2": "Solar + Battery",
    "S3": "Solar + Battery + ToD",
}

SCENARIO_DESCRIPTIONS = {
    "S1": "Solar + net billing export. No battery. No ToD.",
    "S2": "Battery charges from solar only. Flat tariff. Self-consumption maximised.",
    "S3": "Same as S2 but ToD applies: off-peak 9am–5pm, peak 6–9am & 5–9pm, base otherwise.",
}

# Fixed system sizing (6 × 545 W panels)
SOLAR_KWP = 3.27
BATTERY_KWH = 5
# Assumed battery power capability (0.5C for 5 kWh -> 2.5 kW)
BATTERY_MAX_C_RATE = 0.5

# Fixed household load profile (backend only — not editable in UI)
FIXED_ANNUAL_CONSUMPTION_KWH = 5500
FIXED_PEAK_SOLAR_RATIO = 3.8
HOUSEHOLD_DESCRIPTION = "1–2 ACs + water heater"

MONTH_META = [
    ("Jan", "Winter"),
    ("Feb", "Winter"),
    ("Mar", "Summer"),
    ("Apr", "Summer"),
    ("May", "Summer"),
    ("Jun", "Summer"),
    ("Jul", "Summer"),
    ("Aug", "Summer"),
    ("Sep", "Summer"),
    ("Oct", "Summer"),
    ("Nov", "Summer"),
    ("Dec", "Summer"),
]

DAYS_PER_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
PEAK_EVENING_HOURS = (17, 18, 19, 20)
PEAK_MORNING_HOURS = (6, 7, 8)
OFFPEAK_HOURS = tuple(range(9, 17))
SOLAR_HOURS = OFFPEAK_HOURS
PEAK_HOURS = PEAK_MORNING_HOURS + PEAK_EVENING_HOURS

WINTER_MONTH_NAMES = [name for name, season in MONTH_META if season == "Winter"]
SUMMER_MONTH_NAMES = [name for name, season in MONTH_META if season == "Summer"]
OVERNIGHT_BASELOAD_FRAC = 0.28


def _overnight_hour_indices(season: str) -> tuple[int, ...]:
    """Hours that carry uniform overnight load (not solar, not peak)."""
    excluded = set(SOLAR_HOURS) | set(PEAK_EVENING_HOURS)
    if season == "Winter":
        excluded |= set(PEAK_MORNING_HOURS)
    return tuple(h for h in range(24) if h not in excluded)


def _desc(text: str) -> None:
    st.markdown(f'<p class="input-desc">{text}</p>', unsafe_allow_html=True)


def _label(text: str) -> None:
    st.markdown(f'<p class="input-label">{text}</p>', unsafe_allow_html=True)


def _fmt_inr(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"₹{value:,.0f}"


def _fmt_pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{value:.1f}%"


def _safe_irr(cash_flows: list[float]) -> float | None:
    try:
        irr = npf.irr(cash_flows)
        if irr is None or np.isnan(irr):
            return None
        return float(irr) * 100
    except (ValueError, ArithmeticError):
        return None


def _safe_npv(rate: float, cash_flows: list[float]) -> float:
    try:
        return float(npf.npv(rate, cash_flows))
    except (ValueError, ArithmeticError):
        return float("nan")


def _tariff_type(hour: int, scenario: str) -> str:
    if scenario != "S3":
        return "flat"
    if hour in PEAK_MORNING_HOURS or hour in PEAK_EVENING_HOURS:
        return "peak"
    if hour in OFFPEAK_HOURS:
        return "offpeak"
    return "base"


def _rate_for_hour(
    hour: int,
    scenario: str,
    tariff: float,
    peak_tariff: float,
    offpeak_tariff: float,
) -> float:
    ttype = _tariff_type(hour, scenario)
    if ttype == "peak":
        return peak_tariff
    if ttype == "offpeak":
        return offpeak_tariff
    return tariff


def _day_to_month(day: int) -> int:
    remaining = day
    for m, days in enumerate(DAYS_PER_MONTH):
        if remaining < days:
            return m
        remaining -= days
    return 11


def _overnight_uniform_kw(season: str, daytime_load: float) -> float:
    """Uniform overnight kW: legacy shaped overnight energy spread evenly."""
    baseload = max(0.08, daytime_load * OVERNIGHT_BASELOAD_FRAC)
    overnight_hours = _overnight_hour_indices(season)
    shaped_total = 0.0
    for h in overnight_hours:
        if season == "Winter":
            shaped_total += baseload
        else:
            night_level = max(daytime_load, 0.2)
            night_shape = np.exp(-0.5 * ((h - 22.0) / 3.0) ** 2)
            shaped_total += max(baseload, night_level + night_shape * daytime_load * 0.25)
    return shaped_total / len(overnight_hours)


def _build_daily_load_kw(
    season: str,
    peak_load: float,
    daytime_load: float,
    peak_scale: float = 1.0,
) -> np.ndarray:
    """Build 24-hour load profile (kW). Only 'Summer' or 'Winter'.

    Three flat bands:
    - Solar hours (9am–5pm): daytime_load
    - Peak hours (evening 5–9pm; winter morning 6–9am): peak_target (same height)
    - Overnight (all other hours): uniform load — excess not in solar/peaks
    """
    peak_target = peak_load * peak_scale
    load = np.zeros(24)

    load[9:17] = daytime_load
    for h in PEAK_EVENING_HOURS:
        load[h] = peak_target
    if season == "Winter":
        for h in PEAK_MORNING_HOURS:
            load[h] = peak_target

    overnight_hours = _overnight_hour_indices(season)

    # Residual / overnight load spread uniformly across all non-solar, non-peak hours.
    overnight_uniform = _overnight_uniform_kw(season, daytime_load)
    for h in overnight_hours:
        load[h] = overnight_uniform

    return load


def _profile_max_kw(peak_load: float, daytime_load: float, peak_scale: float = 1.0) -> float:
    return max(
        _build_daily_load_kw(season, peak_load, daytime_load, peak_scale).max()
        for season in ("Summer", "Winter")
    )


def _compute_annual_kwh(
    peak_load: float,
    daytime_load: float,
    peak_scale: float = 1.0,
) -> float:
    total = 0.0
    for month_idx, (_, season) in enumerate(MONTH_META):
        daily = _build_daily_load_kw(season, peak_load, daytime_load, peak_scale).sum()
        total += daily * DAYS_PER_MONTH[month_idx]
    return total


def _evening_to_solar_ratio(
    peak_load: float,
    daytime_load: float,
    peak_scale: float = 1.0,
) -> float:
    load = _build_daily_load_kw("Summer", peak_load, daytime_load, peak_scale)
    solar_avg = load[9:17].mean()
    evening_avg = load[list(PEAK_EVENING_HOURS)].mean()
    return evening_avg / solar_avg if solar_avg > 0 else 1.0


def _morning_to_solar_ratio(
    peak_load: float,
    daytime_load: float,
    peak_scale: float = 1.0,
) -> float:
    load = _build_daily_load_kw("Winter", peak_load, daytime_load, peak_scale)
    solar_avg = load[9:17].mean()
    morning_avg = load[list(PEAK_MORNING_HOURS)].mean()
    return morning_avg / solar_avg if solar_avg > 0 else 1.0


def _solve_base_load_levels(annual_kwh: float, peak_solar_ratio: float) -> tuple[float, float]:
    lo, hi = 0.05, 1.5
    for _ in range(60):
        mid = (lo + hi) / 2
        annual = _compute_annual_kwh(mid * peak_solar_ratio, mid)
        if annual < annual_kwh:
            lo = mid
        else:
            hi = mid
    daytime_load = (lo + hi) / 2
    peak_load = daytime_load * peak_solar_ratio
    return peak_load, daytime_load


def resolve_load_profile_params() -> tuple[float, float, float]:
    """Derive peak_load and daytime_load for the fixed household profile."""
    peak_load, daytime_load = _solve_base_load_levels(
        FIXED_ANNUAL_CONSUMPTION_KWH, FIXED_PEAK_SOLAR_RATIO
    )
    return peak_load, daytime_load, 1.0


def fixed_load_profile_params() -> dict:
    """All load-profile values used by the model (fixed on backend)."""
    peak_load, daytime_load, peak_scale = resolve_load_profile_params()
    summer_load = _build_daily_load_kw("Summer", peak_load, daytime_load, peak_scale)
    winter_load = _build_daily_load_kw("Winter", peak_load, daytime_load, peak_scale)
    summer_overnight = _overnight_hour_indices("Summer")
    winter_overnight = _overnight_hour_indices("Winter")
    return {
        "annual_consumption": FIXED_ANNUAL_CONSUMPTION_KWH,
        "peak_solar_ratio": FIXED_PEAK_SOLAR_RATIO,
        "max_peak_kw": _profile_max_kw(peak_load, daytime_load, peak_scale),
        "peak_load": peak_load,
        "daytime_load": daytime_load,
        "peak_scale": peak_scale,
        "summer_daily_kwh": float(summer_load.sum()),
        "winter_daily_kwh": float(winter_load.sum()),
        "modeled_annual_kwh": _compute_annual_kwh(peak_load, daytime_load, peak_scale),
        "achieved_ratio": _evening_to_solar_ratio(peak_load, daytime_load, peak_scale),
        "morning_ratio": _morning_to_solar_ratio(peak_load, daytime_load, peak_scale),
        "solar_hour_avg_kw": float(summer_load[9:17].mean()),
        "evening_peak_avg_kw": float(summer_load[list(PEAK_EVENING_HOURS)].mean()),
        "morning_peak_avg_kw": float(winter_load[list(PEAK_MORNING_HOURS)].mean()),
        "overnight_uniform_kw": float(summer_load[summer_overnight[0]]),
        "winter_overnight_uniform_kw": float(winter_load[winter_overnight[0]]),
    }


def _club_profile_groups(
    peak_load: float, daytime_load: float, peak_scale: float = 1.0
) -> list[dict]:
    """Group months that share an identical hourly load profile."""
    groups: list[dict] = []

    for month_name, season in MONTH_META:
        load = _build_daily_load_kw(season, peak_load, daytime_load, peak_scale)
        profile_key = tuple(np.round(load, 4))

        matched = next((g for g in groups if g["key"] == profile_key), None)
        if matched is None:
            groups.append(
                {
                    "key": profile_key,
                    "load": load,
                    "months": [month_name],
                    "seasons": {season},
                }
            )
        else:
            matched["months"].append(month_name)
            matched["seasons"].add(season)

    for group in groups:
        seasons = sorted(group["seasons"], key=lambda s: ("Summer", "Winter").index(s))
        months = group["months"]
        if len(seasons) == 1:
            group["label"] = f"{seasons[0]} ({', '.join(months)})"
        else:
            group["label"] = f"{' & '.join(seasons)} ({', '.join(months)})"
        group["primary_season"] = seasons[0]

    return groups


@st.cache_data(show_spinner=False)
def build_representative_load_profiles(
    peak_load: float, daytime_load: float, peak_scale: float = 1.0
) -> pd.DataFrame:
    """Build hourly load (kW) for each of 12 representative days."""
    rows: list[dict] = []

    for month_name, season in MONTH_META:
        load = _build_daily_load_kw(season, peak_load, daytime_load, peak_scale)
        for hour in range(24):
            rows.append(
                {
                    "Month": month_name,
                    "Season": season,
                    "Hour": hour,
                    "Load_kW": float(load[hour]),
                }
            )

    return pd.DataFrame(rows)


def render_load_profile_chart(
    peak_load: float, daytime_load: float, peak_scale: float = 1.0
) -> None:
    groups = _club_profile_groups(peak_load, daytime_load, peak_scale)
    season_colors = {
        "Winter": "#2166ac",
        "Summer": "#d73027",
    }

    fig, ax = plt.subplots(figsize=(14, 6), facecolor="#ffffff")
    sns.set_style("whitegrid", {"axes.facecolor": "#ffffff", "figure.facecolor": "#ffffff"})
    ax.set_facecolor("#ffffff")

    for group in groups:
        x = np.arange(24)
        y = group["load"]
        x_smooth = np.linspace(0, 23, 200)
        spline = make_interp_spline(x, y, k=3)
        y_smooth = np.clip(spline(x_smooth), 0, None)
        color = season_colors.get(group["primary_season"], "#333333")
        ax.plot(
            x_smooth,
            y_smooth,
            color=color,
            linewidth=2.5,
            label=group["label"],
        )

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Load (kW)")
    ax.set_title("Representative daily load profiles (fixed household)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=90)
    ax.axvspan(6, 9, alpha=0.08, color="red")
    ax.axvspan(17, 21, alpha=0.08, color="red")
    ax.axvspan(9, 17, alpha=0.06, color="green")
    ymax = ax.get_ylim()[1]
    ax.text(7.5, ymax * 0.95, "Peak\n6–9am", ha="center", fontsize=9, color="#8b0000")
    ax.text(19, ymax * 0.95, "Peak\n5–9pm", ha="center", fontsize=9, color="#8b0000")
    ax.text(13, ymax * 0.82, "Off-peak\n9am–5pm", ha="center", fontsize=9, color="#006400")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=10, title="Profile group")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _hourly_load_for_month(
    month_idx: int, peak_load: float, daytime_load: float, peak_scale: float = 1.0
) -> np.ndarray:
    season = MONTH_META[month_idx][1]
    return _build_daily_load_kw(season, peak_load, daytime_load, peak_scale)


def _hourly_solar_profile(solar_daily_gen: float) -> np.ndarray:
    solar = np.zeros(24)
    solar_hours = np.array(SOLAR_HOURS)
    weights = np.exp(-0.5 * ((solar_hours - 12.0) / 1.8) ** 2)
    weights /= weights.sum()
    solar[solar_hours] = weights * solar_daily_gen
    return solar


@st.cache_data(show_spinner=False)
def simulate_scenario(params: dict, scenario: str) -> dict:
    """Run hourly dispatch simulation for one scenario."""
    p = copy.deepcopy(params)
    p["solar_kwp"] = SOLAR_KWP
    p["battery_kwh"] = BATTERY_KWH

    solar_daily_gen = p["solar_kwp"] * p["psh"] * p["performance_ratio"] / 100
    rte_frac = p["rte"] / 100
    charge_eff = rte_frac ** 0.5
    discharge_eff = rte_frac ** 0.5
    battery_usable = p["battery_kwh"] * p["dod"] / 100
    battery_reserve_kwh = p["battery_kwh"] * (1 - p["dod"] / 100)

    annual_savings: list[float] = []
    battery_capacity_by_year: list[float] = []
    monthly_breakdown: dict[int, dict[str, float]] | None = None

    # Design choice: SoC is continuous across years (no annual reset), so end-of-year SoC
    # becomes next year's starting SoC. This avoids artificial yearly discontinuities.
    # Start from a non-zero SoC: reserve floor + 25% of initial usable energy.
    battery_soc = battery_reserve_kwh + 0.25 * battery_usable
    total_cycles = 0.0

    peak_load, daytime_load, peak_scale = resolve_load_profile_params()

    for year in range(p["project_lifetime"]):
        degradation = min(0.30, total_cycles / p["cycle_life"] * 0.20)
        effective_usable = battery_usable * (1 - degradation)
        battery_capacity_by_year.append(effective_usable)
        # Reserve floor is fixed to nameplate DoD: nameplate_kWh * (1 - DoD).
        # Degradation shrinks the usable ceiling (soc_max), not the reserve floor.
        soc_min = battery_reserve_kwh
        soc_max = soc_min + effective_usable
        # Clamp carry-over SoC to the degraded year's valid [soc_min, soc_max] band.
        battery_soc = min(max(battery_soc, soc_min), soc_max)
        max_charge_rate_kw = p["battery_kwh"] * BATTERY_MAX_C_RATE
        max_discharge_rate_kw = p["battery_kwh"] * BATTERY_MAX_C_RATE

        tariff = p["base_tariff"] * (1 + p["tariff_escalation"] / 100) ** year
        peak_tariff = tariff * (1 + p["tod_surcharge"] / 100)
        offpeak_tariff = tariff * (1 - p["tod_rebate"] / 100)
        annual_bill = 0.0
        annual_baseline_bill = 0.0
        year_cycles = 0.0

        if year == 0 and scenario == "S3":
            monthly_breakdown = {m: {"solar": 0.0, "battery": 0.0, "tod": 0.0} for m in range(12)}

        for day in range(365):
            month_idx = _day_to_month(day)
            hourly_load = _hourly_load_for_month(
                month_idx, peak_load, daytime_load, peak_scale
            )
            hourly_solar = _hourly_solar_profile(solar_daily_gen)

            daily_bill = 0.0
            daily_baseline = 0.0
            daily_export_revenue = 0.0
            daily_solar_savings = 0.0
            daily_battery_savings = 0.0
            daily_tod_savings = 0.0
            day_charge_kwh = 0.0
            for hour in range(24):
                load_kwh = hourly_load[hour]
                gen_kwh = hourly_solar[hour]
                rate = _rate_for_hour(hour, scenario, tariff, peak_tariff, offpeak_tariff)
                is_peak_hour = hour in PEAK_HOURS

                daily_baseline += load_kwh * rate

                solar_to_load = min(gen_kwh, load_kwh)
                gen_remaining = gen_kwh - solar_to_load
                load_remaining = load_kwh - solar_to_load

                daily_solar_savings += solar_to_load * tariff

                if hour in SOLAR_HOURS and scenario in ("S2", "S3"):
                    charge_input = min(
                        gen_remaining,
                        max(0.0, (soc_max - battery_soc) / max(charge_eff, 1e-9)),
                        max_charge_rate_kw,
                    )
                    charge_to_soc = charge_input * charge_eff
                    battery_soc += charge_to_soc
                    gen_remaining -= charge_input
                    day_charge_kwh += charge_to_soc

                if gen_remaining > 0:
                    daily_export_revenue += gen_remaining * p["net_billing_rate"]
                    daily_solar_savings += gen_remaining * (tariff - p["net_billing_rate"])

                # Battery can discharge in any non-solar hour (peak and overnight/base hours).
                if (hour not in SOLAR_HOURS) and scenario in ("S2", "S3") and battery_soc > soc_min:
                    available_soc = max(0.0, battery_soc - soc_min)
                    hourly_discharge_soc_cap = min(
                        available_soc,
                        max_discharge_rate_kw / max(discharge_eff, 1e-9),
                    )
                    consumer_delivered_cap = hourly_discharge_soc_cap * discharge_eff
                    to_consumer = min(load_remaining, consumer_delivered_cap)
                    to_consumer_soc = to_consumer / max(discharge_eff, 1e-9)
                    battery_soc -= to_consumer_soc

                    served = to_consumer
                    load_remaining -= served
                    daily_battery_savings += served * rate
                    if scenario == "S3":
                        daily_tod_savings += served * (rate - tariff)

                if load_remaining > 0:
                    daily_bill += load_remaining * rate
                    if scenario == "S3":
                        # Intentional sign behavior:
                        # - Off-peak hours: (tariff - rate) > 0 => positive ToD savings (rebate benefit).
                        # - Peak hours: (tariff - rate) < 0 => negative ToD savings (surcharge penalty).
                        # This captures hourly ToD benefit/penalty on residual grid imports.
                        daily_tod_savings += load_remaining * (tariff - rate)

            annual_baseline_bill += daily_baseline
            annual_bill += daily_bill - daily_export_revenue

            # Monthly chart is labeled "Year 1", so only accumulate the first simulation year.
            if monthly_breakdown is not None and year == 0:
                monthly_breakdown[month_idx]["solar"] += daily_solar_savings
                monthly_breakdown[month_idx]["battery"] += daily_battery_savings
                monthly_breakdown[month_idx]["tod"] += daily_tod_savings

            if effective_usable > 0:
                year_cycles += day_charge_kwh / effective_usable

        total_cycles += year_cycles

        o_and_m = (
            p["solar_kwp"] * p["solar_cost"]
            + (p["battery_kwh"] * p["battery_cost"] if scenario != "S1" else 0)
        ) * p["om_rate"] / 100

        net_saving = annual_baseline_bill - annual_bill - o_and_m
        annual_savings.append(net_saving)

    solar_capex = p["solar_kwp"] * p["solar_cost"]
    battery_capex = 0.0 if scenario == "S1" else p["battery_kwh"] * p["battery_cost"]
    capex = solar_capex + battery_capex

    cash_flows = [-capex] + annual_savings
    irr = _safe_irr(cash_flows)
    npv = _safe_npv(p["discount_rate"] / 100, cash_flows)

    cumulative = np.cumsum(cash_flows)
    payback = next((i for i, v in enumerate(cumulative) if v >= 0), None)

    return {
        "annual_savings": annual_savings,
        "baseline_bill": annual_baseline_bill / p["project_lifetime"],
        "capex": capex,
        "irr": irr,
        "npv": npv,
        "payback": payback,
        "battery_capacity_by_year": battery_capacity_by_year,
        "cash_flows": cash_flows,
        "cumulative": cumulative.tolist(),
        "lifetime_savings": sum(annual_savings),
        "monthly_breakdown": monthly_breakdown,
    }


@st.cache_data(show_spinner=False)
def run_tornado(
    base_params: dict, scenario: str = "S3"
) -> tuple[dict, float | None, dict[str, dict[str, float]]]:
    sensitivity_params = {
        "battery_cost": (20000, 55000),
        "tariff_escalation": (0.0, 5.0),
        "tod_surcharge": (5.0, 50.0),
        "solar_cost": (45000, 70000),
        "psh": (4.5, 6.5),
        "cycle_life": (3000, 6000),
        "discount_rate": (6.0, 20.0),
        "om_rate": (0.0, 5.0),
    }

    label_map = {
        "battery_cost": "Battery cost",
        "tariff_escalation": "Tariff escalation",
        "tod_surcharge": "ToD differential",
        "solar_cost": "Solar EPC cost",
        "psh": "Peak sun hours",
        "cycle_life": "Cycle life",
        "discount_rate": "Discount rate",
        "om_rate": "O&M rate",
    }

    base_irr = simulate_scenario(base_params, scenario)["irr"]
    results: dict[str, dict[str, float | None]] = {}
    param_ranges: dict[str, dict[str, float]] = {}

    for param, (low, high) in sensitivity_params.items():
        label = label_map[param]
        results[label] = {}
        param_ranges[label] = {
            "pessimistic": low,
            "base": float(base_params[param]),
            "optimistic": high,
        }
        for val, label in [(low, "pessimistic"), (high, "optimistic")]:
            p = copy.deepcopy(base_params)
            p[param] = val
            results[label_map[param]][label] = simulate_scenario(p, scenario)["irr"]

    return results, base_irr, param_ranges


def render_fixed_load_profile_section(params: dict) -> None:
    """Display-only household load profile (values fixed on backend)."""
    st.subheader("Section A — Household Load Profile")
    st.markdown(
        f"**{HOUSEHOLD_DESCRIPTION}** · **{FIXED_ANNUAL_CONSUMPTION_KWH:,.0f} kWh/yr** · "
        f"peak-to-solar ratio **{FIXED_PEAK_SOLAR_RATIO:.1f}×** (fixed)"
    )
    _desc(
        "Water heater drives a **morning peak (6–9am, Jan–Feb only)** at the **same kW level** as the evening peak. "
        "**Mar–Dec** use the summer shape: solar hours 9am–5pm, evening peak 5–9pm. "
        "All other hours carry **uniform overnight load**."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annual consumption", f"{params['annual_consumption']:,.0f} kWh")
    m2.metric("Peak : solar-hour ratio", f"{params['peak_solar_ratio']:.1f}×")
    m3.metric("Max hourly demand", f"{params['max_peak_kw']:.2f} kW")
    m4.metric("Modeled annual load", f"{params['modeled_annual_kwh']:,.0f} kWh")

    with st.expander("How the load profile is derived", expanded=True):
        winter_days = sum(DAYS_PER_MONTH[i] for i, (_, s) in enumerate(MONTH_META) if s == "Winter")
        summer_days = 365 - winter_days
        st.markdown(
            f"""
**Step 1 — Household anchor**

| Item | Value |
|------|-------|
| Appliances | {HOUSEHOLD_DESCRIPTION} |
| Target annual consumption | {FIXED_ANNUAL_CONSUMPTION_KWH:,.0f} kWh |
| Peak evening : solar-hour ratio | {FIXED_PEAK_SOLAR_RATIO:.1f}× |

**Step 2 — Solve base load levels**

Binary search finds daytime load (avg kW, 9am–5pm) and peak load so the **weighted sum of winter + summer daily profiles** equals **{FIXED_ANNUAL_CONSUMPTION_KWH:,.0f} kWh/yr**.

| Derived level | Value |
|---------------|-------|
| Daytime load (9am–5pm avg) | **{params['daytime_load']:.3f} kW** |
| Peak load (morning & evening, same height) | **{params['peak_load']:.3f} kW** |
| Achieved evening : solar ratio (summer) | **{params['achieved_ratio']:.2f}×** |
| Achieved morning : solar ratio (winter) | **{params['morning_ratio']:.2f}×** |
| Uniform overnight load (summer) | **{params['overnight_uniform_kw']:.3f} kW** |
| Uniform overnight load (winter) | **{params['winter_overnight_uniform_kw']:.3f} kW** |

**Step 3 — Two representative daily shapes**

| Profile | Months | Days/yr | Daily energy | Key features |
|---------|--------|---------|--------------|--------------|
| **Winter** | {', '.join(WINTER_MONTH_NAMES)} | {winter_days} | **{params['winter_daily_kwh']:.1f} kWh** | Morning & evening peaks at **{params['peak_load']:.2f} kW**; uniform overnight **{params['winter_overnight_uniform_kw']:.2f} kW** |
| **Summer** | {', '.join(SUMMER_MONTH_NAMES[:3])} … {SUMMER_MONTH_NAMES[-1]} | {summer_days} | **{params['summer_daily_kwh']:.1f} kWh** | Evening peak **{params['peak_load']:.2f} kW**; uniform overnight **{params['overnight_uniform_kw']:.2f} kW** (incl. 6–9am) |

**Step 4 — Annual check**

`{winter_days} × {params['winter_daily_kwh']:.1f} + {summer_days} × {params['summer_daily_kwh']:.1f}` = **{params['modeled_annual_kwh']:,.0f} kWh** (target {FIXED_ANNUAL_CONSUMPTION_KWH:,.0f} kWh)
            """
        )

    st.markdown("**Representative daily load profiles**")
    render_load_profile_chart(params["peak_load"], params["daytime_load"], params["peak_scale"])


def render_inputs() -> dict:
    params: dict = dict(fixed_load_profile_params())

    render_fixed_load_profile_section(params)

    st.subheader("Section B — System Size and Cost")
    st.info(
        f"**Fixed system sizing:** {SOLAR_KWP} kWp solar (6 × 545 W panels) · "
        f"{BATTERY_KWH} kWh battery (nameplate)"
    )
    params["solar_kwp"] = SOLAR_KWP
    params["battery_kwh"] = BATTERY_KWH

    _label("Solar EPC cost (₹/kWp)")
    params["solar_cost"] = st.number_input(
        "Solar EPC cost (₹/kWp)",
        min_value=40000,
        max_value=75000,
        value=57000,
        step=500,
        label_visibility="collapsed",
    )
    _desc("Installed cost per kWp for the fixed rooftop array.")

    _label("Battery cost (₹/kWh)")
    params["battery_cost"] = st.number_input(
        "Battery cost (₹/kWh)",
        min_value=20000,
        max_value=60000,
        value=39700,
        step=500,
        label_visibility="collapsed",
    )
    _desc("Installed cost per kWh of nameplate battery capacity.")

    _label("O&M cost (% of system cost/year)")
    params["om_rate"] = st.slider(
        "O&M cost (% of system cost/year)",
        0.0,
        5.0,
        1.0,
        step=0.5,
        label_visibility="collapsed",
    )
    _desc("Annual maintenance, cleaning, and inverter servicing as a share of upfront cost.")

    st.subheader("Section C — Tariff Parameters (Gujarat)")
    _label("Base grid tariff (₹/kWh)")
    params["base_tariff"] = st.slider(
        "Base grid tariff (₹/kWh)",
        5.0,
        12.0,
        7.9,
        step=0.1,
        label_visibility="collapsed",
    )
    _desc("Flat energy rate used for baseline bills and non ToD hours.")

    _label("ToD peak surcharge (%)")
    params["tod_surcharge"] = st.slider(
        "ToD peak surcharge (%)",
        5,
        50,
        20,
        step=5,
        label_visibility="collapsed",
    )
    _desc("Extra charge on base tariff during peak hours: 6 to 9am and 5 to 9pm.")

    _label("ToD off-peak rebate (%)")
    params["tod_rebate"] = st.slider(
        "ToD off-peak rebate (%)",
        5,
        50,
        20,
        step=5,
        label_visibility="collapsed",
    )
    _desc("Discount on base tariff during off peak solar hours: 9am to 5pm.")

    _label("Net billing export rate (₹/kWh)")
    params["net_billing_rate"] = st.slider(
        "Net billing export rate (₹/kWh)",
        1.0,
        5.0,
        2.0,
        step=0.1,
        label_visibility="collapsed",
    )
    _desc("Payment received for solar exported to the grid under net billing.")

    _label("Annual tariff escalation (%/year)")
    params["tariff_escalation"] = st.slider(
        "Annual tariff escalation (%/year)",
        0.0,
        8.0,
        4.0,
        step=0.5,
        label_visibility="collapsed",
    )
    _desc("Year on year increase applied equally to grid tariffs and FiT.")

    st.subheader("Section D — Financial Parameters")
    _label("Discount rate (%)")
    params["discount_rate"] = st.slider(
        "Discount rate (%)",
        6,
        20,
        10,
        step=1,
        label_visibility="collapsed",
    )
    _desc("Household cost of capital used to discount future savings to present value.")

    _label("Project lifetime (years)")
    params["project_lifetime"] = st.slider(
        "Project lifetime (years)",
        15,
        30,
        25,
        step=1,
        label_visibility="collapsed",
    )
    _desc("Analysis horizon, aligned with warranted solar panel life.")

    st.subheader("Section E — Battery Technical Parameters")
    _label("Battery DoD (%)")
    params["dod"] = st.slider(
        "Battery DoD (%)",
        60,
        100,
        80,
        step=1,
        label_visibility="collapsed",
    )
    _desc("Usable share of nameplate battery capacity per cycle.")

    _label("Round-trip efficiency (%)")
    params["rte"] = st.slider(
        "Round-trip efficiency (%)",
        60,
        100,
        95,
        step=1,
        label_visibility="collapsed",
    )
    _desc("Energy retained after one full charge and discharge.")

    _label("Cycle life to 80% capacity (cycles)")
    params["cycle_life"] = st.slider(
        "Cycle life to 80% capacity (cycles)",
        3000,
        6000,
        4000,
        step=100,
        label_visibility="collapsed",
    )
    _desc(
        "Each full charge discharge counts toward cycle life; usable capacity fades linearly "
        "from 100% to 80% by this cycle count, then continues fading in the simulation."
    )
    st.caption(
        "Battery cycle logic used in model: battery charges only from surplus solar between 9am and 5pm. "
        "Charge rate is capped by both available solar surplus and assumed battery power limit (0.5C). "
        "Stored energy is reduced by round trip efficiency and cannot exceed degraded usable capacity. "
        "Battery never discharges below reserve SoC floor implied by DoD. "
        "Scenario 2 discharges to household load in any non solar hour. "
        "Scenario 3 uses same discharge rule as Scenario 2 but with ToD prices applied. "
        "Equivalent full cycles per day are accumulated as charged energy divided by effective usable capacity."
    )
    usable_kwh = BATTERY_KWH * params["dod"] / 100
    max_power_kw = BATTERY_KWH * BATTERY_MAX_C_RATE
    discharge_hours = usable_kwh / max_power_kw if max_power_kw > 0 else 0
    _desc(
        f"Practical runtime guide: with {BATTERY_KWH:.0f} kWh battery, usable energy is ~{usable_kwh:.1f} kWh at "
        f"{params['dod']:.0f}% DoD. At assumed max discharge power {max_power_kw:.1f} kW, continuous discharge "
        f"lasts about {discharge_hours:.1f} hours."
    )

    _label("Peak sun hours (hrs/day)")
    params["psh"] = st.slider(
        "Peak sun hours (hrs/day)",
        4.5,
        6.5,
        5.5,
        step=0.1,
        label_visibility="collapsed",
    )
    _desc("Average daily equivalent sun hours for Gujarat.")

    _label("Performance ratio (%)")
    params["performance_ratio"] = st.slider(
        "Performance ratio (%)",
        60,
        100,
        80,
        step=1,
        label_visibility="collapsed",
    )
    _desc("Overall system efficiency after wiring, inverter, temperature, and soiling losses.")

    return params


def render_assumptions() -> None:
    st.subheader("Section A: Household and load profile")
    st.markdown(
        f"""
The household is fixed at **{HOUSEHOLD_DESCRIPTION}** with **{FIXED_ANNUAL_CONSUMPTION_KWH:,.0f} kWh/yr**
and a peak-to-solar-hour ratio of **{FIXED_PEAK_SOLAR_RATIO:.1f}×**. These are not editable in the UI.

The model uses **two** representative daily load shapes:

- **Winter ({', '.join(WINTER_MONTH_NAMES)})** — morning and evening peaks at the same kW level (water heater in morning); uniform overnight load.
- **Summer ({', '.join(SUMMER_MONTH_NAMES)})** — evening peak only; all non-solar/non-peak hours at uniform overnight load.

Daytime and peak load levels are solved so the calendar-weighted annual total matches 5,500 kWh.
        """
    )

    st.subheader("Section B: System and costs")
    st.markdown(
        """
Solar size is fixed at 3.27 kWp from six panels of 545 W each.
Battery size is fixed at 5 kWh nameplate.
Solar and battery installed costs are entered per kWp and per kWh.
Annual operations and maintenance is a percentage of upfront system cost.
Scenario 1 includes solar cost only. Scenarios 2 and 3 include solar and battery cost.
        """
    )

    st.subheader("Section C: Tariffs and time of day")
    st.markdown(
        """
A flat base grid tariff applies in scenarios without time of day pricing.
Peak hours are 6 to 9am and 5 to 9pm and carry a surcharge on the base rate.
Off peak hours are 9am to 5pm and receive a rebate on the base rate.
All other hours pay the base tariff.
Excess solar exports earn the net billing export rate.
Grid tariffs grow each year at the escalation rate chosen.
        """
    )

    st.subheader("Section D: Financial logic")
    st.markdown(
        """
Upfront capital cost is paid in year zero.
Each year the model compares grid bills with and without solar and battery.
Net annual savings equal baseline bill minus new bill minus operations and maintenance.
Cash flows are discounted at the household discount rate to compute net present value.
Internal rate of return is the discount rate that sets net present value to zero.
Simple payback is the first year cumulative savings turn positive.
        """
    )

    st.subheader("Section E: Solar, battery, and dispatch")
    st.markdown(
        """
Solar generation follows a bell curve between 9am and 5pm using peak sun hours and performance ratio.
Each hour, solar serves load first, then charges the battery from surplus, then exports the remainder.
Battery charge rate is min of solar surplus, battery charge power limit, and empty space in battery.
The battery charges only from solar, never from the grid.
Battery reserve is enforced from DoD. Battery cannot discharge below that floor.
Scenario 2 discharges battery to serve household load in any non solar hour.
Scenario 3 uses same battery discharge rule as scenario 2, with ToD prices applied.
Battery usable energy equals nameplate capacity times depth of discharge, reduced by degradation.
Cycle life sets how many full equivalent cycles reduce capacity from 100% to 80%, then fading continues.
Round trip efficiency is split symmetrically across charge and discharge so both stored and delivered energy include losses.
        """
    )

    st.subheader("Scenarios")
    st.markdown(
        """
Scenario 1 is solar only with net billing export and a flat tariff.
Scenario 2 adds a battery, flat tariff, and maximised self consumption.
Scenario 3 adds time of day pricing on top of scenario 2.
        """
    )

    st.subheader("Limitations")
    st.markdown(
        """
Load profiles are synthetic and deterministic, not metered data.
Backup value during outages is not modelled.
Subsidies such as PM Surya Ghar are not applied.
Export compensation assumptions can vary by regulation and utility policy.
        """
    )


def render_results(params: dict) -> None:
    all_results = {sid: simulate_scenario(params, sid) for sid in SCENARIOS}

    st.markdown("### Scenario comparison")
    cols = st.columns(3)
    for col, (sid, name) in zip(cols, SCENARIOS.items()):
        res = all_results[sid]
        with col:
            st.markdown(f"**{sid}: {name}**")
            st.caption(SCENARIO_DESCRIPTIONS[sid])
            st.metric("Total CAPEX", _fmt_inr(res["capex"]))
            st.metric("IRR", _fmt_pct(res["irr"]))
            payback_text = f"{res['payback']} yrs" if res["payback"] is not None else "N/A"
            st.metric("Simple payback", payback_text)
            st.metric("Lifetime bill savings", _fmt_inr(res["lifetime_savings"]))

    annual_solar_gen = (
        params["solar_kwp"] * params["psh"] * params["performance_ratio"] / 100 * 365
    )
    annual_consumption = params["annual_consumption"]
    solar_coverage_ratio = (
        (annual_solar_gen / annual_consumption) * 100 if annual_consumption > 0 else 0.0
    )
    st.info(
        "System sizing sanity check: "
        f"Modelled annual solar generation = **{annual_solar_gen:,.0f} kWh** | "
        f"Household annual consumption = **{annual_consumption:,.0f} kWh** | "
        f"Solar coverage ratio = **{solar_coverage_ratio:.1f}%**"
    )

    effective_peak_tariff = params["base_tariff"] * (1 + params["tod_surcharge"] / 100)
    effective_offpeak_tariff = params["base_tariff"] * (1 - params["tod_rebate"] / 100)
    tariff_spread = effective_peak_tariff - effective_offpeak_tariff
    s3_minus_s2_year1 = (
        all_results["S3"]["annual_savings"][0] - all_results["S2"]["annual_savings"][0]
    )
    with st.expander("Debug: ToD tariff and S3 vs S2 check"):
        st.markdown(
            f"1. Effective peak tariff (S3) = **₹{effective_peak_tariff:.2f}/kWh**\n\n"
            f"2. Effective off-peak tariff (S3) = **₹{effective_offpeak_tariff:.2f}/kWh**\n\n"
            f"3. Tariff spread (peak - off-peak) = **₹{tariff_spread:.2f}/kWh**\n\n"
            f"4. Year 1 annual savings delta (S3 - S2) = **₹{s3_minus_s2_year1:,.2f}**"
        )

    years = list(range(1, params["project_lifetime"] + 1))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    st.markdown("### Annual cash flows over project life")
    fig_cf = go.Figure()
    for i, (sid, name) in enumerate(SCENARIOS.items()):
        fig_cf.add_trace(
            go.Bar(
                x=years,
                y=all_results[sid]["annual_savings"],
                name=f"{sid}: {name}",
                marker_color=palette[i],
                opacity=0.65,
            )
        )
        fig_cf.add_trace(
            go.Scatter(
                x=years,
                y=all_results[sid]["annual_savings"],
                name=f"{sid} trend",
                mode="lines",
                line=dict(color=palette[i], width=2),
                showlegend=False,
            )
        )
    fig_cf.update_layout(
        barmode="group",
        xaxis_title="Year",
        yaxis_title="Net annual savings (₹)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        **PLOTLY_LIGHT_LAYOUT,
    )
    st.plotly_chart(fig_cf, use_container_width=True)

    st.markdown("### Cumulative cash position")
    fig_cum = go.Figure()
    for i, (sid, name) in enumerate(SCENARIOS.items()):
        cum = all_results[sid]["cumulative"]
        fig_cum.add_trace(
            go.Scatter(
                x=list(range(len(cum))),
                y=cum,
                name=f"{sid}: {name}",
                mode="lines",
                line=dict(color=palette[i], width=2.5),
            )
        )
        for j, val in enumerate(cum):
            if val >= 0:
                fig_cum.add_annotation(
                    x=j,
                    y=val,
                    text=f"{sid} break-even",
                    showarrow=True,
                    arrowhead=2,
                    font=dict(size=11),
                )
                break

    max_capex = max(r["capex"] for r in all_results.values())
    fig_cum.add_hline(
        y=-max_capex,
        line_dash="dash",
        line_color="gray",
        annotation_text="Initial CAPEX (reference)",
    )
    fig_cum.add_hline(y=0, line_color="black", line_width=1)
    fig_cum.update_layout(
        xaxis_title="Year",
        yaxis_title="Cumulative net cash flow (₹)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        **PLOTLY_LIGHT_LAYOUT,
    )
    st.plotly_chart(fig_cum, use_container_width=True)

    st.markdown("### Tornado chart (Scenario 3 base case)")
    tornado_results, base_irr, param_ranges = run_tornado(params, "S3")
    if base_irr is not None:
        st.caption(f"Base case IRR (S3): {base_irr:.1f}%")

    labels: list[str] = []
    low_deltas: list[float] = []
    high_deltas: list[float] = []
    swings: list[float] = []

    for label, vals in tornado_results.items():
        pess = vals.get("pessimistic")
        opt = vals.get("optimistic")
        if (
            base_irr is None
            or pess is None
            or opt is None
            or np.isnan(pess)
            or np.isnan(opt)
        ):
            continue
        low_delta = pess - base_irr
        high_delta = opt - base_irr
        r = param_ranges.get(label, {})
        display_label = (
            f"{label} ({r.get('pessimistic', 0):g}, {r.get('base', 0):g}, {r.get('optimistic', 0):g})"
        )
        labels.append(display_label)
        low_deltas.append(low_delta)
        high_deltas.append(high_delta)
        swings.append(abs(high_delta - low_delta))

    order = np.argsort(swings)[::-1]
    labels = [labels[i] for i in order]
    low_deltas = [low_deltas[i] for i in order]
    high_deltas = [high_deltas[i] for i in order]

    fig_tornado = go.Figure()
    if labels:
        fig_tornado.add_trace(
            go.Bar(
                y=labels,
                x=[high - low for low, high in zip(low_deltas, high_deltas)],
                base=low_deltas,
                customdata=np.column_stack([low_deltas, high_deltas]),
                orientation="h",
                marker_color="#5b8ff9",
                name="IRR swing",
                hovertemplate=(
                    "Parameter: %{y}<br>"
                    "Pessimistic delta: %{customdata[0]:+.2f} pp<br>"
                    "Optimistic delta: %{customdata[1]:+.2f} pp<br>"
                    "<extra></extra>"
                ),
            )
        )
    fig_tornado.add_vline(x=0, line_dash="dash", line_color="black", annotation_text="Base IRR")
    fig_tornado.update_layout(
        barmode="overlay",
        xaxis_title="IRR delta from base (percentage points)",
        height=500,
        showlegend=False,
        **PLOTLY_LIGHT_LAYOUT,
    )
    st.plotly_chart(fig_tornado, use_container_width=True)

    st.markdown("### Battery degradation curve")
    s3_capacity = all_results["S3"]["battery_capacity_by_year"]
    threshold = params["battery_kwh"] * params["dod"] / 100 * 0.80
    fig_deg = go.Figure()
    fig_deg.add_trace(
        go.Scatter(
            x=years,
            y=s3_capacity,
            mode="lines",
            name="Effective capacity (S3)",
            line=dict(color="#1f77b4", width=3),
        )
    )
    fig_deg.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text="80% capacity threshold",
    )
    fig_deg.update_layout(
        xaxis_title="Year",
        yaxis_title="Effective battery capacity (kWh)",
        height=400,
        **PLOTLY_LIGHT_LAYOUT,
    )
    st.plotly_chart(fig_deg, use_container_width=True)

    st.markdown("### Monthly savings breakdown (Year 1, Scenario 3)")
    monthly = all_results["S3"].get("monthly_breakdown")
    if monthly:
        month_names = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        fig_monthly = go.Figure()
        fig_monthly.add_trace(
            go.Bar(
                name="Grid import savings (solar)",
                x=month_names,
                y=[monthly[m]["solar"] for m in range(12)],
                marker_color="#1f77b4",
            )
        )
        fig_monthly.add_trace(
            go.Bar(
                name="Grid import savings (battery)",
                x=month_names,
                y=[monthly[m]["battery"] for m in range(12)],
                marker_color="#ff7f0e",
            )
        )
        fig_monthly.add_trace(
            go.Bar(
                name="ToD arbitrage savings",
                x=month_names,
                y=[monthly[m]["tod"] for m in range(12)],
                marker_color="#2ca02c",
            )
        )
        fig_monthly.update_layout(
            barmode="stack",
            xaxis_title="Month",
            yaxis_title="Savings (₹)",
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            **PLOTLY_LIGHT_LAYOUT,
        )
        st.plotly_chart(fig_monthly, use_container_width=True)


def default_params() -> dict:
    params = fixed_load_profile_params()
    params.update(
        {
            "solar_kwp": SOLAR_KWP,
            "battery_kwh": BATTERY_KWH,
            "solar_cost": 57000,
            "battery_cost": 39700,
            "om_rate": 1.0,
            "base_tariff": 7.9,
            "tod_surcharge": 20,
            "tod_rebate": 20,
            "net_billing_rate": 2.0,
            "tariff_escalation": 4.0,
            "discount_rate": 10.0,
            "project_lifetime": 25,
            "dod": 80,
            "rte": 95,
            "cycle_life": 4000,
            "psh": 5.5,
            "performance_ratio": 80,
        }
    )
    return params


def main() -> None:
    st.title("☀️ Solar + BESS Unit Economics")
    st.markdown(
        "Rooftop solar and battery storage economics for an upper-end urban household in Gujarat."
    )

    tab_results, tab_inputs, tab_assumptions = st.tabs(
        ["📊 Results", "⚙️ Inputs", "📋 Assumptions"]
    )

    params = default_params()
    with tab_inputs:
        params = render_inputs()

    with tab_assumptions:
        render_assumptions()

    with tab_results:
        render_results(params)


if __name__ == "__main__":
    main()
