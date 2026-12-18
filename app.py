import io
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

try:
    from groq import Groq
except Exception:
    Groq = None


st.set_page_config(
    page_title="Solar PV Estimator",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTHLY_WEIGHTS = np.array(
    [0.068, 0.074, 0.088, 0.096, 0.106, 0.104, 0.096, 0.090, 0.085, 0.078, 0.063, 0.054]
)
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CURRENCY_CONFIG = {
    "PKR": {
        "symbol": "PKR ",
        "import_tariff": 52.0,
        "export_tariff": 22.0,
        "panel_per_w": 55.0,
        "inverter_per_kw": 95000.0,
        "battery_per_kwh_lifepo4": 95000.0,
        "battery_per_kwh_tubular": 55000.0,
        "structure_per_panel": 14000.0,
        "protection_base": 185000.0,
        "earthing_per_pit": 48000.0,
        "labor_per_kw": 26000.0,
    },
    "USD": {
        "symbol": "$",
        "import_tariff": 0.19,
        "export_tariff": 0.08,
        "panel_per_w": 0.34,
        "inverter_per_kw": 420.0,
        "battery_per_kwh_lifepo4": 360.0,
        "battery_per_kwh_tubular": 210.0,
        "structure_per_panel": 75.0,
        "protection_base": 950.0,
        "earthing_per_pit": 240.0,
        "labor_per_kw": 160.0,
    },
}


def get_secret_or_env(name: str) -> str:
    try:
        if name in st.secrets and st.secrets[name]:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.getenv(name, "").strip()


@dataclass
class SolarInputs:
    city: str
    latitude: float
    longitude: float
    monthly_kwh: float
    psh: float
    performance_ratio: float
    system_type: str
    panel_watts: float
    panel_area_m2: float
    roof_area_m2: float
    tilt_deg: float
    azimuth_deg: float
    battery_hours: float
    battery_type: str
    battery_dod: float
    system_voltage: int
    currency: str
    import_tariff: float
    export_tariff: float
    shading_loss_pct: float
    obstacle_height_m: float
    obstacle_distance_m: float
    string_length_m: float
    dc_oversize: float


def recommend_dc_cable_mm2(current_a: float, length_m: float, voltage_v: float) -> Dict[str, Any]:
    candidates = [4.0, 6.0, 10.0, 16.0]
    rho_cu = 0.0175  # ohm * mm^2 / m
    chosen = candidates[-1]
    drop_pct = 99.0
    for size in candidates:
        v_drop = (2.0 * length_m * current_a * rho_cu) / size
        pct = (v_drop / max(voltage_v, 1.0)) * 100.0
        chosen = size
        drop_pct = pct
        if pct <= 2.0:
            break
    return {
        "size_mm2": chosen,
        "voltage_drop_pct": round(drop_pct, 2),
        "within_2pct": drop_pct <= 2.0,
        "length_m": length_m,
    }


def calculate_solar_estimate(inp: SolarInputs) -> Dict[str, Any]:
    cfg = CURRENCY_CONFIG[inp.currency]
    effective_pr = max(0.35, inp.performance_ratio * (1.0 - inp.shading_loss_pct / 100.0))

    daily_load_kwh = inp.monthly_kwh / 30.0
    required_dc_kw = daily_load_kwh / max(inp.psh * effective_pr, 0.1)

    panel_kw = inp.panel_watts / 1000.0
    panel_count = max(1, math.ceil(required_dc_kw / panel_kw))
    actual_dc_kw = panel_count * panel_kw

    inverter_kw = max(1.0, round((actual_dc_kw / max(inp.dc_oversize, 0.7)) * 2.0) / 2.0)
    if inp.system_type == "On-Grid":
        inverter_kw = max(3.0, inverter_kw)

    panels_per_string = min(panel_count, max(6, min(16, math.ceil(panel_count / max(1, round(actual_dc_kw / 6.0))))))
    parallel_strings = max(1, math.ceil(panel_count / panels_per_string))

    # Battery sizing
    if inp.system_type == "On-Grid":
        battery_kwh = 0.0
        battery_ah = 0.0
        battery_units = 0
    else:
        backup_share = 0.65 if inp.system_type == "Hybrid" else 1.0
        backup_kwh_need = (daily_load_kwh * (inp.battery_hours / 24.0)) * backup_share
        battery_kwh = round(backup_kwh_need / max(inp.battery_dod, 0.3), 1)
        battery_ah = (battery_kwh * 1000.0) / max(inp.system_voltage, 12)
        unit_kwh = 5.12 if inp.battery_type == "LiFePO4" else 2.4
        battery_units = max(1, math.ceil(battery_kwh / unit_kwh))

    # Monthly generation vs load & net metering
    annual_gen_kwh = actual_dc_kw * inp.psh * 365.0 * effective_pr
    monthly_weights_norm = MONTHLY_WEIGHTS / MONTHLY_WEIGHTS.sum()
    monthly_gen = annual_gen_kwh * monthly_weights_norm
    monthly_load = np.full(12, inp.monthly_kwh)

    if inp.system_type == "On-Grid":
        self_consumed = np.minimum(monthly_gen * 0.45, monthly_load)
        exported = np.maximum(0.0, monthly_gen - self_consumed)
        imported = np.maximum(0.0, monthly_load - self_consumed)
    elif inp.system_type == "Hybrid":
        self_consumed = np.minimum(monthly_gen * 0.72, monthly_load)
        exported = np.maximum(0.0, monthly_gen - self_consumed)
        imported = np.maximum(0.0, monthly_load - self_consumed)
    else:
        self_consumed = np.minimum(monthly_gen, monthly_load)
        exported = np.zeros(12)
        imported = np.maximum(0.0, monthly_load - self_consumed)

    annual_bill_before = inp.monthly_kwh * 12.0 * inp.import_tariff
    annual_bill_after = float(np.sum(imported) * inp.import_tariff - np.sum(exported) * inp.export_tariff)
    annual_savings = max(0.0, annual_bill_before - annual_bill_after)

    # Hourly curve (representative clear day)
    hours = np.arange(0, 24)
    profile = np.exp(-0.5 * ((hours - 12.5) / 2.9) ** 2)
    profile[hours < 5] = 0.0
    profile[hours > 20] = 0.0
    daily_gen_kwh = annual_gen_kwh / 365.0
    hourly_kw = (profile / max(profile.sum(), 1e-6)) * daily_gen_kwh

    # DC cabling
    string_current_a = round((inp.panel_watts / 41.5) * parallel_strings, 1)
    string_voltage_v = round(panels_per_string * 41.5, 1)
    cable_info = recommend_dc_cable_mm2(string_current_a, inp.string_length_m, string_voltage_v)

    # Earthing
    earthing_pits = 3 if inp.system_type != "Off-Grid" else 2
    if actual_dc_kw >= 15:
        earthing_pits += 1
    earth_cable_mm2 = 16 if actual_dc_kw < 15 else 25

    # Cost breakdown
    panels_cost = panel_count * inp.panel_watts * cfg["panel_per_w"]
    inverter_cost = inverter_kw * cfg["inverter_per_kw"]
    battery_rate = cfg["battery_per_kwh_lifepo4"] if inp.battery_type == "LiFePO4" else cfg["battery_per_kwh_tubular"]
    battery_cost = battery_kwh * battery_rate
    structure_cost = panel_count * cfg["structure_per_panel"]
    protection_cost = cfg["protection_base"] * (1.0 + max(0.0, actual_dc_kw - 5.0) * 0.06)
    earthing_cost = earthing_pits * cfg["earthing_per_pit"]
    cable_cost = (inp.string_length_m * 2.0 * (cable_info["size_mm2"] / 6.0)) * (cfg["panel_per_w"] * 12.0)
    labor_cost = actual_dc_kw * cfg["labor_per_kw"]

    total_capex = (
        panels_cost + inverter_cost + battery_cost + structure_cost
        + protection_cost + earthing_cost + cable_cost + labor_cost
    )

    payback_years = total_capex / annual_savings if annual_savings > 0 else 99.0
    cum_25yr_savings = annual_savings * 25.0
    roi_25yr_pct = ((cum_25yr_savings - total_capex) / max(total_capex, 1.0)) * 100.0
    co2_tons_yr = (annual_gen_kwh * 0.00058)

    roof_required_m2 = panel_count * inp.panel_area_m2 * 1.25
    shading_ratio = inp.obstacle_height_m / max(inp.obstacle_distance_m, 0.5)
    obstruction_elev_deg = math.degrees(math.atan(shading_ratio))

    boq_rows = [
        {"Category": "Solar Panels", "Item": f"{int(inp.panel_watts)}W N-Type Bifacial PV Module", "Qty": panel_count, "Unit": "pcs", "Est_Cost": round(panels_cost, 0)},
        {"Category": "Inverter", "Item": f"{inverter_kw:.1f} kW {inp.system_type} Inverter", "Qty": 1, "Unit": "unit", "Est_Cost": round(inverter_cost, 0)},
        {"Category": "Battery Backup", "Item": f"{inp.battery_type} Bank ({battery_kwh:.1f} kWh / {inp.system_voltage}V)", "Qty": battery_units, "Unit": "pack(s)", "Est_Cost": round(battery_cost, 0)},
        {"Category": "Mounting Structure", "Item": "Hot-dip galvanized rails, L-feet, mid/end clamps & bolts", "Qty": panel_count, "Unit": "panel-set", "Est_Cost": round(structure_cost, 0)},
        {"Category": "DC Cabling", "Item": f"{cable_info['size_mm2']:.0f} mm² UV Solar DC Cable + MC4 connectors", "Qty": int(inp.string_length_m * 2), "Unit": "m", "Est_Cost": round(cable_cost, 0)},
        {"Category": "Earthing System", "Item": f"Copper-bonded rods/pits, {earth_cable_mm2} mm² earth wire & backfill", "Qty": earthing_pits, "Unit": "pits", "Est_Cost": round(earthing_cost, 0)},
        {"Category": "Protection & Dist.", "Item": "DC Combiner, Type-2 SPD, MCB/MCCB, ATS & Net-Metering DB", "Qty": 1, "Unit": "set", "Est_Cost": round(protection_cost, 0)},
        {"Category": "Labor & Testing", "Item": "Installation, rigging, commissioning & net-metering paperwork", "Qty": round(actual_dc_kw, 1), "Unit": "kWp", "Est_Cost": round(labor_cost, 0)},
    ]

    protection_rows = [
        {"Component": "DC Combiner & Fuse Box", "Spec": f"{parallel_strings} strings, 1000V DC gPV fuses", "Purpose": "Isolates strings & prevents reverse current"},
        {"Component": "DC SPD (Type 2)", "Spec": "1000V DC, 40kA discharge rating", "Purpose": "Clamps switching & induced surges on PV strings"},
        {"Component": "AC Breaker (MCB / MCCB)", "Spec": f"Sized for {inverter_kw:.1f} kW AC output", "Purpose": "Overload & short-circuit protection"},
        {"Component": "AC SPD & Changeover/ATS", "Spec": "230/400V AC SPD + automatic transfer", "Purpose": "Grid/generator/inverter transfer safety"},
        {"Component": "Lightning Arrestor (ESE/Franklin)", "Spec": "Roof-mounted mast bonded to LA earth pit", "Purpose": "Direct strike interception"},
        {"Component": "Bi-Directional Net Meter", "Spec": "Import/Export AMI meter (where permitted)", "Purpose": "Tracks grid draw & surplus export credits"},
    ]

    return {
        "panel_count": panel_count,
        "actual_dc_kw": round(actual_dc_kw, 2),
        "inverter_kw": inverter_kw,
        "strings": f"{parallel_strings}P × {panels_per_string}S",
        "battery_kwh": battery_kwh,
        "battery_ah": round(battery_ah, 0),
        "battery_units": battery_units,
        "daily_gen_kwh": round(daily_gen_kwh, 2),
        "annual_gen_kwh": round(annual_gen_kwh, 0),
        "monthly_df": pd.DataFrame({
            "Month": MONTH_NAMES,
            "Generation_kWh": np.round(monthly_gen, 1),
            "Consumption_kWh": np.round(monthly_load, 1),
            "Export_kWh": np.round(exported, 1),
            "Import_kWh": np.round(imported, 1),
        }),
        "hourly_df": pd.DataFrame({"Hour": hours, "Generation_kW": np.round(hourly_kw, 2)}),
        "cable_info": cable_info,
        "string_current_a": string_current_a,
        "string_voltage_v": string_voltage_v,
        "earthing_pits": earthing_pits,
        "earth_cable_mm2": earth_cable_mm2,
        "total_capex": round(total_capex, 0),
        "annual_savings": round(annual_savings, 0),
        "annual_export_kwh": round(float(np.sum(exported)), 0),
        "annual_import_kwh": round(float(np.sum(imported)), 0),
        "payback_years": round(payback_years, 1),
        "roi_25yr_pct": round(roi_25yr_pct, 1),
        "co2_tons_yr": round(co2_tons_yr, 2),
        "roof_required_m2": round(roof_required_m2, 1),
        "roof_fits": roof_required_m2 <= inp.roof_area_m2,
        "obstruction_elev_deg": round(obstruction_elev_deg, 1),
        "effective_pr": round(effective_pr * 100.0, 1),
        "boq_df": pd.DataFrame(boq_rows),
        "protection_df": pd.DataFrame(protection_rows),
    }


def build_sunpath_figure(latitude: float, obstruction_elev_deg: float, shading_loss_pct: float) -> go.Figure:
    azimuths = np.linspace(0, 360, 181)
    lat_rad = math.radians(latitude)

    def solar_curve(decl_deg: float) -> np.ndarray:
        decl = math.radians(decl_deg)
        alt_list = []
        for az in azimuths:
            ha = math.radians(az - 180.0)
            sin_alt = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(ha)
            alt = max(0.0, math.degrees(math.asin(max(-1.0, min(1.0, sin_alt)))))
            alt_list.append(alt)
        return np.array(alt_list)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=solar_curve(23.44), theta=azimuths, mode="lines", name="Summer Solstice"))
    fig.add_trace(go.Scatterpolar(r=solar_curve(0.0), theta=azimuths, mode="lines", name="Equinox"))
    fig.add_trace(go.Scatterpolar(r=solar_curve(-23.44), theta=azimuths, mode="lines", name="Winter Solstice"))

    shade_ring = np.full_like(azimuths, min(85.0, obstruction_elev_deg + shading_loss_pct * 0.4))
    fig.add_trace(
        go.Scatterpolar(
            r=shade_ring,
            theta=azimuths,
            mode="lines",
            fill="toself",
            name="Approx. Shade/Horizon Mask",
            line=dict(dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Sunpath & Sunshade Polar Diagram (Lat {latitude:.2f}°)",
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90),
            radialaxis=dict(range=[0, 90], angle=90, title="Altitude (°)"),
        ),
        height=440,
    )
    return fig


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def extract_bill_with_gemini(image_bytes: bytes, mime_type: str, api_key: str) -> Dict[str, Any]:
    if not api_key or genai is None or genai_types is None:
        return {"error": "Gemini SDK or GEMINI_API_KEY not available."}
    client = genai.Client(api_key=api_key)
    prompt = (
        "Extract utility bill fields as strict JSON with keys: "
        "monthly_kwh (number or null), import_tariff (number or null), billing_period_days (number or null)."
    )
    resp = client.models.generate_content(
        model="openai/gpt-oss-120b",
        contents=[
            genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    parsed = parse_json_object(resp.text or "")
    return parsed or {"raw_text": resp.text or ""}


def generate_proposal_narrative(provider: str, inp: SolarInputs, calc: Dict[str, Any]) -> str:
    sym = CURRENCY_CONFIG[inp.currency]["symbol"]
    summary_prompt = (
        f"Write a concise, client-ready Solar PV proposal summary for {inp.city} ({inp.system_type}). "
        f"System: {calc['actual_dc_kw']} kWp ({calc['panel_count']} panels), {calc['inverter_kw']} kW inverter, "
        f"battery: {calc['battery_kwh']} kWh, est. CAPEX: {sym}{calc['total_capex']:,.0f}, "
        f"payback: {calc['payback_years']} years, 25-yr ROI: {calc['roi_25yr_pct']}%, "
        f"annual export: {calc['annual_export_kwh']:,.0f} kWh, DC cable: {calc['cable_info']['size_mm2']} mm² "
        f"(drop {calc['cable_info']['voltage_drop_pct']}%), earthing: {calc['earthing_pits']} pits. "
        "Include 3 practical commissioning & shading caveats."
    )

    if provider == "Groq":
        key = get_secret_or_env("GROQ_API_KEY")
        if key and Groq is not None:
            client = Groq(api_key=key)
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": summary_prompt}],
                temperature=0.3,
            )
            return completion.choices[0].message.content or ""

    if provider == "Gemini":
        key = get_secret_or_env("GEMINI_API_KEY")
        if key and genai is not None:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=summary_prompt)
            return resp.text or ""

    return (
        f"**Proposal Summary ({inp.city} — {inp.system_type})**\n"
        f"- **Sizing:** {calc['actual_dc_kw']} kWp across {calc['panel_count']} panels ({calc['strings']}), "
        f"{calc['inverter_kw']} kW inverter, {calc['battery_kwh']} kWh battery bank.\n"
        f"- **Economics:** Est. CAPEX {sym}{calc['total_capex']:,.0f}, simple payback ~{calc['payback_years']} yrs, "
        f"25-yr ROI ~{calc['roi_25yr_pct']}%.\n"
        f"- **Electrical & Safety:** {calc['cable_info']['size_mm2']} mm² DC cable ({calc['cable_info']['voltage_drop_pct']}% drop), "
        f"{calc['earthing_pits']} earthing pits, Type-2 DC/AC SPDs, and net-metering readiness."
    )


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("☀️ Solar PV Controls")
    currency = st.selectbox("Currency", ["PKR", "USD"], index=0)
    cfg = CURRENCY_CONFIG[currency]

    city = st.text_input("City / Site", value="Peshawar")
    c_lat, c_lon = st.columns(2)
    latitude = c_lat.number_input("Latitude", value=34.0151, format="%.4f")
    longitude = c_lon.number_input("Longitude", value=71.5249, format="%.4f")

    system_type = st.selectbox("System Type", ["Hybrid", "On-Grid", "Off-Grid"], index=0)
    monthly_kwh = st.number_input("Monthly Load (kWh)", min_value=100.0, max_value=20000.0, value=950.0, step=50.0)
    psh = st.slider("Peak Sun Hours (PSH)", 3.0, 7.5, 5.2, 0.1)
    pr = st.slider("Performance Ratio (PR)", 0.65, 0.90, 0.80, 0.01)

    st.subheader("Panels & Roof")
    panel_watts = st.selectbox("Panel Wattage (W)", [550.0, 585.0, 610.0, 650.0], index=1)
    panel_area_m2 = st.number_input("Panel Area (m²)", min_value=1.5, max_value=4.0, value=2.58, step=0.05)
    roof_area_m2 = st.number_input("Available Roof Area (m²)", min_value=10.0, max_value=2000.0, value=140.0, step=5.0)
    tilt_deg = st.slider("Tilt Angle (°)", 0, 45, 25)
    azimuth_deg = st.slider("Azimuth (180° = South)", 90, 270, 180)
    dc_oversize = st.slider("DC/AC Ratio", 0.9, 1.35, 1.15, 0.05)

    st.subheader("Battery & Cabling")
    battery_hours = st.slider("Battery Backup Target (hrs)", 0.0, 24.0, 4.0, 1.0)
    battery_type = st.selectbox("Battery Chemistry", ["LiFePO4", "Tubular"], index=0)
    battery_dod = st.slider("Depth of Discharge (DoD)", 0.4, 0.9, 0.8, 0.05)
    system_voltage = st.selectbox("Battery Bus Voltage (V)", [24, 48], index=1)
    string_length_m = st.number_input("One-Way DC String Cable (m)", min_value=5.0, max_value=200.0, value=35.0, step=5.0)

    st.subheader("Sunshade & Tariffs")
    shading_loss_pct = st.slider("Shading Loss (%)", 0.0, 40.0, 5.0, 1.0)
    obstacle_height_m = st.number_input("Nearby Obstruction Height (m)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
    obstacle_distance_m = st.number_input("Distance to Obstruction (m)", min_value=1.0, max_value=100.0, value=12.0, step=1.0)
    import_tariff = st.number_input(f"Import Tariff ({currency}/kWh)", value=cfg["import_tariff"], step=0.5)
    export_tariff = st.number_input(f"Export/Net-Meter Rate ({currency}/kWh)", value=cfg["export_tariff"], step=0.5)

    st.subheader("AI Provider")
    llm_provider = st.selectbox("Narrative Engine", ["Fallback", "Groq", "Gemini"], index=0)
    st.caption(
        f"GROQ_API_KEY: {'set' if get_secret_or_env('GROQ_API_KEY') else 'missing'} | "
        f"GEMINI_API_KEY: {'set' if get_secret_or_env('GEMINI_API_KEY') else 'missing'}"
    )

inputs = SolarInputs(
    city=city,
    latitude=latitude,
    longitude=longitude,
    monthly_kwh=monthly_kwh,
    psh=psh,
    performance_ratio=pr,
    system_type=system_type,
    panel_watts=panel_watts,
    panel_area_m2=panel_area_m2,
    roof_area_m2=roof_area_m2,
    tilt_deg=tilt_deg,
    azimuth_deg=azimuth_deg,
    battery_hours=battery_hours,
    battery_type=battery_type,
    battery_dod=battery_dod,
    system_voltage=system_voltage,
    currency=currency,
    import_tariff=import_tariff,
    export_tariff=export_tariff,
    shading_loss_pct=shading_loss_pct,
    obstacle_height_m=obstacle_height_m,
    obstacle_distance_m=obstacle_distance_m,
    string_length_m=string_length_m,
    dc_oversize=dc_oversize,
)
calc = calculate_solar_estimate(inputs)
sym = cfg["symbol"]

st.title("☀️ Solar PV Estimator")
st.caption(f"Deterministic sizing, BOQ, cabling, earthing, net-metering & sunshade analysis for **{city}**.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dashboard & Sizing",
    "Graphs & Sunshades",
    "BOQ, Cabling & Protection",
    "AI Proposal & Bill Scanner",
    "Export",
])

with tab1:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Solar Panels", f"{calc['panel_count']} pcs", f"{calc['actual_dc_kw']} kWp")
    k2.metric("Inverter", f"{calc['inverter_kw']} kW", calc["strings"])
    k3.metric("Battery Bank", f"{calc['battery_kwh']} kWh", f"{calc['battery_units']} pack(s)")
    k4.metric("Est. CAPEX", f"{sym}{calc['total_capex']:,.0f}", f"Eff. PR {calc['effective_pr']}%")
    k5.metric("Payback", f"{calc['payback_years']} yrs", f"CO₂ {calc['co2_tons_yr']} t/yr")
    k6.metric("25-Yr ROI", f"{calc['roi_25yr_pct']}%", f"Export {calc['annual_export_kwh']:,.0f} kWh")

    if not calc["roof_fits"]:
        st.warning(f"Required roof footprint ({calc['roof_required_m2']} m²) exceeds available area ({roof_area_m2} m²).")

    st.info(
        f"System Flow: PV Array ({calc['actual_dc_kw']} kWp) → DC Combiner & Type-2 SPD → "
        f"{calc['inverter_kw']} kW {system_type} Inverter → Battery/DB Box → Bi-Directional Net Meter → Grid"
    )

with tab2:
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            build_sunpath_figure(latitude, calc["obstruction_elev_deg"], shading_loss_pct),
            use_container_width=True,
        )
    with c_right:
        fig_hr = go.Figure()
        fig_hr.add_trace(go.Scatter(x=calc["hourly_df"]["Hour"], y=calc["hourly_df"]["Generation_kW"], mode="lines+markers", name="kW"))
        fig_hr.update_layout(title="Representative Daily Generation Curve", xaxis_title="Hour", yaxis_title="kW", height=440)
        st.plotly_chart(fig_hr, use_container_width=True)

    mdf = calc["monthly_df"]
    fig_m = go.Figure()
    fig_m.add_trace(go.Bar(x))
