"""
dashboard.py  —  TexMin Coal Mine Management Dashboard
Professional demo version.

Run:  python -m streamlit run dashboard.py
"""

import os, sys, time, logging
from datetime import datetime

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TexMin — Coal Mine AI Dashboard",
    page_icon="⛏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stMetricValue"]  { font-size: 1.6rem !important; font-weight: 700; }
  [data-testid="stMetricLabel"]  { font-size: 0.78rem !important; color: #888; }
  .critical-card  { background:#fff0f0; border-left:5px solid #e74c3c; padding:12px; border-radius:6px; margin:4px 0; }
  .warning-card   { background:#fffbeb; border-left:5px solid #f39c12; padding:12px; border-radius:6px; margin:4px 0; }
  .normal-card    { background:#f0fff4; border-left:5px solid #27ae60; padding:12px; border-radius:6px; margin:4px 0; }
  .metric-row     { display:flex; gap:8px; flex-wrap:wrap; }
  .section-header { font-size:1.1rem; font-weight:700; color:#2c3e50; margin:8px 0 4px 0; }
  div[data-testid="stHorizontalBlock"] > div { min-width:0; }
</style>
""", unsafe_allow_html=True)

from config.coal_mine_config import EQUIPMENT_REGISTRY, SAFETY_ZONES, COST_PARAMETERS
from data.coal_mine_simulator import LiveCoalMineSimulator, generate_all_historical_data
from models.coal_mine_models import CoalMineModelManager
from demo.roi_calculator import calculate_annual_savings, format_inr

DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")


# ── Initialise session state ──────────────────────────────────────────────────
def _init_state():
    if "ready" not in st.session_state:
        st.session_state.ready        = False
        st.session_state.simulator    = None
        st.session_state.models       = None
        st.session_state.live_data    = None
        st.session_state.history      = {"equipment": [], "safety": [], "production": []}
        st.session_state.alerts       = []
        st.session_state.demo_mode    = False
        st.session_state.demo_step    = 0
        st.session_state.auto_refresh = False
        st.session_state.tick         = 0
        st.session_state.df_equipment  = None
        st.session_state.df_safety     = None
        st.session_state.df_production = None

_init_state()


@st.cache_resource(show_spinner=False)
def _build_and_train(cache_key: int):
    """Generate data, train models — cached until cache_key changes."""
    # Generate historical data
    dfs = generate_all_historical_data(DATA_DIR, n_days=60)

    # Train models
    mgr = CoalMineModelManager(MODELS_DIR)
    mgr.train(dfs["equipment"], dfs["safety"], dfs["production"])
    mgr.save_all()

    sim = LiveCoalMineSimulator()
    return mgr, sim, dfs["equipment"], dfs["safety"], dfs["production"]


# ── Boot sequence ─────────────────────────────────────────────────────────────
if not st.session_state.ready:
    with st.spinner("⛏  Initialising TexMin — training AI models on 60 days of coal mine data..."):
        mgr, sim, df_eq, df_sf, df_pr = _build_and_train(0)
        st.session_state.models        = mgr
        st.session_state.simulator     = sim
        st.session_state.df_equipment  = df_eq
        st.session_state.df_safety     = df_sf
        st.session_state.df_production = df_pr
        st.session_state.ready         = True

models    = st.session_state.models
simulator = st.session_state.simulator


# ── Tick live simulator ───────────────────────────────────────────────────────
live = simulator.tick()
st.session_state.live_data = live
st.session_state.tick += 1

# Append to rolling history (keep last 120 ticks ~30 min)
for eq_id, row in live["equipment"].items():
    st.session_state.history["equipment"].append(row)
for zone_id, row in live["safety"].items():
    st.session_state.history["safety"].append(row)
for eq_id, row in live["production"].items():
    st.session_state.history["production"].append(row)

MAX_HIST = 120
for key in st.session_state.history:
    if len(st.session_state.history[key]) > MAX_HIST * len(EQUIPMENT_REGISTRY):
        st.session_state.history[key] = st.session_state.history[key][-MAX_HIST * len(EQUIPMENT_REGISTRY):]


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⛏ TexMin Controls")
    st.caption("Coal Mine AI Management System")
    st.markdown("---")

    view = st.radio("📋 View", [
        "🏠 Overview",
        "🚛 Haul Trucks",
        "⚙️ Crushers",
        "📦 Conveyors",
        "🔩 Drill Rigs",
        "🦺 Safety & Gas",
        "📈 Production",
        "💰 ROI Calculator",
    ], label_visibility="collapsed")

    st.markdown("---")

    demo_on = st.toggle("🎬 Demo Mode (live failure simulation)", value=st.session_state.demo_mode)
    st.session_state.demo_mode = demo_on
    if demo_on:
        st.info("Demo mode: watch a haul truck failure develop in real time.")

    auto = st.toggle("🔄 Auto-refresh (15s)", value=st.session_state.auto_refresh)
    st.session_state.auto_refresh = auto

    if st.button("🔁 Retrain Models", use_container_width=True):
        _build_and_train.clear()
        st.session_state.ready = False
        st.rerun()

    st.markdown("---")
    st.markdown(f"**Tick:** {st.session_state.tick}")
    st.markdown(f"**Time:** {datetime.now().strftime('%H:%M:%S')}")
    st.markdown(f"**Equipment:** {len(EQUIPMENT_REGISTRY)}")
    st.markdown(f"**Zones:** {len(SAFETY_ZONES)}")
    st.markdown("---")
    st.caption("BIT Sindri · Dept. of IT · 2022–26")


# ── Helper: status badge ──────────────────────────────────────────────────────
def _badge(label: str, prob: float, health: float) -> str:
    if "FAILURE" in label or health < 40:
        return f'<div class="critical-card">⚠️ <b>{label}</b> &nbsp; Prob: {prob*100:.1f}% &nbsp; Health: {health:.0f}/100</div>'
    if prob > 0.35 or health < 65:
        return f'<div class="warning-card">⚠️ <b>{label}</b> &nbsp; Prob: {prob*100:.1f}% &nbsp; Health: {health:.0f}/100</div>'
    return f'<div class="normal-card">✅ <b>{label}</b> &nbsp; Risk: {prob*100:.1f}% &nbsp; Health: {health:.0f}/100</div>'


def _health_color(score: float) -> str:
    if score >= 75: return "🟢"
    if score >= 50: return "🟡"
    return "🔴"


# ─────────────────────────────────────────────────────────────────────────────
# OVERVIEW PAGE
# ─────────────────────────────────────────────────────────────────────────────
if "Overview" in view:
    st.title("⛏ TexMin Coal Mine AI Dashboard")
    st.caption(f"Live · {datetime.now().strftime('%A %d %B %Y, %H:%M:%S')} · Simulated Coal Mine, Jharkhand")
    st.markdown("---")

    # ── Fleet Health Summary ───────────────────────────────────────────────
    st.subheader("🏭 Fleet Health — All Equipment")

    cols = st.columns(4)
    critical_count = 0
    warning_count  = 0
    normal_count   = 0
    total_health   = []

    eq_status_rows = []
    for eq_id, eq_info in EQUIPMENT_REGISTRY.items():
        dp = live["equipment"].get(eq_id, {})
        if not dp:
            continue
        label, prob, health = models.predict_equipment(eq_id, dp)
        total_health.append(health)
        if "FAILURE" in label:   critical_count += 1
        elif prob > 0.35:        warning_count  += 1
        else:                    normal_count   += 1
        eq_status_rows.append({"id": eq_id, "name": eq_info["name"], "icon": eq_info["icon"],
                                 "label": label, "prob": prob, "health": health, "type": eq_info["type"]})

    avg_health = np.mean(total_health) if total_health else 0

    cols[0].metric("🟢 Normal",    normal_count)
    cols[1].metric("🟡 Warning",   warning_count)
    cols[2].metric("🔴 Critical",  critical_count)
    cols[3].metric("💚 Avg Health", f"{avg_health:.0f}/100")

    st.markdown("---")

    # ── Equipment Status Grid ──────────────────────────────────────────────
    st.subheader("📋 Equipment Status")
    n_cols = 4
    rows = [eq_status_rows[i:i+n_cols] for i in range(0, len(eq_status_rows), n_cols)]

    for row in rows:
        cols = st.columns(n_cols)
        for col, eq in zip(cols, row):
            with col:
                color = "#e74c3c" if "FAILURE" in eq["label"] else ("#f39c12" if eq["prob"] > 0.35 else "#27ae60")
                st.markdown(f"""
                <div style="border:1px solid {color}; border-radius:8px; padding:12px; margin:4px 0; background:{'#fff5f5' if 'FAILURE' in eq['label'] else '#f9f9f9'}">
                  <div style="font-size:1.5rem">{eq['icon']}</div>
                  <div style="font-weight:700; font-size:0.85rem">{eq['name']}</div>
                  <div style="font-size:0.75rem; color:#666">{eq['id']}</div>
                  <div style="margin:6px 0; font-size:0.8rem; color:{color}; font-weight:600">
                    {'⚠️ FAILURE IMMINENT' if 'FAILURE' in eq['label'] else ('⚠️ WARNING' if eq['prob'] > 0.35 else '✅ Normal')}
                  </div>
                  <div style="font-size:0.75rem">Health: {_health_color(eq['health'])} <b>{eq['health']:.0f}/100</b></div>
                  <div style="font-size:0.75rem; color:#999">Risk: {eq['prob']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Safety Overview ────────────────────────────────────────────────────
    st.subheader("🦺 Safety — Zone Status")
    safety_cols = st.columns(len(SAFETY_ZONES))
    for col, (zone_id, zone_info) in zip(safety_cols, SAFETY_ZONES.items()):
        dp = live["safety"].get(zone_id, {})
        if not dp:
            continue
        label, prob = models.predict_safety(dp)
        is_risk = "RISK" in label or "WARNING" in label
        bg = "#fff0f0" if is_risk else "#f0fff4"
        border = "#e74c3c" if "RISK" in label else ("#f39c12" if "WARNING" in label else "#27ae60")
        with col:
            st.markdown(f"""
            <div style="border:2px solid {border}; border-radius:8px; padding:10px; background:{bg}; text-align:center">
              <b style="font-size:0.8rem">{zone_info['name']}</b><br>
              <span style="font-size:1.2rem">{'🚨' if is_risk else '✅'}</span><br>
              <span style="font-size:0.7rem; color:#666">CH₄: {dp.get('methane_ppm',0):.0f} ppm</span><br>
              <span style="font-size:0.7rem; color:#666">CO: {dp.get('co_ppm',0):.1f} ppm</span><br>
              <span style="font-size:0.7rem; color:#666">O₂: {dp.get('oxygen_pct',21):.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Recent Alerts ──────────────────────────────────────────────────────
    st.subheader("🔔 Live Alerts")
    any_alert = False
    for eq_id, eq_info in EQUIPMENT_REGISTRY.items():
        dp = live["equipment"].get(eq_id, {})
        if not dp: continue
        label, prob, health = models.predict_equipment(eq_id, dp)
        if "FAILURE" in label:
            st.error(f"⚠️ **{eq_info['icon']} {eq_info['name']}** ({eq_id}) — Failure imminent! Confidence: {prob*100:.1f}%  |  Health: {health:.0f}/100  |  Location: {eq_info['location']}")
            any_alert = True
        elif prob > 0.4:
            st.warning(f"⚠️ **{eq_info['icon']} {eq_info['name']}** ({eq_id}) — Degradation warning. Risk: {prob*100:.1f}%  |  Health: {health:.0f}/100")
            any_alert = True
    for zone_id, zone_info in SAFETY_ZONES.items():
        dp = live["safety"].get(zone_id, {})
        if not dp: continue
        label, prob = models.predict_safety(dp)
        if "RISK" in label:
            st.error(f"🚨 **{zone_info['name']}** — High safety risk! Methane: {dp.get('methane_ppm',0):.0f} ppm  |  CO: {dp.get('co_ppm',0):.1f} ppm")
            any_alert = True
    if not any_alert:
        st.success("✅ All systems normal — No active alerts.")


# ─────────────────────────────────────────────────────────────────────────────
# EQUIPMENT DETAIL PAGES
# ─────────────────────────────────────────────────────────────────────────────
def show_equipment_page(filter_type: str, title: str):
    st.title(title)
    st.caption(f"Real-time sensor monitoring · {datetime.now().strftime('%H:%M:%S')}")
    st.markdown("---")

    eq_ids = [eid for eid, info in EQUIPMENT_REGISTRY.items() if info["type"] == filter_type]
    if not eq_ids:
        st.info(f"No {filter_type} equipment registered.")
        return

    for eq_id in eq_ids:
        eq_info = EQUIPMENT_REGISTRY[eq_id]
        dp      = live["equipment"].get(eq_id, {})
        if not dp: continue
        label, prob, health = models.predict_equipment(eq_id, dp)
        is_critical = "FAILURE" in label
        is_warning  = prob > 0.35

        border_color = "#e74c3c" if is_critical else ("#f39c12" if is_warning else "#27ae60")

        with st.expander(
            f"{eq_info['icon']} {eq_info['name']} ({eq_id}) — {'⚠️ CRITICAL' if is_critical else ('⚠️ WARNING' if is_warning else '✅ Normal')}  |  Health: {health:.0f}/100  |  {eq_info['location']}",
            expanded=is_critical or is_warning,
        ):
            # Status banner
            if is_critical:
                st.error(f"⚠️ **FAILURE IMMINENT** — Confidence: {prob*100:.1f}% | Immediate maintenance required at {eq_info['location']}")
            elif is_warning:
                st.warning(f"⚠️ **Degradation Detected** — Risk: {prob*100:.1f}% | Schedule maintenance within 24 hours")
            else:
                st.success(f"✅ Operating normally — Risk: {prob*100:.1f}%")

            # Sensor metrics
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Vibration (g)",    f"{dp.get('vibration_rms', 0):.3f}",
                      delta="▲ High" if dp.get('vibration_rms', 0) > 2.5 else None,
                      delta_color="inverse")
            m2.metric("Temp (°C)",        f"{dp.get('temperature_c', 0):.1f}",
                      delta="▲ High" if dp.get('temperature_c', 0) > 80 else None,
                      delta_color="inverse")
            m3.metric("Oil Level",        f"{dp.get('oil_level', 0):.3f}",
                      delta="▼ Low" if dp.get('oil_level', 0) < 0.4 else None,
                      delta_color="inverse")
            m4.metric("Pressure (PSI)",   f"{dp.get('pressure_psi', 0):.1f}")
            m5.metric("Current (A)",      f"{dp.get('motor_current_a', 0):.1f}")
            m6.metric("Svc Hours",        f"{dp.get('hours_since_last_service', 0)}")

            # Health bar
            st.markdown(f"**Equipment Health: {health:.0f}/100**")
            health_bar = "█" * int(health / 5) + "░" * (20 - int(health / 5))
            health_pct = health / 100
            color = "🟢" if health > 75 else ("🟡" if health > 50 else "🔴")
            st.markdown(f"{color} `{health_bar}` {health:.0f}%")
            st.progress(health_pct)

            # Wear index
            wear = dp.get("wear_index", 0)
            st.markdown(f"**Wear Index:** {wear*100:.1f}% (0% = new, 100% = end of life)")

            # Historical chart for this equipment
            hist_df = pd.DataFrame([
                r for r in st.session_state.history["equipment"]
                if r.get("equipment_id") == eq_id
            ])
            if len(hist_df) > 5:
                hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
                chart_df = hist_df[["timestamp", "vibration_rms", "temperature_c"]].tail(60).melt("timestamp")
                chart = alt.Chart(chart_df).mark_line(point=True).encode(
                    x=alt.X("timestamp:T", title="Time"),
                    y=alt.Y("value:Q",     title="Value"),
                    color=alt.Color("variable:N", legend=alt.Legend(title="Sensor")),
                    tooltip=["timestamp:T", "variable:N", alt.Tooltip("value:Q", format=".3f")],
                ).interactive().properties(height=200, title=f"{eq_id} — Live Sensor Trend")
                st.altair_chart(chart, use_container_width=True)


if "Haul Trucks" in view:
    show_equipment_page("HAUL_TRUCK", "🚛 Haul Trucks / Dumpers")

elif "Crushers" in view:
    st.title("⚙️ Crushers")
    st.caption(f"Jaw & Cone Crushers · {datetime.now().strftime('%H:%M:%S')}")
    st.markdown("---")
    for eq_id, eq_info in EQUIPMENT_REGISTRY.items():
        if eq_info["type"] not in ("JAW_CRUSHER", "CONE_CRUSHER"):
            continue
        dp = live["equipment"].get(eq_id, {})
        if not dp: continue
        label, prob, health = models.predict_equipment(eq_id, dp)
        is_critical = "FAILURE" in label
        with st.expander(f"{eq_info['icon']} {eq_info['name']} ({eq_id}) — {'⚠️ CRITICAL' if is_critical else '✅ Normal'} | Health: {health:.0f}/100", expanded=is_critical):
            if is_critical:
                st.error(f"⚠️ FAILURE IMMINENT — {prob*100:.1f}% confidence")
            else:
                st.success(f"✅ Normal Operation — Risk: {prob*100:.1f}%")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Vibration (g)", f"{dp.get('vibration_rms', 0):.3f}")
            c2.metric("Temp (°C)",     f"{dp.get('temperature_c', 0):.1f}")
            c3.metric("Oil Level",     f"{dp.get('oil_level', 0):.3f}")
            c4.metric("Current (A)",   f"{dp.get('motor_current_a', 0):.1f}")
            c5.metric("Health",        f"{health:.0f}/100")
            st.progress(health / 100)

elif "Conveyors" in view:
    show_equipment_page("CONVEYOR", "📦 Conveyor Belts")

elif "Drill Rigs" in view:
    show_equipment_page("ROTARY_DRILL", "🔩 Drill Rigs")


# ─────────────────────────────────────────────────────────────────────────────
# SAFETY PAGE
# ─────────────────────────────────────────────────────────────────────────────
elif "Safety" in view:
    st.title("🦺 Safety & Gas Monitoring")
    st.caption("DGMS India Compliant · Real-time Gas Detection · All Zones")
    st.markdown("---")

    for zone_id, zone_info in SAFETY_ZONES.items():
        dp    = live["safety"].get(zone_id, {})
        if not dp: continue
        label, prob = models.predict_safety(dp)
        is_critical = "RISK" in label
        is_warn     = "WARNING" in label

        with st.expander(
            f"{'🚨' if is_critical else '⚠️' if is_warn else '✅'} {zone_info['name']} ({zone_id}) — {'HIGH RISK' if is_critical else ('WARNING' if is_warn else 'Safe')}",
            expanded=is_critical,
        ):
            if is_critical:
                st.error(f"🚨 **HIGH SAFETY RISK** — Evacuate immediately! Risk probability: {prob*100:.1f}%")
            elif is_warn:
                st.warning(f"⚠️ **Gas levels elevated** — Monitor closely. Risk: {prob*100:.1f}%")
            else:
                st.success(f"✅ Safe — Risk: {prob*100:.1f}%")

            g1, g2, g3, g4, g5 = st.columns(5)

            # Methane
            ch4 = dp.get("methane_ppm", 0)
            ch4_pct = ch4 / 10000
            g1.metric("CH₄ Methane", f"{ch4:.0f} ppm",
                      delta="⚠️ Danger" if ch4 > 10000 else ("⚠️ Elevated" if ch4 > 5000 else None),
                      delta_color="inverse")
            g1.caption(f"DGMS Limit: 12,500 ppm | {'🔴 DANGER' if ch4>10000 else '🟡 Elevated' if ch4>5000 else '🟢 Safe'}")

            # CO
            co = dp.get("co_ppm", 0)
            g2.metric("CO", f"{co:.1f} ppm",
                      delta="⚠️ High" if co > 50 else None,
                      delta_color="inverse")
            g2.caption(f"DGMS Limit: 50 ppm | {'🔴 DANGER' if co>50 else '🟡 Elevated' if co>25 else '🟢 Safe'}")

            # CO2
            co2 = dp.get("co2_ppm", 0)
            g3.metric("CO₂", f"{co2:.0f} ppm")
            g3.caption(f"{'🟡 Elevated' if co2 > 5000 else '🟢 Normal'}")

            # Oxygen
            o2 = dp.get("oxygen_pct", 21)
            g4.metric("O₂", f"{o2:.2f}%",
                      delta="⚠️ Low" if o2 < 19.5 else None,
                      delta_color="inverse")
            g4.caption(f"Min: 19.5% | {'🔴 DANGER' if o2<17 else '🟡 Low' if o2<19.5 else '🟢 OK'}")

            # Workers
            g5.metric("Workers in Zone", dp.get("workers_in_zone", 0))
            if dp.get("proximity_alert"):
                g5.warning("⚡ Proximity Alert!")

            # DGMS compliance bar
            st.markdown("**Gas Safety Levels:**")
            dcol1, dcol2 = st.columns(2)
            with dcol1:
                st.markdown(f"CH₄: `{ch4:.0f} ppm` / 12,500 ppm DGMS limit")
                st.progress(min(1.0, ch4 / 12500))
            with dcol2:
                st.markdown(f"CO: `{co:.1f} ppm` / 50 ppm DGMS limit")
                st.progress(min(1.0, co / 50))

            # Historical trend
            hist_df = pd.DataFrame([r for r in st.session_state.history["safety"] if r.get("zone_id") == zone_id])
            if len(hist_df) > 5:
                hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
                chart_df = hist_df[["timestamp", "methane_ppm", "co_ppm"]].tail(60).melt("timestamp")
                chart = alt.Chart(chart_df).mark_line().encode(
                    x="timestamp:T", y="value:Q", color="variable:N",
                    tooltip=["timestamp:T", "variable:N", "value:Q"],
                ).interactive().properties(height=180, title=f"{zone_id} Gas Trend")
                st.altair_chart(chart, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCTION PAGE
# ─────────────────────────────────────────────────────────────────────────────
elif "Production" in view:
    st.title("📈 Production Analytics")
    st.caption("Coal Output · Efficiency · Shift Performance")
    st.markdown("---")

    total_tph   = 0
    active_equip = 0

    for eq_id, eq_info in EQUIPMENT_REGISTRY.items():
        dp_prod = live["production"].get(eq_id, {})
        dp_sens = live["equipment"].get(eq_id, {})
        if not dp_prod: continue

        actual  = dp_prod.get("production_rate_tph", 0)
        eq_type = eq_info["type"]
        optimal = models.predict_production(dp_prod, eq_type)
        gap_pct = ((optimal - actual) / max(optimal, 1)) * 100

        if actual > 0: total_tph += actual; active_equip += 1

        with st.expander(f"{eq_info['icon']} {eq_info['name']} — {actual:.0f} TPH (Optimal: {optimal:.0f} TPH)", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Actual (TPH)",  f"{actual:.0f}")
            p2.metric("Optimal (TPH)", f"{optimal:.0f}")
            p3.metric("Gap",           f"{gap_pct:+.1f}%", delta_color="inverse")
            p4.metric("Shift",         dp_prod.get("shift", "S1"))

            if gap_pct > 20:
                st.warning(f"⚠️ Production is {gap_pct:.1f}% below optimal — review equipment health")
            elif gap_pct < -5:
                st.success(f"✅ Exceeding optimal by {abs(gap_pct):.1f}%")

            if "payload_tons" in dp_prod:
                pp1, pp2, pp3 = st.columns(3)
                pp1.metric("Payload (tons)",   f"{dp_prod.get('payload_tons', 0):.1f}")
                pp2.metric("Cycle Time (min)", f"{dp_prod.get('cycle_time_min', 0):.1f}")
                pp3.metric("Fuel (L/cycle)",   f"{dp_prod.get('fuel_consumed_liter', 0):.1f}")

    st.markdown("---")
    st.markdown(f"### 📊 Fleet Total: **{total_tph:.0f} TPH** across {active_equip} active units")

    # Historical production chart
    hist_prod = pd.DataFrame(st.session_state.history["production"])
    if len(hist_prod) > 10:
        hist_prod["timestamp"] = pd.to_datetime(hist_prod["timestamp"])
        chart = alt.Chart(hist_prod).mark_line().encode(
            x="timestamp:T",
            y=alt.Y("production_rate_tph:Q", title="TPH"),
            color=alt.Color("equipment_id:N", legend=alt.Legend(title="Equipment")),
            tooltip=["timestamp:T", "equipment_id:N", "production_rate_tph:Q"],
        ).interactive().properties(height=300, title="Production Rate — All Equipment (Live)")
        st.altair_chart(chart, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ROI CALCULATOR
# ─────────────────────────────────────────────────────────────────────────────
elif "ROI" in view:
    st.title("💰 ROI Calculator — Value of TexMin")
    st.caption("Show this to the mine management team")
    st.markdown("---")

    roi = calculate_annual_savings()

    st.markdown("### 📊 Annual Savings Summary")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Total Annual Savings",    format_inr(roi["total_annual_savings_inr"]))
    r2.metric("ROI",                     f"{roi['roi_percentage']:.0f}%")
    r3.metric("Payback Period",          f"{roi['payback_months']:.1f} months")
    r4.metric("Breakdowns Prevented",    f"{roi['breakdowns_prevented']:.0f}/year")

    st.markdown("---")
    st.markdown("### 📋 Savings Breakdown")

    c1, c2, c3 = st.columns(3)
    c1.metric("⚙️ Downtime Savings",    format_inr(roi["downtime_savings_inr"]),
              help="From preventing unplanned equipment breakdowns")
    c2.metric("🦺 Safety Savings",      format_inr(roi["safety_savings_inr"]),
              help="Fewer safety incidents = lower DGMS penalties + compensation")
    c3.metric("📈 Production Uplift",   format_inr(roi["production_uplift_inr"]),
              help="2% production increase from optimised scheduling")

    st.markdown("---")
    st.markdown("### 💸 Investment vs Return")

    inv_col, ret_col = st.columns(2)
    with inv_col:
        st.markdown("**One-time investment:**")
        st.markdown(f"- Sensor hardware (8 machines): ₹3,20,000")
        st.markdown(f"- IoT gateways:                  ₹80,000")
        st.markdown(f"- Gas detectors (4 zones):       ₹1,60,000")
        st.markdown(f"- Server + setup:                ₹1,20,000")
        st.markdown(f"- Software (TexMin):              ₹1,20,000")
        st.markdown(f"**Total Year 1:** {format_inr(roi['system_cost_year1_inr'])}")

    with ret_col:
        st.markdown("**Annual returns:**")
        st.markdown(f"- Downtime prevention:  {format_inr(roi['downtime_savings_inr'])}")
        st.markdown(f"- Safety incidents:      {format_inr(roi['safety_savings_inr'])}")
        st.markdown(f"- Production uplift:     {format_inr(roi['production_uplift_inr'])}")
        st.markdown(f"**Total Return:** {format_inr(roi['total_annual_savings_inr'])}")
        st.markdown(f"**Net Year 1 Gain:** {format_inr(roi['net_savings_year1_inr'])}")

    st.markdown("---")

    # Savings bar chart by equipment type
    breakdown_df = pd.DataFrame(roi["breakdown_by_type"])
    if not breakdown_df.empty:
        chart = alt.Chart(breakdown_df).mark_bar().encode(
            x=alt.X("equipment_type:N", title="Equipment Type"),
            y=alt.Y("savings_inr:Q",    title="Annual Savings (₹)"),
            color=alt.Color("equipment_type:N", legend=None),
            tooltip=["equipment_type", "count", "breakdowns_per_year",
                     alt.Tooltip("savings_inr:Q", format=",.0f", title="Savings (₹)")],
        ).properties(height=300, title="Annual Savings by Equipment Type")
        st.altair_chart(chart, use_container_width=True)

    st.info("💡 **Tip:** A single unplanned crusher failure typically costs ₹43 lakhs in downtime. TexMin pays for itself after the first prevented failure.")


# ── Auto-refresh ──────────────────────────────────────────────────────────────
if st.session_state.auto_refresh:
    time.sleep(15)
    st.rerun()
