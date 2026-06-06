"""
data/coal_mine_simulator.py
Physics-based coal mine simulator for all 4 equipment types.

Generates REALISTIC sensor data that mimics actual degradation patterns:
  - Gradual bearing wear (increasing vibration over time)
  - Thermal cycling (temperature rises with load, cools during idle)
  - Oil consumption (level drops, accelerates wear)
  - Coal dust ingress effects (different for each equipment type)
  - Random shock events (rock jamming in crusher, belt slippage, etc.)

Can run in two modes:
  1. BATCH — generate a full historical CSV dataset
  2. LIVE  — yield one data point at a time for real-time dashboard simulation
"""

import random
import math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Generator, Dict, Any

from config.coal_mine_config import EQUIPMENT_REGISTRY, THRESHOLDS, SAFETY_ZONES, GAS_THRESHOLDS

random.seed()
np.random.seed()

N_DAYS = 60       # 60 days of historical data
INTERVAL_MIN = 15  # reading every 15 minutes → 96 readings/day/equipment


# ─── Base Equipment Simulator ─────────────────────────────────────────────────

class EquipmentState:
    """
    Maintains the physical state of one piece of equipment.
    Each call to .next() advances time by one interval and returns a reading.
    """

    def __init__(self, equipment_id: str, eq_type: str):
        self.equipment_id  = equipment_id
        self.eq_type       = eq_type
        self.thresh        = THRESHOLDS.get(eq_type, THRESHOLDS["HAUL_TRUCK"])

        # Internal wear state (0 = new, 1 = end of life)
        self.wear          = random.uniform(0.05, 0.25)   # start slightly worn
        self.oil_level     = random.uniform(0.82, 0.98)
        self.hours_service = random.randint(50, 400)

        # Baseline sensor values (vary per equipment type)
        self._init_baselines()

        # Degradation event state
        self.in_failure_mode    = False
        self.failure_countdown  = 0
        self.maintenance_due_in = random.randint(200, 600)  # hours

        # Load cycle (equipment works harder during day shift)
        self.shift_hour = 0

    def _init_baselines(self):
        """Set realistic baseline sensor values per equipment type."""
        t = self.eq_type
        if t == "HAUL_TRUCK":
            self.vib_base  = random.uniform(0.8, 1.4)
            self.temp_base = random.uniform(55, 68)
            self.pres_base = random.uniform(42, 50)
            self.curr_base = random.uniform(18, 25)
        elif t == "JAW_CRUSHER":
            self.vib_base  = random.uniform(1.8, 2.8)
            self.temp_base = random.uniform(52, 65)
            self.pres_base = random.uniform(48, 58)
            self.curr_base = random.uniform(55, 72)
        elif t == "CONE_CRUSHER":
            self.vib_base  = random.uniform(1.2, 2.2)
            self.temp_base = random.uniform(50, 62)
            self.pres_base = random.uniform(42, 55)
            self.curr_base = random.uniform(45, 62)
        elif t == "CONVEYOR":
            self.vib_base  = random.uniform(0.4, 0.9)
            self.temp_base = random.uniform(35, 50)
            self.pres_base = random.uniform(0, 0)   # not used
            self.curr_base = random.uniform(25, 38)
            self.belt_tension = random.uniform(82, 92)
        elif t == "ROTARY_DRILL":
            self.vib_base  = random.uniform(2.5, 3.8)
            self.temp_base = random.uniform(55, 72)
            self.pres_base = random.uniform(100, 130)
            self.curr_base = random.uniform(42, 58)
        else:
            self.vib_base  = 1.2
            self.temp_base = 60.0
            self.pres_base = 45.0
            self.curr_base = 25.0

    def next(self, timestamp: datetime) -> dict:
        """Advance one time step and return a sensor reading dict."""
        hour = timestamp.hour
        self.shift_hour += 1
        self.hours_service += INTERVAL_MIN / 60.0

        # ── Load factor: equipment works harder 6AM–10PM ───────────────────
        load = 0.6 + 0.4 * max(0, math.sin(math.pi * (hour - 6) / 16)) if 6 <= hour <= 22 else 0.4

        # ── Wear accumulation ──────────────────────────────────────────────
        wear_rate = 0.00008 * load * (1 + self.wear * 0.5)
        self.wear = min(1.0, self.wear + wear_rate)

        # ── Oil depletion ──────────────────────────────────────────────────
        oil_consumption = 0.00015 * load * (1 + self.wear)
        self.oil_level  = max(0.05, self.oil_level - oil_consumption)

        # ── Vibration ─────────────────────────────────────────────────────
        wear_vib_factor = 1 + self.wear * 2.5
        vib = self.vib_base * wear_vib_factor * load
        vib += np.random.normal(0, 0.08 * vib)

        # Random shock event (rock jam, belt slip, etc.)
        if random.random() < 0.008:
            vib *= random.uniform(1.5, 2.8)  # spike

        # ── Temperature ───────────────────────────────────────────────────
        temp_rise = (self.wear * 15 + load * 10)
        temp = self.temp_base + temp_rise + np.random.normal(0, 1.2)

        # If oil is low, temperature rises faster
        if self.oil_level < 0.4:
            temp += (0.4 - self.oil_level) * 30

        # ── Pressure ──────────────────────────────────────────────────────
        if self.eq_type != "CONVEYOR":
            pres = self.pres_base + np.random.normal(0, 1.5)
            if self.wear > 0.7:
                pres -= self.wear * 5   # pressure drop with wear
        else:
            pres = 0.0

        # ── Motor current ─────────────────────────────────────────────────
        curr = self.curr_base * load * (1 + self.wear * 0.3)
        curr += np.random.normal(0, 1.0)

        # ── Belt tension (conveyor only) ───────────────────────────────────
        if self.eq_type == "CONVEYOR":
            self.belt_tension -= random.uniform(0, 0.02)
            self.belt_tension  = max(40, self.belt_tension)
            if self.wear > 0.6:
                self.belt_tension -= 0.05
        else:
            self.belt_tension = 0.0

        # ── Failure labeling ──────────────────────────────────────────────
        # Multi-factor failure score (mirrors how real failures develop)
        t = self.thresh
        vib_score  = max(0, (vib  - t["vibration_rms"]["warning"][0])  / (t["vibration_rms"]["critical"][0]  - t["vibration_rms"]["warning"][0]  + 0.001))
        temp_score = max(0, (temp - t["temperature_c"]["warning"][0])   / (t["temperature_c"]["critical"][0]  - t["temperature_c"]["warning"][0]  + 0.001))
        oil_score  = max(0, (t["oil_level"]["warning"][1] - self.oil_level) / (t["oil_level"]["warning"][1] - t["oil_level"]["critical"][1] + 0.001))

        failure_score = (vib_score * 0.45 + temp_score * 0.35 + oil_score * 0.20)
        failure_imminent = 1 if failure_score > 0.65 else 0

        # After sustained failure, simulate maintenance reset
        if failure_imminent:
            self.failure_countdown += 1
            if self.failure_countdown > 8:  # ~2 hours of failure state
                self._reset_after_maintenance()
        else:
            self.failure_countdown = 0

        return {
            "timestamp":               timestamp.isoformat(),
            "equipment_id":            self.equipment_id,
            "equipment_type":          self.eq_type,
            "vibration_rms":           round(max(0.1, vib), 4),
            "temperature_c":           round(max(20, temp), 2),
            "pressure_psi":            round(max(0, pres), 2),
            "motor_current_a":         round(max(0, curr), 2),
            "oil_level":               round(self.oil_level, 4),
            "belt_tension_pct":        round(self.belt_tension, 1) if self.eq_type == "CONVEYOR" else None,
            "hours_since_last_service": int(self.hours_service),
            "wear_index":              round(self.wear, 4),    # 0-1 internal health score
            "load_factor":             round(load, 2),
            "failure_imminent":        failure_imminent,
            "failure_score":           round(failure_score, 4),
            "shift":                   _current_shift(timestamp.hour),
        }

    def _reset_after_maintenance(self):
        """Simulate a maintenance event — sensors return to healthy range."""
        self.wear          = random.uniform(0.05, 0.15)
        self.oil_level     = random.uniform(0.88, 0.98)
        self.hours_service = 0
        self.failure_countdown = 0
        if self.eq_type == "CONVEYOR":
            self.belt_tension = random.uniform(85, 93)


# ─── Safety Zone Simulator ────────────────────────────────────────────────────

class SafetyZoneState:
    """Simulates gas levels and safety conditions in a coal mine zone."""

    def __init__(self, zone_id: str):
        self.zone_id      = zone_id
        self.zone_info    = SAFETY_ZONES.get(zone_id, {})
        self.is_underground = self.zone_info.get("type") == "underground"
        self.depth        = self.zone_info.get("depth_m", 0)

        # Underground zones have naturally higher baseline gas
        depth_factor = 1 + (self.depth / 100) * 0.4
        self.methane  = random.uniform(800, 2500) * depth_factor
        self.co       = random.uniform(5, 18)
        self.co2      = random.uniform(1500, 4000)
        self.oxygen   = random.uniform(20.5, 21.5)
        self.dust_ppm = random.uniform(50, 200)

    def next(self, timestamp: datetime) -> dict:
        hour = timestamp.hour

        # Methane seepage increases with mining activity (daytime)
        activity = 1.2 if 6 <= hour <= 22 else 0.8

        self.methane += np.random.normal(20 * activity, 80)
        self.co      += np.random.normal(0.2 * activity, 1.5)
        self.co2     += np.random.normal(50 * activity, 120)
        self.oxygen  -= random.uniform(0, 0.003) * activity

        # Random methane outburst (rare but critical)
        if random.random() < 0.004:
            self.methane += random.uniform(3000, 8000)

        # Ventilation effect (reduces gas over time)
        self.methane = max(200, self.methane * 0.985 + random.uniform(200, 800) * 0.015)
        self.co      = max(2,   self.co * 0.97 + random.uniform(5, 15) * 0.03)
        self.co2     = max(800, self.co2 * 0.99 + random.uniform(1500, 3000) * 0.01)
        self.oxygen  = min(21.0, max(18.0, self.oxygen + random.uniform(-0.01, 0.015)))

        # Dust rises with blasting/cutting
        self.dust_ppm += np.random.normal(0, 15) * activity
        self.dust_ppm = max(10, min(800, self.dust_ppm))

        # Worker count varies by shift
        workers_in_zone = random.randint(3, 12) if 6 <= hour <= 22 else random.randint(1, 4)
        proximity_alert = 1 if random.random() < 0.08 else 0

        # Risk scoring
        ch4_frac = self.methane / 10000   # 1% = 10000 ppm
        risk = (
            min(1, ch4_frac / 1.25) * 0.50 +   # CH4 > 1.25% = evacuate
            min(1, self.co / 50)    * 0.30 +
            (proximity_alert)       * 0.20
        )
        rockfall_risk = 1 if risk > 0.45 else 0

        return {
            "timestamp":       timestamp.isoformat(),
            "zone_id":         self.zone_id,
            "zone_name":       self.zone_info.get("name", self.zone_id),
            "depth_m":         self.depth,
            "methane_ppm":     round(max(0, self.methane), 1),
            "co_ppm":          round(max(0, self.co), 2),
            "co2_ppm":         round(max(0, self.co2), 1),
            "oxygen_pct":      round(self.oxygen, 3),
            "dust_ppm":        round(self.dust_ppm, 1),
            "workers_in_zone": workers_in_zone,
            "proximity_alert": proximity_alert,
            "rockfall_risk":   rockfall_risk,
            "risk_score":      round(risk, 4),
            "shift":           _current_shift(timestamp.hour),
        }


# ─── Production Simulator ─────────────────────────────────────────────────────

class ProductionState:
    """Simulates coal production output per equipment / shift."""

    def __init__(self, equipment_id: str, eq_type: str):
        self.equipment_id = equipment_id
        self.eq_type      = eq_type
        self._init_baselines()

    def _init_baselines(self):
        if self.eq_type == "HAUL_TRUCK":
            self.payload    = random.uniform(105, 118)
            self.cycle_time = random.uniform(18, 25)
            self.fuel       = random.uniform(35, 50)
            self.distance   = random.uniform(2.5, 5.0)
        elif self.eq_type in ("JAW_CRUSHER", "CONE_CRUSHER"):
            self.throughput = random.uniform(420, 520)
            self.power_kw   = random.uniform(280, 340)
            self.liner_wear = random.uniform(0.1, 0.3)
        elif self.eq_type == "CONVEYOR":
            self.speed_mps  = random.uniform(2.8, 3.5)
            self.load_tpm   = random.uniform(180, 240)
            self.slip_pct   = random.uniform(0.5, 2.0)
        elif self.eq_type == "ROTARY_DRILL":
            self.penetration_rate = random.uniform(0.8, 1.4)
            self.rpm          = random.uniform(60, 90)
            self.bit_pressure = random.uniform(120, 150)

    def next(self, timestamp: datetime, health_score: float = 1.0) -> dict:
        """health_score: 0=broken, 1=perfect — output degrades with wear."""
        hour    = timestamp.hour
        on_shift = 6 <= hour <= 22
        eff     = health_score * (1.0 if on_shift else 0.0)

        row = {
            "timestamp":    timestamp.isoformat(),
            "equipment_id": self.equipment_id,
            "equipment_type": self.eq_type,
            "shift":        _current_shift(hour),
            "coal_grade":   random.choice(["G4", "G5", "G5", "G6"]),
        }

        if self.eq_type == "HAUL_TRUCK":
            self.payload    = max(60, self.payload + np.random.normal(0, 3) * eff)
            self.cycle_time = max(10, self.cycle_time + np.random.normal(0, 0.8))
            self.fuel       = max(20, self.fuel + np.random.normal(0, 2))
            self.distance   = max(1, self.distance + np.random.normal(0, 0.15))
            tph = (self.payload / self.cycle_time) * 60 * eff + np.random.normal(0, 8)

            row.update({
                "payload_tons":        round(self.payload, 1),
                "cycle_time_min":      round(self.cycle_time, 1),
                "fuel_consumed_liter": round(self.fuel, 1),
                "distance_km":         round(self.distance, 2),
                "production_rate_tph": round(max(0, tph), 1),
            })

        elif self.eq_type in ("JAW_CRUSHER", "CONE_CRUSHER"):
            self.throughput = max(0, self.throughput * eff + np.random.normal(0, 15))
            self.power_kw  += np.random.normal(0, 8)
            self.liner_wear = min(1.0, self.liner_wear + 0.0002)

            row.update({
                "throughput_tph":    round(self.throughput, 1),
                "power_consumed_kw": round(max(0, self.power_kw), 1),
                "liner_wear_index":  round(self.liner_wear, 4),
                "production_rate_tph": round(self.throughput, 1),
            })

        elif self.eq_type == "CONVEYOR":
            self.speed_mps = max(0, self.speed_mps + np.random.normal(0, 0.05))
            self.load_tpm += np.random.normal(0, 10) * eff
            self.slip_pct  = max(0, self.slip_pct + np.random.normal(0, 0.1))
            tph = self.speed_mps * self.load_tpm * 3.6 * eff

            row.update({
                "belt_speed_mps":      round(self.speed_mps, 2),
                "load_tpm":            round(max(0, self.load_tpm), 1),
                "slip_percentage":     round(self.slip_pct, 2),
                "production_rate_tph": round(max(0, tph), 1),
            })

        elif self.eq_type == "ROTARY_DRILL":
            self.penetration_rate = max(0, self.penetration_rate * eff + np.random.normal(0, 0.05))
            self.rpm             += np.random.normal(0, 2)
            holes_drilled = max(0, int(self.penetration_rate * 4 * eff))

            row.update({
                "penetration_rate_mpm": round(self.penetration_rate, 3),
                "drill_rpm":            round(max(0, self.rpm), 1),
                "bit_pressure_bar":     round(self.bit_pressure, 1),
                "holes_drilled":        holes_drilled,
                "production_rate_tph":  0,  # drills don't produce TPH directly
            })

        return row


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _current_shift(hour: int) -> str:
    if 6 <= hour < 14:  return "S1"
    if 14 <= hour < 22: return "S2"
    return "S3"


# ─── Batch Data Generation ────────────────────────────────────────────────────

def generate_all_historical_data(
    output_dir: str = "data",
    n_days: int = N_DAYS,
    interval_min: int = INTERVAL_MIN,
) -> dict:
    """
    Generate full historical CSV files for all equipment and zones.
    Returns dict of {name: DataFrame}.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    start_time = datetime.now() - timedelta(days=n_days)
    n_steps    = int(n_days * 24 * 60 / interval_min)
    timestamps = [start_time + timedelta(minutes=i * interval_min) for i in range(n_steps)]

    print(f"Generating {n_days} days of data ({n_steps} steps per equipment)...")

    results = {}

    # ── Equipment sensor data ──────────────────────────────────────────────
    eq_rows = []
    prod_rows = []

    for eq_id, eq_info in EQUIPMENT_REGISTRY.items():
        eq_type = eq_info["type"]
        state   = EquipmentState(eq_id, eq_type)
        prod_st = ProductionState(eq_id, eq_type)

        for ts in timestamps:
            sensor_row = state.next(ts)
            eq_rows.append(sensor_row)

            health = 1.0 - sensor_row["wear_index"] * 0.7
            prod_row = prod_st.next(ts, health)
            prod_rows.append(prod_row)

        n_fail = sum(1 for r in eq_rows if r["equipment_id"] == eq_id and r["failure_imminent"])
        print(f"  [{eq_id}] {eq_type:15s} — {n_steps} readings, {n_fail} failure events ({n_fail/n_steps*100:.1f}%)")

    df_eq   = pd.DataFrame(eq_rows)
    df_prod = pd.DataFrame(prod_rows)

    # ── Safety zone data ───────────────────────────────────────────────────
    safety_rows = []
    for zone_id in SAFETY_ZONES:
        zone_state = SafetyZoneState(zone_id)
        for ts in timestamps:
            safety_rows.append(zone_state.next(ts))

    df_safety = pd.DataFrame(safety_rows)

    # ── Save ───────────────────────────────────────────────────────────────
    df_eq.to_csv(    f"{output_dir}/equipment_sensors.csv",    index=False)
    df_safety.to_csv(f"{output_dir}/safety_environment.csv",   index=False)
    df_prod.to_csv(  f"{output_dir}/production_logs.csv",      index=False)

    n_risk = df_safety["rockfall_risk"].sum()
    print(f"  [Safety] {len(df_safety)} readings, {n_risk} risk events ({n_risk/len(df_safety)*100:.1f}%)")
    print(f"\nData saved to {output_dir}/")

    results = {"equipment": df_eq, "safety": df_safety, "production": df_prod}
    return results


# ─── Live Data Generator (for real-time dashboard) ────────────────────────────

class LiveCoalMineSimulator:
    """
    Yields one fresh data point per equipment/zone every call.
    Used by the Streamlit dashboard for real-time simulation.
    """

    def __init__(self):
        self.eq_states   = {eid: EquipmentState(eid, info["type"])
                            for eid, info in EQUIPMENT_REGISTRY.items()}
        self.zone_states = {zid: SafetyZoneState(zid) for zid in SAFETY_ZONES}
        self.prod_states = {eid: ProductionState(eid, info["type"])
                            for eid, info in EQUIPMENT_REGISTRY.items()}

    def tick(self) -> dict:
        """Returns the latest readings for all equipment and zones."""
        now = datetime.now()
        equipment = {}
        production = {}
        safety = {}

        for eq_id, state in self.eq_states.items():
            sensor = state.next(now)
            equipment[eq_id] = sensor
            health = 1.0 - sensor["wear_index"] * 0.7
            production[eq_id] = self.prod_states[eq_id].next(now, health)

        for zone_id, state in self.zone_states.items():
            safety[zone_id] = state.next(now)

        return {"equipment": equipment, "safety": safety, "production": production, "timestamp": now}


if __name__ == "__main__":
    print("TexMin Coal Mine Simulator")
    print("=" * 40)
    generate_all_historical_data()
