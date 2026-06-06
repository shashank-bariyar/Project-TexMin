"""
config/coal_mine_config.py
Coal mine specific configuration for all 4 equipment types.
Thresholds based on real coal mining industry standards (IS:7323, DGMS guidelines).
"""

# ─── Equipment Definitions ────────────────────────────────────────────────────

EQUIPMENT_REGISTRY = {
    # ── Haul Trucks / Dumpers ──────────────────────────────────────────────
    "TRUCK-01": {
        "type": "HAUL_TRUCK",
        "name": "Haul Truck #1 (120T)",
        "model": "BEML BH120E",
        "capacity_tons": 120,
        "icon": "🚛",
        "location": "Pit Level -3",
    },
    "TRUCK-02": {
        "type": "HAUL_TRUCK",
        "name": "Haul Truck #2 (120T)",
        "model": "BEML BH120E",
        "capacity_tons": 120,
        "icon": "🚛",
        "location": "Pit Level -2",
    },

    # ── Crushers ──────────────────────────────────────────────────────────
    "CRUSHER-01": {
        "type": "JAW_CRUSHER",
        "name": "Primary Jaw Crusher",
        "model": "Thyssen Krupp KB 54-75",
        "capacity_tph": 800,
        "icon": "⚙️",
        "location": "Crushing Station A",
    },
    "CRUSHER-02": {
        "type": "CONE_CRUSHER",
        "name": "Secondary Cone Crusher",
        "model": "Metso HP500",
        "capacity_tph": 500,
        "icon": "⚙️",
        "location": "Crushing Station B",
    },

    # ── Conveyor Belts ────────────────────────────────────────────────────
    "CONV-01": {
        "type": "CONVEYOR",
        "name": "Main Gallery Conveyor",
        "model": "Continental CBX-1200",
        "length_m": 850,
        "belt_width_mm": 1200,
        "icon": "📦",
        "location": "Main Gallery",
    },
    "CONV-02": {
        "type": "CONVEYOR",
        "name": "Surface Conveyor",
        "model": "Continental CBX-1000",
        "length_m": 400,
        "belt_width_mm": 1000,
        "icon": "📦",
        "location": "Surface Level",
    },

    # ── Drill Rigs ────────────────────────────────────────────────────────
    "DRILL-01": {
        "type": "ROTARY_DRILL",
        "name": "Rotary Drill Rig #1",
        "model": "Atlas Copco DM45",
        "hole_diameter_mm": 250,
        "icon": "🔩",
        "location": "Blast Zone Alpha",
    },
    "DRILL-02": {
        "type": "ROTARY_DRILL",
        "name": "Rotary Drill Rig #2",
        "model": "Atlas Copco DM45",
        "hole_diameter_mm": 250,
        "icon": "🔩",
        "location": "Blast Zone Beta",
    },
}

# ─── Sensor Thresholds per Equipment Type ─────────────────────────────────────
# Based on DGMS (Directorate General of Mines Safety) India guidelines
# and OEM recommended operating ranges for coal mines

THRESHOLDS = {
    "HAUL_TRUCK": {
        "vibration_rms":    {"normal": (0.5, 2.0),  "warning": (2.0, 3.0),  "critical": (3.0, 99)},
        "temperature_c":    {"normal": (50,  80),    "warning": (80,  92),   "critical": (92,  999)},
        "oil_level":        {"normal": (0.6, 1.0),   "warning": (0.4, 0.6),  "critical": (0,   0.4)},
        "pressure_psi":     {"normal": (35,  55),    "warning": (28,  35),   "critical": (0,   28)},
        "motor_current_a":  {"normal": (15,  30),    "warning": (30,  38),   "critical": (38,  999)},
    },
    "JAW_CRUSHER": {
        "vibration_rms":    {"normal": (1.0, 3.5),   "warning": (3.5, 5.0),  "critical": (5.0, 99)},
        "temperature_c":    {"normal": (45,  75),    "warning": (75,  88),   "critical": (88,  999)},
        "oil_level":        {"normal": (0.5, 1.0),   "warning": (0.3, 0.5),  "critical": (0,   0.3)},
        "pressure_psi":     {"normal": (40,  65),    "warning": (30,  40),   "critical": (0,   30)},
        "motor_current_a":  {"normal": (40,  80),    "warning": (80,  95),   "critical": (95,  999)},
    },
    "CONE_CRUSHER": {
        "vibration_rms":    {"normal": (0.8, 3.0),   "warning": (3.0, 4.2),  "critical": (4.2, 99)},
        "temperature_c":    {"normal": (45,  78),    "warning": (78,  90),   "critical": (90,  999)},
        "oil_level":        {"normal": (0.55, 1.0),  "warning": (0.35, 0.55),"critical": (0,   0.35)},
        "pressure_psi":     {"normal": (38,  60),    "warning": (28,  38),   "critical": (0,   28)},
        "motor_current_a":  {"normal": (35,  70),    "warning": (70,  85),   "critical": (85,  999)},
    },
    "CONVEYOR": {
        "vibration_rms":    {"normal": (0.3, 1.5),   "warning": (1.5, 2.5),  "critical": (2.5, 99)},
        "temperature_c":    {"normal": (30,  65),    "warning": (65,  78),   "critical": (78,  999)},
        "oil_level":        {"normal": (0.6, 1.0),   "warning": (0.4, 0.6),  "critical": (0,   0.4)},
        "belt_tension_pct": {"normal": (70,  95),    "warning": (55,  70),   "critical": (0,   55)},
        "motor_current_a":  {"normal": (20,  45),    "warning": (45,  58),   "critical": (58,  999)},
    },
    "ROTARY_DRILL": {
        "vibration_rms":    {"normal": (1.5, 4.5),   "warning": (4.5, 6.0),  "critical": (6.0, 99)},
        "temperature_c":    {"normal": (40,  80),    "warning": (80,  95),   "critical": (95,  999)},
        "oil_level":        {"normal": (0.5, 1.0),   "warning": (0.3, 0.5),  "critical": (0,   0.3)},
        "pressure_psi":     {"normal": (80,  150),   "warning": (60,  80),   "critical": (0,   60)},
        "motor_current_a":  {"normal": (30,  65),    "warning": (65,  80),   "critical": (80,  999)},
    },
}

# ─── Coal Mine Safety Zones ───────────────────────────────────────────────────
# Gas thresholds per DGMS Circular No. 3 of 2020 (Coal Mine Safety)

SAFETY_ZONES = {
    "ZONE-UG-1": {"name": "Underground Level -1", "type": "underground", "depth_m": 50},
    "ZONE-UG-2": {"name": "Underground Level -2", "type": "underground", "depth_m": 120},
    "ZONE-UG-3": {"name": "Underground Level -3", "type": "underground", "depth_m": 200},
    "ZONE-SURFACE": {"name": "Surface Operations", "type": "surface",    "depth_m": 0},
}

GAS_THRESHOLDS = {
    # Coal mine specific — methane is the primary hazard (CH4)
    "methane_ppm": {
        "normal":   (0,    5000),    # < 0.5% = safe (DGMS: evacuate at 1.25%)
        "warning":  (5000, 10000),   # 0.5% – 1.0%
        "critical": (10000, 99999),  # > 1.0% = evacuate immediately
    },
    "co_ppm": {
        "normal":   (0,   25),       # DGMS TWA: 50 ppm, STEL: 200 ppm
        "warning":  (25,  50),
        "critical": (50,  9999),
    },
    "co2_ppm": {
        "normal":   (0,    5000),
        "warning":  (5000, 15000),
        "critical": (15000, 99999),
    },
    "oxygen_pct": {
        "critical": (0,    17),      # DGMS: minimum 19.5% O2
        "warning":  (17,   19.5),
        "normal":   (19.5, 23),
    },
}

# ─── Cost Parameters (for ROI calculator) ─────────────────────────────────────
# Typical coal mine in Jharkhand/Odisha/Chhattisgarh

COST_PARAMETERS = {
    # Downtime costs per hour per equipment type (₹)
    "downtime_cost_per_hour": {
        "HAUL_TRUCK":   45_000,     # lost production + idle crew + fuel
        "JAW_CRUSHER":  1_20_000,   # entire downstream stops
        "CONE_CRUSHER": 85_000,
        "CONVEYOR":     95_000,     # blocks entire material flow
        "ROTARY_DRILL": 60_000,
    },

    # Average unplanned breakdown duration (hours)
    "avg_breakdown_hours": {
        "HAUL_TRUCK":   18,
        "JAW_CRUSHER":  36,
        "CONE_CRUSHER": 28,
        "CONVEYOR":     22,
        "ROTARY_DRILL": 24,
    },

    # How many breakdowns per year WITHOUT predictive maintenance
    "breakdowns_per_year_without_pm": {
        "HAUL_TRUCK":   8,
        "JAW_CRUSHER":  4,
        "CONE_CRUSHER": 5,
        "CONVEYOR":     6,
        "ROTARY_DRILL": 7,
    },

    # % reduction in breakdowns WITH predictive maintenance (industry benchmark)
    "breakdown_reduction_pct": 0.40,   # 40% reduction (conservative estimate)

    # Safety incident cost (₹) — DGMS penalty + compensation + production halt
    "safety_incident_cost": 25_00_000,

    # Coal price per ton (₹) — approximate Indian thermal coal
    "coal_price_per_ton": 4_500,

    # Average daily production (tons)
    "daily_production_tons": 8_000,
}

# ─── Shift Configuration ──────────────────────────────────────────────────────

SHIFTS = {
    "S1": {"name": "Morning Shift",   "start": "06:00", "end": "14:00"},
    "S2": {"name": "Afternoon Shift", "start": "14:00", "end": "22:00"},
    "S3": {"name": "Night Shift",     "start": "22:00", "end": "06:00"},
}

# ─── Coal Types Mined ─────────────────────────────────────────────────────────

COAL_GRADES = {
    "G3": {"gcv_kcal": 6300, "price_ton": 5800},
    "G4": {"gcv_kcal": 5800, "price_ton": 5200},
    "G5": {"gcv_kcal": 5300, "price_ton": 4800},
    "G6": {"gcv_kcal": 4800, "price_ton": 4200},
}
