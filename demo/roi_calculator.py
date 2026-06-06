"""
demo/roi_calculator.py
ROI and cost savings calculator.
Shows a mining company exactly how much money TexMin saves them.
"""

from config.coal_mine_config import COST_PARAMETERS, EQUIPMENT_REGISTRY


def calculate_annual_savings() -> dict:
    params = COST_PARAMETERS
    reduction = params["breakdown_reduction_pct"]

    total_current_cost   = 0
    total_projected_cost = 0
    breakdown = []

    eq_type_counts = {}
    for eq_id, info in EQUIPMENT_REGISTRY.items():
        t = info["type"]
        eq_type_counts[t] = eq_type_counts.get(t, 0) + 1

    for eq_type, count in eq_type_counts.items():
        breakdowns_yr    = params["breakdowns_per_year_without_pm"].get(eq_type, 5) * count
        avg_hours        = params["avg_breakdown_hours"].get(eq_type, 20)
        cost_per_hr      = params["downtime_cost_per_hour"].get(eq_type, 50_000)

        current_cost     = breakdowns_yr * avg_hours * cost_per_hr
        projected_cost   = current_cost * (1 - reduction)
        savings          = current_cost - projected_cost

        total_current_cost   += current_cost
        total_projected_cost += projected_cost

        breakdown.append({
            "equipment_type":       eq_type,
            "count":                count,
            "breakdowns_per_year":  breakdowns_yr,
            "avg_downtime_hrs":     avg_hours,
            "current_cost_inr":     current_cost,
            "projected_cost_inr":   projected_cost,
            "savings_inr":          savings,
        })

    # Safety incident savings (2 fewer incidents/year estimated)
    safety_savings = 2 * params["safety_incident_cost"] * reduction

    # Production uplift (2% from better scheduling)
    prod_uplift = params["daily_production_tons"] * 365 * 0.02 * params["coal_price_per_ton"]

    total_savings = (total_current_cost - total_projected_cost) + safety_savings + prod_uplift

    # System cost (one-time ₹8L hardware + ₹2.4L/year software/maintenance)
    system_cost_year1    = 8_00_000 + 2_40_000
    system_cost_ongoing  = 2_40_000
    net_savings_year1    = total_savings - system_cost_year1
    roi_pct              = (net_savings_year1 / system_cost_year1) * 100
    payback_months       = system_cost_year1 / (total_savings / 12)

    return {
        "breakdown_by_type":        breakdown,
        "total_current_cost_inr":   total_current_cost,
        "total_projected_cost_inr": total_projected_cost,
        "downtime_savings_inr":     total_current_cost - total_projected_cost,
        "safety_savings_inr":       safety_savings,
        "production_uplift_inr":    prod_uplift,
        "total_annual_savings_inr": total_savings,
        "system_cost_year1_inr":    system_cost_year1,
        "net_savings_year1_inr":    net_savings_year1,
        "roi_percentage":           round(roi_pct, 1),
        "payback_months":           round(payback_months, 1),
        "breakdowns_prevented":     sum(
            r["breakdowns_per_year"] * reduction for r in breakdown
        ),
    }


def format_inr(amount: float) -> str:
    """Format a number as Indian Rupees with lakhs/crores."""
    if amount >= 1_00_00_000:
        return f"₹{amount/1_00_00_000:.2f} Cr"
    if amount >= 1_00_000:
        return f"₹{amount/1_00_000:.1f} L"
    return f"₹{amount:,.0f}"
