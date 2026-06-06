"""
models/coal_mine_models.py
Equipment-specific ML models for coal mine machinery.
One model per equipment TYPE (not per machine) — trained on combined data.
"""

import logging
import os
import pickle
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor

logger = logging.getLogger(__name__)

# ── Features per equipment type ───────────────────────────────────────────────

FEATURES = {
    "HAUL_TRUCK":    ["vibration_rms", "temperature_c", "pressure_psi", "motor_current_a", "oil_level", "hours_since_last_service"],
    "JAW_CRUSHER":   ["vibration_rms", "temperature_c", "pressure_psi", "motor_current_a", "oil_level", "hours_since_last_service"],
    "CONE_CRUSHER":  ["vibration_rms", "temperature_c", "pressure_psi", "motor_current_a", "oil_level", "hours_since_last_service"],
    "CONVEYOR":      ["vibration_rms", "temperature_c", "motor_current_a", "oil_level", "belt_tension_pct", "hours_since_last_service"],
    "ROTARY_DRILL":  ["vibration_rms", "temperature_c", "pressure_psi", "motor_current_a", "oil_level", "hours_since_last_service"],
}

SAFETY_FEATURES = ["methane_ppm", "co_ppm", "co2_ppm", "oxygen_pct", "dust_ppm", "proximity_alert", "workers_in_zone"]


def _add_rolling_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Add 5-step rolling statistics — captures degradation trend."""
    df = df.copy()
    for col in ["vibration_rms", "temperature_c", "oil_level"]:
        if col in df.columns:
            df[f"{col}_trend"]    = df[col].rolling(5, min_periods=1).mean()
            df[f"{col}_volatility"] = df[col].rolling(5, min_periods=1).std().fillna(0)
    return df


def _get_extended_features(df: pd.DataFrame, base_features: list) -> list:
    trend_cols = [c for c in df.columns if c.endswith("_trend") or c.endswith("_volatility")]
    return [c for c in base_features + trend_cols if c in df.columns]


# ─── Predictive Maintenance Model (per equipment type) ────────────────────────

class CoalEquipmentModel:
    """
    Predictive maintenance model for a specific equipment type.
    Trained on combined data from all machines of the same type.
    """

    def __init__(self, eq_type: str, save_dir: str = "saved_models"):
        self.eq_type      = eq_type
        self.save_dir     = save_dir
        self.model        = None
        self.scaler       = StandardScaler()
        self.feature_cols = FEATURES.get(eq_type, FEATURES["HAUL_TRUCK"])
        self._trained     = False

    def train(self, df: pd.DataFrame) -> dict:
        """Train on data for this equipment type."""
        target = "failure_imminent"
        df_type = df[df["equipment_type"] == self.eq_type].copy() if "equipment_type" in df.columns else df.copy()

        if len(df_type) < 50 or target not in df_type.columns:
            logger.warning(f"[{self.eq_type}] Not enough data.")
            return {}

        if df_type[target].sum() < 5:
            logger.warning(f"[{self.eq_type}] Too few failure events ({df_type[target].sum()}).")
            return {}

        df_eng    = _add_rolling_features(df_type, self.feature_cols)
        feat_cols = _get_extended_features(df_eng, self.feature_cols)
        self.feature_cols = feat_cols

        X = df_eng[feat_cols].fillna(0)
        y = df_eng[target]

        scale_pos_weight = max(1, (y == 0).sum() / max(1, (y == 1).sum()))

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        if XGB_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                subsample=0.8, colsample_bytree=0.8,
                use_label_encoder=False, eval_metric="logloss",
                random_state=42, n_jobs=-1,
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
            )

        self.model.fit(X_train_s, y_train)
        self._trained = True

        y_pred  = self.model.predict(X_test_s)
        y_proba = self.model.predict_proba(X_test_s)[:, 1]

        try:
            roc = roc_auc_score(y_test, y_proba)
        except Exception:
            roc = 0.0

        rep = classification_report(y_test, y_pred, output_dict=True)
        metrics = {
            "equipment_type": self.eq_type,
            "roc_auc":        round(roc, 4),
            "f1_failure":     round(rep.get("1", {}).get("f1-score", 0), 4),
            "recall_failure": round(rep.get("1", {}).get("recall", 0), 4),
            "n_train":        len(X_train),
            "n_failures":     int(y.sum()),
        }
        logger.info(f"[{self.eq_type}] ROC-AUC={roc:.4f} | F1={metrics['f1_failure']:.4f} | n={len(X_train)}")
        return metrics

    def predict(self, data_point: dict) -> Tuple[str, float]:
        """Returns (status_label, probability)."""
        if not self._trained:
            return self._rule_based(data_point)
        try:
            df  = pd.DataFrame([data_point])
            df  = _add_rolling_features(df, self.feature_cols)
            available = [c for c in self.feature_cols if c in df.columns]
            X   = df[available].fillna(0)
            for col in self.feature_cols:
                if col not in X.columns:
                    X[col] = 0.0
            X   = X[self.feature_cols]
            X_s = self.scaler.transform(X)
            pred  = self.model.predict(X_s)[0]
            proba = self.model.predict_proba(X_s)[0]
            label = "⚠️ FAILURE IMMINENT" if pred == 1 else "✅ Normal Operation"
            return label, float(proba[1] if pred == 1 else proba[0])
        except Exception as e:
            logger.error(f"[{self.eq_type}] Predict error: {e}")
            return self._rule_based(data_point)

    def health_score(self, data_point: dict) -> float:
        """Returns 0–100 equipment health score (100 = perfect)."""
        _, prob = self.predict(data_point)
        label, _ = self.predict(data_point)
        failure_prob = prob if "FAILURE" in label else (1 - prob)
        return round((1 - failure_prob) * 100, 1)

    def _rule_based(self, dp: dict) -> Tuple[str, float]:
        from config.coal_mine_config import THRESHOLDS
        t = THRESHOLDS.get(self.eq_type, THRESHOLDS["HAUL_TRUCK"])
        vib  = dp.get("vibration_rms", 0)
        temp = dp.get("temperature_c", 0)
        oil  = dp.get("oil_level", 1)
        if (vib  > t["vibration_rms"]["critical"][0] or
            temp > t["temperature_c"]["critical"][0] or
            oil  < t["oil_level"]["critical"][1]):
            return "⚠️ FAILURE IMMINENT", 0.92
        return "✅ Normal Operation", 0.08

    def save(self):
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, f"pm_{self.eq_type.lower()}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler, "features": self.feature_cols}, f)

    def load(self):
        path = os.path.join(self.save_dir, f"pm_{self.eq_type.lower()}.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model        = data["model"]
        self.scaler       = data["scaler"]
        self.feature_cols = data["features"]
        self._trained     = True
        return True


# ─── Safety Model (coal mine specific) ───────────────────────────────────────

class CoalSafetyModel:
    """
    Risk assessment model for coal mine zones.
    Handles methane, CO, CO2, oxygen deficiency, dust.
    """

    def __init__(self, save_dir: str = "saved_models"):
        self.model        = None
        self.scaler       = StandardScaler()
        self.feature_cols = SAFETY_FEATURES
        self._trained     = False
        self.save_dir     = save_dir

    def train(self, df: pd.DataFrame) -> dict:
        target = "rockfall_risk"
        available = [c for c in SAFETY_FEATURES if c in df.columns]
        self.feature_cols = available

        if len(df) < 50 or target not in df.columns or df[target].sum() < 5:
            logger.warning("[Safety] Insufficient data for training.")
            return {}

        X = df[self.feature_cols].fillna(0)
        y = df[target]
        scale_pos_weight = max(1, (y == 0).sum() / max(1, (y == 1).sum()))

        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        if XGB_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.08,
                scale_pos_weight=scale_pos_weight, random_state=42,
                use_label_encoder=False, eval_metric="logloss", n_jobs=-1,
            )
        else:
            self.model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)

        self.model.fit(X_train_s, y_train)
        self._trained = True

        y_pred  = self.model.predict(X_test_s)
        y_proba = self.model.predict_proba(X_test_s)[:, 1]
        try:
            roc = roc_auc_score(y_test, y_proba)
        except Exception:
            roc = 0.0

        rep = classification_report(y_test, y_pred, output_dict=True)
        metrics = {"roc_auc": round(roc, 4), "f1_risk": round(rep.get("1", {}).get("f1-score", 0), 4)}
        logger.info(f"[Safety] ROC-AUC={roc:.4f}")
        return metrics

    def predict(self, data_point: dict) -> Tuple[str, float]:
        if not self._trained:
            return self._rule_based(data_point)
        try:
            X   = pd.DataFrame([data_point])[self.feature_cols].fillna(0)
            X_s = self.scaler.transform(X)
            pred  = self.model.predict(X_s)[0]
            proba = self.model.predict_proba(X_s)[0]
            label = "🚨 HIGH RISK" if pred == 1 else "✅ Safe"
            return label, float(proba[1] if pred == 1 else proba[0])
        except Exception as e:
            logger.error(f"[Safety] Predict error: {e}")
            return self._rule_based(data_point)

    def _rule_based(self, dp: dict) -> Tuple[str, float]:
        if dp.get("methane_ppm", 0) > 10000 or dp.get("co_ppm", 0) > 50 or dp.get("oxygen_pct", 21) < 17:
            return "🚨 HIGH RISK", 0.95
        if dp.get("methane_ppm", 0) > 5000 or dp.get("co_ppm", 0) > 25:
            return "⚠️ WARNING", 0.60
        return "✅ Safe", 0.05

    def save(self):
        os.makedirs(self.save_dir, exist_ok=True)
        with open(os.path.join(self.save_dir, "safety_coal.pkl"), "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler, "features": self.feature_cols}, f)

    def load(self):
        path = os.path.join(self.save_dir, "safety_coal.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.model = d["model"]; self.scaler = d["scaler"]; self.feature_cols = d["features"]; self._trained = True
        return True


# ─── Production Model ─────────────────────────────────────────────────────────

class CoalProductionModel:
    """Predicts optimal production rate for each equipment type."""

    def __init__(self, save_dir: str = "saved_models"):
        self.models: Dict[str, object] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.save_dir = save_dir

    def train(self, df: pd.DataFrame) -> dict:
        metrics = {}
        for eq_type in df["equipment_type"].unique():
            df_t = df[df["equipment_type"] == eq_type].copy()
            if "production_rate_tph" not in df_t.columns:
                continue
            df_t = df_t[df_t["production_rate_tph"] > 0]
            if len(df_t) < 30:
                continue
            feat = [c for c in ["payload_tons", "cycle_time_min", "fuel_consumed_liter",
                                  "distance_km", "throughput_tph", "belt_speed_mps",
                                  "penetration_rate_mpm"] if c in df_t.columns]
            if not feat:
                continue
            X = df_t[feat].fillna(0)
            y = df_t["production_rate_tph"]
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            sc = StandardScaler()
            X_train_s = sc.fit_transform(X_train)
            X_test_s  = sc.transform(X_test)
            if XGB_AVAILABLE:
                m = xgb.XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, n_jobs=-1)
            else:
                m = GradientBoostingRegressor(n_estimators=200, random_state=42)
            m.fit(X_train_s, y_train)
            y_pred = m.predict(X_test_s)
            self.models[eq_type]  = m
            self.scalers[eq_type] = sc
            metrics[eq_type] = {"mae": round(mean_absolute_error(y_test, y_pred), 2)}
            logger.info(f"[Production][{eq_type}] MAE={metrics[eq_type]['mae']}")
        return metrics

    def predict(self, data_point: dict, eq_type: str) -> float:
        if eq_type not in self.models:
            return data_point.get("production_rate_tph", 0) * 1.1
        m  = self.models[eq_type]
        sc = self.scalers[eq_type]
        feat = [c for c in sc.feature_names_in_] if hasattr(sc, "feature_names_in_") else []
        if not feat:
            return data_point.get("production_rate_tph", 0) * 1.1
        X = pd.DataFrame([{f: data_point.get(f, 0) for f in feat}])
        return float(np.clip(m.predict(sc.transform(X))[0], 0, 5000))


# ─── Model Manager ────────────────────────────────────────────────────────────

class CoalMineModelManager:
    """
    Single entry point for all model training, prediction, and persistence.
    Used by the Streamlit dashboard.
    """

    EQ_TYPES = ["HAUL_TRUCK", "JAW_CRUSHER", "CONE_CRUSHER", "CONVEYOR", "ROTARY_DRILL"]

    def __init__(self, save_dir: str = "saved_models"):
        self.save_dir  = save_dir
        self.pm_models = {t: CoalEquipmentModel(t, save_dir) for t in self.EQ_TYPES}
        self.safety    = CoalSafetyModel(save_dir)
        self.production = CoalProductionModel(save_dir)
        self._trained  = False

    def train(self, df_equipment: pd.DataFrame, df_safety: pd.DataFrame, df_production: pd.DataFrame) -> dict:
        results = {}
        for eq_type, model in self.pm_models.items():
            m = model.train(df_equipment)
            if m:
                results[eq_type] = m
        results["safety"]     = self.safety.train(df_safety)
        results["production"] = self.production.train(df_production)
        self._trained = True
        return results

    def predict_equipment(self, equipment_id: str, data_point: dict) -> Tuple[str, float, float]:
        """Returns (status_label, probability, health_score_0_to_100)."""
        eq_type = data_point.get("equipment_type", "HAUL_TRUCK")
        model   = self.pm_models.get(eq_type)
        if not model:
            return "✅ Normal Operation", 0.05, 95.0
        label, prob = model.predict(data_point)
        health = model.health_score(data_point)
        return label, prob, health

    def predict_safety(self, data_point: dict) -> Tuple[str, float]:
        return self.safety.predict(data_point)

    def predict_production(self, data_point: dict, eq_type: str) -> float:
        return self.production.predict(data_point, eq_type)

    def save_all(self):
        for model in self.pm_models.values():
            model.save()
        self.safety.save()
        logger.info(f"All models saved to {self.save_dir}/")

    def load_all(self) -> bool:
        loaded = all(m.load() for m in self.pm_models.values())
        loaded = loaded and self.safety.load()
        self._trained = loaded
        return loaded
