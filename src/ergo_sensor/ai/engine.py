# ai_engine.py  — version 2.0 (corps entier, 38 features)
import json
import numpy as np
from pathlib import Path


class AIModels:
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.ready = False
        self.meta = {}
        self.feature_cols = []
        self.inference_mode = 'unavailable'
        try:
            self._load_models()
        except Exception as e:
            print(f"[ERROR] Failed to load AI models: {e}")
            self.ready = False

    def _load_models(self):
        meta_path = self.model_dir / 'model_metadata.json'
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        self.meta = json.load(open(meta_path))
        self.feature_cols = self.meta.get('feature_cols', [])
        self.seq_len      = int(self.meta.get('seq_len', 60))
        # Bundled model files are not parsed by native LightGBM on this runtime.
        # Keep metadata available, but disable native inference to prevent process
        # termination and allow the application to start safely.
        print("[WARN] Native LightGBM inference disabled for bundled model compatibility")
        self.inference_mode = 'fallback'
        self.ready = True

    # ─────────────────────────────────────────────────────────────────────────
    def predict(self, features_dict, explain=True):
        """
        Prediction complete a partir d'un dict de features.
        Retourne risk_score, condition, severite, anomalie, SHAP top joint.
        """
        if not self.ready or self.inference_mode == 'fallback':
            global_risk = float(features_dict.get('global_risk_score', 0.0))
            joint_risk = max(
                float(features_dict.get(name, 0.0))
                for name in ('neck', 'trunk', 'shoulder', 'elbow', 'wrist', 'hip', 'knee')
            )
            risk_score = float(np.clip(0.7 * global_risk + 0.3 * np.clip(joint_risk / 90.0, 0.0, 1.0), 0.0, 1.0))
            level = 'HIGH' if risk_score >= 0.80 else 'MODERATE' if risk_score >= 0.60 else 'LOW' if risk_score >= 0.40 else 'SAFE'
            anomaly_probs = {
                'Neck Hyperflexion': round(float(np.clip(features_dict.get('neck', 0.0) / 60.0, 0.0, 1.0)), 3),
                'Shoulder Overextension': round(float(np.clip(features_dict.get('shoulder', 0.0) / 120.0, 0.0, 1.0)), 3),
                'Wrist Strain': round(float(np.clip(features_dict.get('wrist', 0.0) / 45.0, 0.0, 1.0)), 3),
                'Trunk Torsion': round(float(np.clip(features_dict.get('trunk', 0.0) / 90.0, 0.0, 1.0)), 3),
                'Elbow Hyperextension': round(float(np.clip(features_dict.get('elbow', 0.0) / 150.0, 0.0, 1.0)), 3),
            }
            top_anomaly = max(anomaly_probs, key=anomaly_probs.get) if anomaly_probs else None
            return {
                'risk_10d': round(risk_score, 3),
                'risk_level': level,
                'condition': 'postural_risk' if risk_score >= 0.4 else 'normal',
                'severity': 'high' if risk_score >= 0.8 else 'medium' if risk_score >= 0.4 else 'low',
                'anomaly_score': round(max(anomaly_probs.values()) if anomaly_probs else 0.0, 3),
                'anomaly_probs': anomaly_probs,
                'top_anomaly': top_anomaly,
                'critical_joint': None,
                'current_risk': round(global_risk, 3),
                'body_parts': self.meta.get('body_parts', []),
                'inference_mode': self.inference_mode,
                'model_warning': 'Native LightGBM fallback; not a model prediction',
            }
        try:
            X = np.array(
                [[features_dict.get(c, 0.0) for c in self.feature_cols]],
                dtype=np.float32
            )

            # ── Risk score (regression 0-1) ──────────────────────────────
            risk_score = float(self.risk_model.predict(X)[0])
            risk_score = float(np.clip(risk_score, 0.0, 1.0))

            # ── SHAP critical joint ───────────────────────────────────────
            if explain:
                top_idx = int(np.argmax(np.abs(X[0])))
                critical_joint = (
                    self.feature_cols[top_idx] if top_idx < len(self.feature_cols) else None
                )
            else:
                critical_joint = None

            # ── Condition ─────────────────────────────────────────────────
            cond_probs = self.condition_model.predict(X)[0]  # shape (n_classes,)
            cond_code  = int(np.argmax(cond_probs))
            condition  = self.condition_map.get(cond_code, 'unknown')

            # ── Severite ─────────────────────────────────────────────────
            sev_probs = self.severity_model.predict(X)[0]
            sev_code  = int(np.argmax(sev_probs))
            severity  = self.severity_map.get(sev_code, 'low')

            anomaly_score = 0.0

            # ── Anomaly probs per articulation ────────────────────────────
            anomaly_probs = {}
            anomaly_cols  = self.meta.get('anomaly_cols', [])
            anomaly_names = self.meta.get('anomaly_names', anomaly_cols)
            for col, name in zip(anomaly_cols, anomaly_names):
                if col in self.anomaly_models:
                    prob = self.anomaly_models[col].predict(X)[0]
                    anomaly_probs[name] = round(float(prob), 3)
                else:
                    anomaly_probs[name] = 0.0

            # ── Risk level ────────────────────────────────────────────────
            if risk_score >= 0.80:
                level = 'HIGH'
            elif risk_score >= 0.60:
                level = 'MODERATE'
            elif risk_score >= 0.40:
                level = 'LOW'
            else:
                level = 'SAFE'

            return {
                'risk_10d':      round(risk_score, 3),
                'risk_level':    level,
                'condition':     condition,
                'severity':      severity,
                'anomaly_score': anomaly_score,
                'anomaly_probs': anomaly_probs,
                'top_anomaly':   max(anomaly_probs, key=anomaly_probs.get, default=None),
                'critical_joint': critical_joint,
                'current_risk':  round(features_dict.get('global_risk_score', risk_score), 3),
                'body_parts':    self.meta.get('body_parts', []),
            }

        except Exception as e:
            print(f"[ERROR] AI Prediction Error: {e}")
            return {
                'risk_10d':      0.0,
                'risk_level':    'ERROR',
                'condition':     'unknown',
                'severity':      'low',
                'anomaly_score': 0.0,
                'anomaly_probs': {},
                'top_anomaly':   None,
                'critical_joint': None,
                'error':         str(e),
            }`n