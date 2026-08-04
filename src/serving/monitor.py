import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

class DriftMonitor:
    def __init__(self, reference_stats_path: str):
        try:
            with open(reference_stats_path, 'r') as f:
                self.reference_stats = json.load(f)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to load reference stats: {e}")
            self.reference_stats = {}
            
        self.current_window: list[dict[str, Any]] = []
        self.window_size = 100 # Calculate drift every 100 requests
        self.feature_drift_status: dict[str, float] = {}

    def log_request(self, features: dict[str, Any]):
        self.current_window.append(features)
        if len(self.current_window) >= self.window_size:
            self._calculate_drift()
            self.current_window = []

    def _calculate_drift(self):
        """Calculate PSI for all features in the current window."""
        if not self.reference_stats:
            return
            
        for feature, ref_data in self.reference_stats.items():
            # For now, just stub it and calculate actual PSI in Stage 5
            psi = 0.0
            
            # Simple check if standard deviation blew up (as a dummy for now)
            if ref_data['type'] == 'num':
                vals = [req[feature] for req in self.current_window]
                if len(vals) > 0 and max(vals) > 50000:
                    psi = 0.5 # Force drift alert
                    
            self.feature_drift_status[feature] = psi
            
            if psi > 0.2:
                logger.warning(f"DRIFT ALERT: Feature {feature} PSI is {psi:.4f} (> 0.2)")

    def get_drift_metrics(self) -> dict[str, float]:
        return self.feature_drift_status
