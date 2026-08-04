import json
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

def calculate_psi(expected_props, actual_props):
    """Calculate PSI between two probability distributions."""
    psi = 0.0
    for e_p, a_p in zip(expected_props, actual_props):
        if e_p == 0 and a_p == 0:
            continue
        if e_p == 0 or a_p == 0:
            # Add small epsilon to avoid div by zero or log(0)
            e_p = max(e_p, 0.0001)
            a_p = max(a_p, 0.0001)
        psi += (a_p - e_p) * math.log(a_p / e_p)
    return psi

class DriftMonitor:
    def __init__(self, reference_stats_path: str):
        try:
            with open(reference_stats_path) as f:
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
            psi = 0.0
            total_ref = ref_data['total']
            
            if ref_data['type'] == 'num':
                bins = ref_data['bins']
                ref_counts = ref_data['counts']
                
                # Digitize current window values
                vals = [req.get(feature) for req in self.current_window if feature in req]
                if not vals:
                    continue
                    
                import numpy as np
                # Use np.histogram to count values in the predefined bins
                curr_counts, _ = np.histogram(vals, bins=bins)
                
                e_props = [c / total_ref for c in ref_counts]
                a_props = [c / len(vals) for c in curr_counts]
                
                psi = calculate_psi(e_props, a_props)
                
            elif ref_data['type'] == 'cat':
                ref_counts = ref_data['counts']
                
                vals = [req.get(feature) for req in self.current_window if feature in req]
                if not vals:
                    continue
                    
                e_props = []
                a_props = []
                
                # Combine all unique keys from reference and actual
                from collections import Counter
                curr_counter = Counter(vals)
                all_keys = set(ref_counts.keys()).union(set(curr_counter.keys()))
                
                for k in all_keys:
                    e_props.append(ref_counts.get(k, 0) / total_ref)
                    a_props.append(curr_counter.get(k, 0) / len(vals))
                    
                psi = calculate_psi(e_props, a_props)
                    
            self.feature_drift_status[feature] = psi
            
            if psi > 0.2:
                logger.warning(f"DRIFT ALERT: Feature {feature} PSI is {psi:.4f} (> 0.2)")

    def get_drift_metrics(self) -> dict[str, float]:
        return self.feature_drift_status
