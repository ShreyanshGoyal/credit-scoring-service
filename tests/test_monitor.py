import os

from src.serving.monitor import DriftMonitor


def test_drift_monitor_init():
    # Use the actual reference stats generated in stage 1
    stats_path = os.path.join("artifacts", "reference_stats.json")
    monitor = DriftMonitor(stats_path)
    assert monitor.reference_stats is not None
    
def test_drift_monitor_logging():
    stats_path = os.path.join("artifacts", "reference_stats.json")
    monitor = DriftMonitor(stats_path)
    
    for _ in range(101):
        monitor.log_request({
            "age": 35, "duration": 24, "credit_amount": 3000,
            "checking_status": "<0", "credit_history": "existing paid",
            "purpose": "car (new)", "savings_status": "<100", "employment": "1<=X<4"
        })
        
    metrics = monitor.get_drift_metrics()
    # It should have calculated drift
    assert "age" in metrics
    assert "credit_amount" in metrics
