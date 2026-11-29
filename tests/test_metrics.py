"""Test metrics calculations."""
import tempfile
import time
from tier1_node.metrics import MetricsCollector

def test_metrics_basic():
    """Test basic metrics calculation with synthetic tracks."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        metrics = MetricsCollector(tmp.name, window_s=1, min_look_duration_s=1.0)

        # Simulate 3 tracks: 2 impressions, 1 OTS only
        metrics.update_track(1, 1.5, "coffee")  # impression
        metrics.update_track(2, 2.0, "phone")   # impression
        metrics.update_track(3, 0.5, "coffee")  # OTS only

        time.sleep(1.1)
        assert metrics.should_publish()

        result = metrics.calculate_and_reset()
        assert result["ots"] == 3
        assert result["impressions"] == 2
        assert result["attention_rate"] == round(2/3, 3)
        assert result["avg_dwell_s"] == round((1.5 + 2.0) / 2, 2)
        assert result["creative_breakdown"]["coffee"] == 1
        assert result["creative_breakdown"]["phone"] == 1

def test_metrics_zero_ots():
    """Test zero OTS case."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        metrics = MetricsCollector(tmp.name, window_s=1, min_look_duration_s=1.0)
        time.sleep(1.1)
        result = metrics.calculate_and_reset()
        assert result["ots"] == 0
        assert result["impressions"] == 0
        assert result["attention_rate"] == 0.0
        assert result["avg_dwell_s"] == 0.0
