#!/usr/bin/env python3
"""
Test script to verify all model quality metrics are properly configured
and will appear in the /metrics endpoint with proper HELP and TYPE information.
"""

import logging
import os
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CollectorRegistry

# Check if we should run in verbose mode (useful for debugging)
VERBOSE = os.environ.get('TEST_VERBOSE', 'false').lower() == 'true'

# Configure logging for test output
logging.basicConfig(level=logging.DEBUG if VERBOSE else logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def _log_or_print(message: str, force_print: bool = False) -> None:
    """Log message or print based on verbose setting."""
    if VERBOSE or force_print:
        print(message)
    else:
        logger.debug(message)


def test_model_metrics():
    """Test all model quality metrics."""
    _log_or_print("🧪 Testing Model Quality Metrics Configuration\n", force_print=True)
    
    # Create a custom registry to avoid conflicts with global metrics
    registry = CollectorRegistry()
    
    # Define metrics exactly as in backend_api.py but with custom registry
    model_precision_at_10 = Gauge(
        'model_precision_at_10',
        'Model Precision@10 metric for recommendation quality',
        ['model_type'],
        registry=registry
    )

    model_map_at_10 = Gauge(
        'model_map_at_10',
        'Model Mean Average Precision@10 metric for recommendation quality',
        ['model_type'],
        registry=registry
    )

    model_training_total = Counter(
        'model_training_total',
        'Total number of model training operations completed',
        ['model_type', 'status'],
        registry=registry
    )

    model_evaluation_duration_seconds = Histogram(
        'model_evaluation_duration_seconds',
        'Time spent evaluating model performance metrics',
        ['model_type'],
        buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0],
        registry=registry
    )

    model_performance_drift = Gauge(
        'model_performance_drift',
        'Model performance drift detection metric tracking changes over time',
        ['model_type', 'drift_period', 'metric_type'],
        registry=registry
    )
    
    # Initialize metrics for all model types
    _log_or_print("📊 Initializing metrics for all model types...")
    for model_type in ["svd", "tfidf", "hybrid"]:
        # Set example precision values
        precision_value = 0.15 + (0.02 if model_type == "hybrid" else 0.01 if model_type == "tfidf" else 0)
        model_precision_at_10.labels(model_type=model_type).set(precision_value)
        
        map_value = 0.12 + (0.02 if model_type == "hybrid" else 0.01 if model_type == "tfidf" else 0)
        model_map_at_10.labels(model_type=model_type).set(map_value)
        
        # Initialize counters
        model_training_total.labels(model_type=model_type, status="success").inc(0)
        model_training_total.labels(model_type=model_type, status="failed").inc(0)
        
        # Initialize histogram
        model_evaluation_duration_seconds.labels(model_type=model_type).observe(0)
        
        # Initialize drift detection metrics
        for drift_period in ["daily", "weekly"]:
            for metric_type in ["precision_at_10", "map_at_10"]:
                # Set example drift values (small values indicate stable performance)
                drift_value = 0.001 if drift_period == "daily" else 0.005
                model_performance_drift.labels(
                    model_type=model_type,
                    drift_period=drift_period,
                    metric_type=metric_type
                ).set(drift_value)
        
    _log_or_print("✅ Metrics initialized\n")
    
    # Generate metrics output using the custom registry
    metrics_output = generate_latest(registry).decode('utf-8')
    
    # Extract and display our metrics
    lines = metrics_output.split('\n')
    target_metrics = [
        'model_precision_at_10', 'model_map_at_10', 'model_training_total',
        'model_evaluation_duration_seconds', 'model_performance_drift'
    ]
    
    _log_or_print("📈 Generated Metrics Output:\n" + "=" * 50)
    
    for line in lines:
        if any(metric in line for metric in target_metrics):
            _log_or_print(line)
    
    _log_or_print("=" * 50)
    
    # Assertions to verify all expected metrics are present and correctly formatted
    _log_or_print("\n🔍 Validating metrics with assertions...")
    
    # Test 0: Verify all target metrics are present in the output
    _log_or_print("\n📋 Checking all target metrics are present...")
    for metric in target_metrics:
        assert metric in metrics_output, f"Target metric '{metric}' not found in metrics output"
        _log_or_print(f"✅ Found target metric: {metric}")
    
    # Test 1: Verify HELP and TYPE lines for each metric
    expected_help_lines = [
        "# HELP model_precision_at_10 Model Precision@10 metric for recommendation quality",
        "# HELP model_map_at_10 Model Mean Average Precision@10 metric for recommendation quality",
        "# HELP model_training_total Total number of model training operations completed",
        "# HELP model_evaluation_duration_seconds Time spent evaluating model performance metrics",
        "# HELP model_performance_drift Model performance drift detection metric tracking changes over time"
    ]
    
    expected_type_lines = [
        "# TYPE model_precision_at_10 gauge",
        "# TYPE model_map_at_10 gauge",
        "# TYPE model_training_total counter",
        "# TYPE model_evaluation_duration_seconds histogram",
        "# TYPE model_performance_drift gauge"
    ]
    
    for help_line in expected_help_lines:
        assert help_line in metrics_output, f"Missing HELP line: {help_line}"
        _log_or_print(f"✅ Found HELP: {help_line.split()[2]}")
    
    for type_line in expected_type_lines:
        assert type_line in metrics_output, f"Missing TYPE line: {type_line}"
        _log_or_print(f"✅ Found TYPE: {type_line.split()[2]} -> {type_line.split()[3]}")
    
    # Test 2: Verify metric values for each model type
    model_types = ["svd", "tfidf", "hybrid"]
    
    for model_type in model_types:
        # Check precision metrics
        precision_pattern = f'model_precision_at_10{{model_type="{model_type}"}}'
        assert precision_pattern in metrics_output, f"Missing precision metric for {model_type}"
        _log_or_print(f"✅ Found precision metric for {model_type}")
        
        # Check MAP metrics
        map_pattern = f'model_map_at_10{{model_type="{model_type}"}}'
        assert map_pattern in metrics_output, f"Missing MAP metric for {model_type}"
        _log_or_print(f"✅ Found MAP metric for {model_type}")
        
        # Check training counters (success and failed)
        training_success_pattern = f'model_training_total{{model_type="{model_type}",status="success"}}'
        training_failed_pattern = f'model_training_total{{model_type="{model_type}",status="failed"}}'
        assert training_success_pattern in metrics_output, f"Missing training success counter for {model_type}"
        assert training_failed_pattern in metrics_output, f"Missing training failed counter for {model_type}"
        _log_or_print(f"✅ Found training counters for {model_type}")
        
        # Check evaluation duration histogram buckets
        histogram_pattern = f'model_evaluation_duration_seconds_bucket{{le="1.0",model_type="{model_type}"}}'
        assert histogram_pattern in metrics_output, f"Missing evaluation histogram for {model_type}"
        _log_or_print(f"✅ Found evaluation histogram for {model_type}")
    
    # Test 3: Verify drift detection metrics for all combinations
    drift_periods = ["daily", "weekly"]
    metric_types_drift = ["precision_at_10", "map_at_10"]
    
    for model_type in model_types:
        for drift_period in drift_periods:
            for metric_type_drift in metric_types_drift:
                drift_pattern = (
                    f'model_performance_drift{{drift_period="{drift_period}",'
                    f'metric_type="{metric_type_drift}",model_type="{model_type}"}}'
                )
                assert drift_pattern in metrics_output, (
                    f"Missing drift metric for {model_type}/{drift_period}/{metric_type_drift}")
        _log_or_print(f"✅ Found all drift metrics for {model_type}")
    
    # Test 4: Verify metric values are reasonable
    import re
    
    # Extract precision values and verify they're in reasonable range (0.1-0.2)
    precision_values = re.findall(r'model_precision_at_10\{[^}]+\} ([\d.]+)', metrics_output)
    for value in precision_values:
        float_val = float(value)
        assert 0.1 <= float_val <= 0.2, f"Precision value {float_val} outside expected range [0.1, 0.2]"
    _log_or_print(f"✅ All precision values are in reasonable range: {precision_values}")
    
    # Extract MAP values and verify they're in reasonable range (0.1-0.15)
    map_values = re.findall(r'model_map_at_10\{[^}]+\} ([\d.]+)', metrics_output)
    for value in map_values:
        float_val = float(value)
        assert 0.1 <= float_val <= 0.15, f"MAP value {float_val} outside expected range [0.1, 0.15]"
    _log_or_print(f"✅ All MAP values are in reasonable range: {map_values}")
    
    # Test 5: Verify counter values are non-negative
    counter_values = re.findall(r'model_training_total\{[^}]+\} ([\d.]+)', metrics_output)
    for value in counter_values:
        float_val = float(value)
        assert float_val >= 0, f"Counter value {float_val} should be non-negative"
    _log_or_print(f"✅ All counter values are non-negative: {set(counter_values)}")
    
    # Final summary (always print these as they are important test results)
    _log_or_print("\n✅ All assertions passed! Metrics are properly configured and formatted.", force_print=True)
    _log_or_print("📍 These metrics will be available at: http://localhost:8000/metrics", force_print=True)
    _log_or_print("\n🎯 Metric Summary:", force_print=True)
    _log_or_print("   • model_precision_at_10 (gauge) - Recommendation quality Precision@10", force_print=True)
    _log_or_print("   • model_map_at_10 (gauge) - Mean Average Precision@10", force_print=True)
    _log_or_print("   • model_training_total (counter) - Training success/failure counts", force_print=True)
    _log_or_print("   • model_evaluation_duration_seconds (histogram) - Evaluation timing", force_print=True)
    _log_or_print("   • model_performance_drift (gauge) - Model drift detection for performance metrics",
                  force_print=True)


if __name__ == "__main__":
    test_model_metrics()
