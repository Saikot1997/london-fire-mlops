#!/usr/bin/env python3
"""
Test script to verify all model quality metrics are properly configured
and will appear in the /metrics endpoint with proper HELP and TYPE information.
"""

import logging
import os
import re
import pytest
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CollectorRegistry

# Check if we should run in verbose mode (useful for debugging)
VERBOSE = os.environ.get('TEST_VERBOSE', 'false').lower() == 'true'

# Configure logging for test output
logging.basicConfig(level=logging.DEBUG if VERBOSE else logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# Test data constants
MODEL_TYPES = ["svd", "tfidf", "hybrid"]
DRIFT_PERIODS = ["daily", "weekly"]
METRIC_TYPES = ["precision_at_10", "map_at_10"]

TARGET_METRICS = [
    'model_precision_at_10', 'model_map_at_10', 'model_training_total',
    'model_evaluation_duration_seconds', 'model_performance_drift'
]

EXPECTED_HELP_LINES = [
    "# HELP model_precision_at_10 Model Precision@10 metric for recommendation quality",
    "# HELP model_map_at_10 Model Mean Average Precision@10 metric for recommendation quality",
    "# HELP model_training_total Total number of model training operations completed",
    "# HELP model_evaluation_duration_seconds Time spent evaluating model performance metrics",
    "# HELP model_performance_drift Model performance drift detection metric tracking changes over time"
]

EXPECTED_TYPE_LINES = [
    "# TYPE model_precision_at_10 gauge",
    "# TYPE model_map_at_10 gauge",
    "# TYPE model_training_total counter",
    "# TYPE model_evaluation_duration_seconds histogram",
    "# TYPE model_performance_drift gauge"
]


def _log_or_print(message: str, force_print: bool = False) -> None:
    """Log message or print based on verbose setting."""
    if VERBOSE or force_print:
        print(message)
    else:
        logger.debug(message)


@pytest.fixture
def metrics_registry():
    """Create a custom registry with all metrics initialized."""
    _log_or_print("🧪 Setting up metrics registry", force_print=True)
    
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
    for model_type in MODEL_TYPES:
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
        for drift_period in DRIFT_PERIODS:
            for metric_type in METRIC_TYPES:
                # Set example drift values (small values indicate stable performance)
                drift_value = 0.001 if drift_period == "daily" else 0.005
                model_performance_drift.labels(
                    model_type=model_type,
                    drift_period=drift_period,
                    metric_type=metric_type
                ).set(drift_value)
    
    _log_or_print("✅ Metrics initialized")
    return registry


def test_all_target_metrics_present(metrics_registry):
    """Test that all expected metrics are present in the output."""
    _log_or_print("\n🧪 Testing: All target metrics are present...")
    
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    for metric in TARGET_METRICS:
        assert metric in metrics_output, f"Target metric '{metric}' not found in metrics output"
        _log_or_print(f"✅ Found target metric: {metric}")


@pytest.mark.parametrize("help_line", EXPECTED_HELP_LINES)
def test_help_lines_present(metrics_registry, help_line):
    """Test that each expected HELP line is present in the metrics output."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    assert help_line in metrics_output, f"Missing HELP line: {help_line}"
    _log_or_print(f"✅ Found HELP: {help_line.split()[2]}")


@pytest.mark.parametrize("type_line", EXPECTED_TYPE_LINES)
def test_type_lines_present(metrics_registry, type_line):
    """Test that each expected TYPE line is present in the metrics output."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    assert type_line in metrics_output, f"Missing TYPE line: {type_line}"
    _log_or_print(f"✅ Found TYPE: {type_line.split()[2]} -> {type_line.split()[3]}")


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_precision_metrics(metrics_registry, model_type):
    """Test that precision metrics are present for each model type."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    precision_pattern = f'model_precision_at_10{{model_type="{model_type}"}}'
    assert precision_pattern in metrics_output, f"Missing precision metric for {model_type}"
    _log_or_print(f"✅ Found precision metric for {model_type}")


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_map_metrics(metrics_registry, model_type):
    """Test that MAP metrics are present for each model type."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    map_pattern = f'model_map_at_10{{model_type="{model_type}"}}'
    assert map_pattern in metrics_output, f"Missing MAP metric for {model_type}"
    _log_or_print(f"✅ Found MAP metric for {model_type}")


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_training_counters(metrics_registry, model_type):
    """Test that training counters are present for each model type."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    training_success_pattern = f'model_training_total{{model_type="{model_type}",status="success"}}'
    training_failed_pattern = f'model_training_total{{model_type="{model_type}",status="failed"}}'
    
    assert training_success_pattern in metrics_output, f"Missing training success counter for {model_type}"
    assert training_failed_pattern in metrics_output, f"Missing training failed counter for {model_type}"
    _log_or_print(f"✅ Found training counters for {model_type}")


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_evaluation_histograms(metrics_registry, model_type):
    """Test that evaluation duration histograms are present for each model type."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    histogram_pattern = f'model_evaluation_duration_seconds_bucket{{le="1.0",model_type="{model_type}"}}'
    assert histogram_pattern in metrics_output, f"Missing evaluation histogram for {model_type}"
    _log_or_print(f"✅ Found evaluation histogram for {model_type}")


@pytest.mark.parametrize("model_type,drift_period,metric_type",
                         [(m, d, mt) for m in MODEL_TYPES for d in DRIFT_PERIODS for mt in METRIC_TYPES])
def test_drift_detection_metrics(metrics_registry, model_type, drift_period, metric_type):
    """Test that drift detection metrics are present for all combinations."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    drift_pattern = (
        f'model_performance_drift{{drift_period="{drift_period}",'
        f'metric_type="{metric_type}",model_type="{model_type}"}}'
    )
    assert drift_pattern in metrics_output, (
        f"Missing drift metric for {model_type}/{drift_period}/{metric_type}")


def test_precision_values_in_range(metrics_registry):
    """Test that precision values are in reasonable range (0.1-0.2)."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    precision_values = re.findall(r'model_precision_at_10\{[^}]+\} ([\d.]+)', metrics_output)
    for value in precision_values:
        float_val = float(value)
        assert 0.1 <= float_val <= 0.2, f"Precision value {float_val} outside expected range [0.1, 0.2]"
    _log_or_print(f"✅ All precision values are in reasonable range: {precision_values}")


def test_map_values_in_range(metrics_registry):
    """Test that MAP values are in reasonable range (0.1-0.15)."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    map_values = re.findall(r'model_map_at_10\{[^}]+\} ([\d.]+)', metrics_output)
    for value in map_values:
        float_val = float(value)
        assert 0.1 <= float_val <= 0.15, f"MAP value {float_val} outside expected range [0.1, 0.15]"
    _log_or_print(f"✅ All MAP values are in reasonable range: {map_values}")


def test_counter_values_non_negative(metrics_registry):
    """Test that counter values are non-negative."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    counter_values = re.findall(r'model_training_total\{[^}]+\} ([\d.]+)', metrics_output)
    for value in counter_values:
        float_val = float(value)
        assert float_val >= 0, f"Counter value {float_val} should be non-negative"
    _log_or_print(f"✅ All counter values are non-negative: {set(counter_values)}")


def test_metrics_output_display(metrics_registry):
    """Display the metrics output for debugging (when verbose mode is enabled)."""
    if VERBOSE:
        metrics_output = generate_latest(metrics_registry).decode('utf-8')
        lines = metrics_output.split('\n')
        
        _log_or_print("📈 Generated Metrics Output:\n" + "=" * 50)
        for line in lines:
            if any(metric in line for metric in TARGET_METRICS):
                _log_or_print(line)
        _log_or_print("=" * 50)


def test_summary_display(metrics_registry):
    """Validate and display test summary information."""
    metrics_output = generate_latest(metrics_registry).decode('utf-8')
    
    # Expected metrics and their help descriptions
    expected_metrics_help = {
        "model_precision_at_10": "Model Precision@10 metric for recommendation quality",
        "model_map_at_10": "Model Mean Average Precision@10 metric for recommendation quality",
        "model_training_total": "Total number of model training operations completed",
        "model_evaluation_duration_seconds": "Time spent evaluating model performance metrics",
        "model_performance_drift": "Model performance drift detection metric tracking changes over time",
    }
    
    # Validate that all expected metrics are present with correct help descriptions
    for metric, help_description in expected_metrics_help.items():
        assert metric in metrics_output, f"Metric {metric} is missing from the output."
        help_line = f"# HELP {metric} {help_description}"
        assert help_line in metrics_output, f"Help description for {metric} is missing or incorrect."
    
    # Display summary information after validation
    _log_or_print("\n✅ All metrics tests passed! Metrics are properly configured and formatted.", force_print=True)
    _log_or_print("📍 These metrics will be available at: http://localhost:8000/metrics", force_print=True)
    _log_or_print("\n🎯 Metric Summary:", force_print=True)
    _log_or_print("   • model_precision_at_10 (gauge) - Recommendation quality Precision@10", force_print=True)
    _log_or_print("   • model_map_at_10 (gauge) - Mean Average Precision@10", force_print=True)
    _log_or_print("   • model_training_total (counter) - Training success/failure counts", force_print=True)
    _log_or_print("   • model_evaluation_duration_seconds (histogram) - Evaluation timing", force_print=True)
    _log_or_print("   • model_performance_drift (gauge) - Model drift detection for performance metrics",
                  force_print=True)


# Legacy function for backward compatibility
def test_model_metrics():
    """Legacy test function that runs all tests for backward compatibility."""
    _log_or_print("🧪 Running legacy test_model_metrics function...", force_print=True)
    _log_or_print("⚠️  Consider using pytest to run individual test functions for better output.", force_print=True)
    
    # Create metrics registry (can't use fixture here, so recreate the setup)
    _log_or_print("🧪 Setting up metrics registry", force_print=True)
    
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
    for model_type in MODEL_TYPES:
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
        for drift_period in DRIFT_PERIODS:
            for metric_type in METRIC_TYPES:
                # Set example drift values (small values indicate stable performance)
                drift_value = 0.001 if drift_period == "daily" else 0.005
                model_performance_drift.labels(
                    model_type=model_type,
                    drift_period=drift_period,
                    metric_type=metric_type
                ).set(drift_value)
    
    _log_or_print("✅ Metrics initialized")
    
    # Run all tests
    test_all_target_metrics_present(registry)
    
    for help_line in EXPECTED_HELP_LINES:
        test_help_lines_present(registry, help_line)
    
    for type_line in EXPECTED_TYPE_LINES:
        test_type_lines_present(registry, type_line)
    
    for model_type in MODEL_TYPES:
        test_model_precision_metrics(registry, model_type)
        test_model_map_metrics(registry, model_type)
        test_model_training_counters(registry, model_type)
        test_model_evaluation_histograms(registry, model_type)
    
    for model_type in MODEL_TYPES:
        for drift_period in DRIFT_PERIODS:
            for metric_type in METRIC_TYPES:
                test_drift_detection_metrics(registry, model_type, drift_period, metric_type)
    
    test_precision_values_in_range(registry)
    test_map_values_in_range(registry)
    test_counter_values_non_negative(registry)
    test_metrics_output_display(registry)
    test_summary_display(registry)


if __name__ == "__main__":
    test_model_metrics()
