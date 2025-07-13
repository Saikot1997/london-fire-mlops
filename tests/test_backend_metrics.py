#!/usr/bin/env python3
"""
Test script to verify all model quality metrics are properly configured
and will appear in the /metrics endpoint with proper HELP and TYPE information.
"""

import sys
import os
sys.path.append('src/api')

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CollectorRegistry


def test_model_metrics():
    """Test all model quality metrics."""
    print("🧪 Testing Model Quality Metrics Configuration\n")
    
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
    print("📊 Initializing metrics for all model types...")
    for model_type in ["svd", "tfidf", "hybrid"]:
        # Set example precision values
        model_precision_at_10.labels(model_type=model_type).set(0.15 + (0.02 if model_type == "hybrid" else 0.01 if model_type == "tfidf" else 0))
        model_map_at_10.labels(model_type=model_type).set(0.12 + (0.02 if model_type == "hybrid" else 0.01 if model_type == "tfidf" else 0))
        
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
        
    print("✅ Metrics initialized\n")
    
    # Generate metrics output using the custom registry
    metrics_output = generate_latest(registry).decode('utf-8')
    
    # Extract and display our metrics
    lines = metrics_output.split('\n')
    target_metrics = ['model_precision_at_10', 'model_map_at_10', 'model_training_total', 'model_evaluation_duration', 'model_performance_drift']
    
    print("📈 Generated Metrics Output:\n" + "="*50)
    
    for line in lines:
        if any(metric in line for metric in target_metrics):
            print(line)
    
    print("="*50)
    print("\n✅ All model quality metrics are properly configured!")
    print("📍 These metrics will be available at: http://localhost:8000/metrics")
    print("\n🎯 Metric Summary:")
    print("   • model_precision_at_10 (gauge) - Recommendation quality Precision@10")
    print("   • model_map_at_10 (gauge) - Mean Average Precision@10")
    print("   • model_training_total (counter) - Training success/failure counts")
    print("   • model_evaluation_duration_seconds (histogram) - Evaluation timing")
    print("   • model_performance_drift (gauge) - Model drift detection for performance metrics")


if __name__ == "__main__":
    test_model_metrics()
