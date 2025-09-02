#!/usr/bin/env python3
"""
SARIMAX Model Evaluation Script with Comprehensive Reporting
Generates metrics and visualizations for SARIMAX model performance
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import pickle
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

# Add src path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.misc.helper_functions import prepare_time_series_data

# Configuration
START_YEAR = 2021
TARGET = 'AttendanceTimeSeconds'
PROCESSED_DATA_PATH = "data/processed/"
SARIMAX_MODEL_NAME = "sarimax_model_e1.pkl"
REPORTS_DIR = "reports/"

def evaluate_sarimax_model(model, X_test_ts, y_test_ts, exog_features, save_dir='reports/'):
    """
    Generate comprehensive SARIMAX model evaluation with metrics and plots
    """
    # Create reports directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Make predictions
    X_exog_test = X_test_ts[exog_features]
    y_pred = model.forecast(steps=len(y_test_ts), exog=X_exog_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test_ts, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_ts, y_pred))
    r2 = r2_score(y_test_ts, y_pred)
    
    # Generate timestamp for report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'SARIMAX Model Evaluation Report\nMAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.3f}', 
                 fontsize=16, fontweight='bold')
    
    # 1. Actual vs Predicted Time Series
    axes[0, 0].plot(y_test_ts.index, y_test_ts.values, label='Actual', alpha=0.7, linewidth=1.5)
    axes[0, 0].plot(y_test_ts.index, y_pred, label='Predicted', alpha=0.8, linewidth=1.5)
    axes[0, 0].set_title('Actual vs Predicted Time Series')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Attendance Time (seconds)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Residuals Plot
    residuals = y_test_ts.values - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6, s=30)
    axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.8)
    axes[0, 1].set_title('Residuals vs Predicted')
    axes[0, 1].set_xlabel('Predicted Values')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Q-Q Plot for Residuals Normality
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot: Residuals Normality Check')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Model Diagnostics Summary
    axes[1, 1].axis('off')
    
    # Calculate additional diagnostics
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)
    residual_range = np.max(residuals) - np.min(residuals)
    
    diagnostics_text = f"""
    Model Performance Metrics:
    • MAE: {mae:.2f} seconds ({mae/60:.1f} min)
    • RMSE: {rmse:.2f} seconds ({rmse/60:.1f} min)
    • R²: {r2:.3f}
    
    Residual Analysis:
    • Mean: {mean_residual:.2f} seconds
    • Std Dev: {std_residual:.2f} seconds
    • Range: {residual_range:.2f} seconds
    
    Features Used: {len(exog_features)}
    Test Samples: {len(y_test_ts)}
    
    Model Order: {model.specification['order']}
    Seasonal Order: {model.specification['seasonal_order']}
    """
    
    axes[1, 1].text(0.1, 0.9, diagnostics_text, transform=axes[1, 1].transAxes, 
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f'{save_dir}sarimax_report_{timestamp}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()  # Close to save memory
    
    # Generate and save detailed metrics report
    report_filename = f'{save_dir}sarimax_metrics_{timestamp}.txt'
    
    with open(report_filename, 'w') as f:
        f.write("SARIMAX Model Evaluation Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("PERFORMANCE METRICS:\n")
        f.write(f"MAE (Mean Absolute Error): {mae:.2f} seconds ({mae/60:.2f} minutes)\n")
        f.write(f"RMSE (Root Mean Square Error): {rmse:.2f} seconds ({rmse/60:.2f} minutes)\n")
        f.write(f"R² (Coefficient of Determination): {r2:.4f}\n\n")
        
        f.write("RESIDUAL STATISTICS:\n")
        f.write(f"Mean Residual: {mean_residual:.2f} seconds\n")
        f.write(f"Residual Standard Deviation: {std_residual:.2f} seconds\n")
        f.write(f"Min Residual: {np.min(residuals):.2f} seconds\n")
        f.write(f"Max Residual: {np.max(residuals):.2f} seconds\n\n")
        
        f.write("MODEL CONFIGURATION:\n")
        f.write(f"ARIMA Order: {model.specification['order']}\n")
        f.write(f"Seasonal Order: {model.specification['seasonal_order']}\n")
        f.write(f"Features Used: {exog_features}\n")
        f.write(f"Number of Features: {len(exog_features)}\n")
        f.write(f"Test Set Size: {len(y_test_ts)} samples\n\n")
        
        f.write("MODEL INTERPRETATION:\n")
        if r2 < 0:
            f.write("⚠️  WARNING: Negative R² indicates model performs worse than mean prediction\n")
        elif r2 < 0.3:
            f.write("📊 Model explains less than 30% of variance - consider improvements\n")
        elif r2 < 0.7:
            f.write("📈 Moderate model performance - room for improvement\n")
        else:
            f.write("✅ Good model performance\n")
    
    print(f"📊 SARIMAX evaluation complete!")
    print(f"📈 Plot saved to: {plot_filename}")
    print(f"📄 Metrics saved to: {report_filename}")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'residuals': residuals,
        'predictions': y_pred,
        'plot_path': plot_filename,
        'report_path': report_filename
    }

def main(start_year=START_YEAR, target=TARGET):
    """
    Main function to evaluate SARIMAX model and generate comprehensive reports
    """
    print(f"\nEvaluating SARIMAX model for target variable: {target}")
    
    # Load test data based on target
    if target == 'AttendanceTimeSeconds':
        X_test = pd.read_csv(PROCESSED_DATA_PATH + f'X_test_{start_year}_ATS.csv', index_col=False)
        y_test = pd.read_csv(PROCESSED_DATA_PATH + f'y_test_{start_year}_ATS.csv', index_col=False)
    elif target == 'TravelTimeSeconds':
        X_test = pd.read_csv(PROCESSED_DATA_PATH + f'X_test_{start_year}_TTS.csv', index_col=False)
        y_test = pd.read_csv(PROCESSED_DATA_PATH + f'y_test_{start_year}_TTS.csv', index_col=False)
    else:
        raise ValueError("TARGET must be either 'AttendanceTimeSeconds' or 'TravelTimeSeconds'")
    
    # Prepare time series data
    print("Preparing time series data...")
    X_test_ts, y_test_ts = prepare_time_series_data(X_test, y_test)
    print(f"✓ Test data shape: X={X_test_ts.shape}, y={y_test_ts.shape}")
    
    # Load SARIMAX model
    model_path = f"models/{SARIMAX_MODEL_NAME}"
    print(f"Loading SARIMAX model from: {model_path}")
    
    try:
        with open(model_path, 'rb') as f:
            sarimax_model, sarimax_features = pickle.load(f)
        print(f"✓ Model loaded successfully with {len(sarimax_features)} features")
        
    except FileNotFoundError:
        print(f"❌ Error: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return None
    
    # Generate comprehensive evaluation
    print("\nGenerating comprehensive SARIMAX evaluation...")
    evaluation_results = evaluate_sarimax_model(
        sarimax_model, 
        X_test_ts, 
        y_test_ts, 
        sarimax_features, 
        save_dir=REPORTS_DIR
    )
    
    # Save scores to JSON (similar to original script format)
    scores = {
        'SARIMAX Model Evaluation Metrics': {
            'MAE': float(evaluation_results['mae']),
            'RMSE': float(evaluation_results['rmse']),
            'R2': float(evaluation_results['r2'])
        },
        'evaluation_timestamp': datetime.now().isoformat(),
        'model_features': list(sarimax_features),  # Convert Index to list
        'test_samples': int(len(y_test_ts))
    }
    
    # Save JSON scores
    os.makedirs("models/scores", exist_ok=True)
    scores_path = f"models/scores/sarimax_scores_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(scores_path, 'w') as f:
        json.dump(scores, f, indent=2)
    
    print(f"📄 Scores saved to: {scores_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("SARIMAX MODEL EVALUATION SUMMARY")
    print("="*50)
    print(f"MAE: {evaluation_results['mae']:.2f} seconds ({evaluation_results['mae']/60:.2f} minutes)")
    print(f"RMSE: {evaluation_results['rmse']:.2f} seconds ({evaluation_results['rmse']/60:.2f} minutes)")
    print(f"R²: {evaluation_results['r2']:.4f}")
    
    if evaluation_results['r2'] < 0:
        print("⚠️  WARNING: Model performs worse than baseline mean prediction!")
    elif evaluation_results['r2'] < 0.3:
        print("📊 Model performance: Needs significant improvement")
    elif evaluation_results['r2'] < 0.7:
        print("📈 Model performance: Moderate, room for improvement")
    else:
        print("✅ Model performance: Good")
    
    return evaluation_results

if __name__ == "__main__":
    # Allow command line arguments for flexibility
    import sys
    
    start_year = int(sys.argv[1]) if len(sys.argv) > 1 else START_YEAR
    target = sys.argv[2] if len(sys.argv) > 2 else TARGET
    
    main(start_year, target)