from train_model_ensemble import train_ensemble_single_target
#from mlops import register_best_model
from mlflow_helpers import register_best_model

def main():
    """Main training pipeline function"""
    START_YEAR = 2023
    TARGETS = ['AttendanceTimeSeconds', 'TravelTimeSeconds']

    # Loop through all targets if you want, here just first target as before
    TARGET = TARGETS[0]

    # Train proper ensemble (XGB + SARIMAX)
    xgb_model, sarimax_model, metrics_xgb, ensemble_metrics = train_ensemble_single_target(START_YEAR, TARGET)

    # Register best model (compare XGB vs ensemble)
    register_best_model(
        metrics_xgb=metrics_xgb,
        metrics_ensemble=ensemble_metrics,
        TARGET=TARGET
    )

    # # Optional: if you want to train for the second target as well
    # TARGET = TARGETS[1]
    # xgb_model, sarimax_model, metrics_xgb, ensemble_metrics = train_ensemble_single_target(START_YEAR, TARGET)

    # register_best_model(
    #     metrics_xgb=metrics_xgb,
    #     metrics_ensemble=ensemble_metrics,
    #     TARGET=TARGET
    # )

if __name__ == "__main__":
    main()
