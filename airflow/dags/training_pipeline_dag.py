from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import os
from dotenv import load_dotenv
import logging
logging.getLogger("mlflow").setLevel(logging.WARNING)

load_dotenv()

def run_data_prep():
    project_root = os.getenv('PROJECT_ROOT')
    os.chdir(project_root)
    
    import sys
    sys.path.append(os.path.join(project_root, 'src', 'data'))
    
    from prep_data import main
    
    START_YEAR = 2021
    TARGET = 'AttendanceTimeSeconds'
    main(START_YEAR, TARGET)
    print(f"Data prep completed for {TARGET}")

def train_lgbm():
    project_root = os.getenv('PROJECT_ROOT')
    os.chdir(project_root)
    
    import sys
    sys.path.append(os.path.join(project_root, 'src', 'models'))
    
    from train_model import main
    
    START_YEAR = 2021
    TARGET = 'AttendanceTimeSeconds'
    main(START_YEAR, TARGET)
    print("LightGBM training completed")

def train_ensemble():
    project_root = os.getenv('PROJECT_ROOT')
    
    import sys
    sys.path.append(os.path.join(project_root, 'src', 'models'))
    sys.path.append(os.path.join(project_root, 'src', 'misc'))

    from train_model_ensemble import train_ensemble_single_target
    print("✅ Successfully imported train_ensemble_single_target")
    try:
        from src.misc.helper_functions import prepare_time_series_data
        print("✅ Successfully imported prepare_time_series_data")
    except ImportError as e:
        print(f"❌ Error importing prepare_time_series_data: {e}")  
    
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'
    xgb_model, sarimax_model, metrics_xgb, ensemble_metrics = train_ensemble_single_target(START_YEAR, TARGET)
    print("Ensemble training completed")

def register_models():
    project_root = os.getenv('PROJECT_ROOT')
    os.chdir(project_root)
    
    import sys
    sys.path.append(os.path.join(project_root, 'src', 'models'))
    
    from mlflow_helpers import register_best_model
    
    dummy_metrics = {"MAE": 100, "RMSE": 150, "R2": 0.8, "run_id": "dummy"}
    
    TARGET = 'AttendanceTimeSeconds'
    register_best_model(
        metrics_xgb=dummy_metrics,
        metrics_ensemble=dummy_metrics,
        TARGET=TARGET
    )
    print("Model registration completed")

def run_single_prediction():
    project_root = os.getenv('PROJECT_ROOT')
    os.chdir(project_root)
    
    import sys
    sys.path.append(os.path.join(project_root, 'src', 'models'))
    
    from predict import main
    
    START_YEAR = 2021
    TARGET = 'AttendanceTimeSeconds'
    main(START_YEAR, TARGET)
    print("Single prediction completed")

default_args = {
    'owner': 'wdstf-ml-team',
    'depends_on_past': False,
    'start_date': datetime(2025, 9, 21),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'lfb_training_pipeline',
    default_args=default_args,
    description='London Fire Brigade Training Pipeline',
    schedule='0 2,14 * * *',  # twice a day at 2am and 2pm
    catchup=False,
    tags=['lfb', 'wdstf','training'],
)

prep_task = PythonOperator(
    task_id='prepare_data',
    python_callable=run_data_prep,
    pool='default_pool', 
    dag=dag,
)


lgbm_task = PythonOperator(
    task_id='train_lgbm',
    python_callable=train_lgbm,
    dag=dag,
)

ensemble_task = PythonOperator(
    task_id='train_ensemble',
    python_callable=train_ensemble,
    dag=dag,
    execution_timeout=timedelta(minutes=45)
)

register_task = PythonOperator(
    task_id='register_best_model',
    python_callable=register_models,
    dag=dag,
)

predict_task = PythonOperator(
    task_id='single_prediction',
    python_callable=run_single_prediction,
    dag=dag,
)

prep_task >> [lgbm_task, ensemble_task] >> register_task >> predict_task