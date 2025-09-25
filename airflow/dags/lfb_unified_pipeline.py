from datetime import datetime, timedelta
import sys
import os
from airflow import DAG
from airflow.operators.python import PythonOperator
from dotenv import load_dotenv
import logging

load_dotenv()
logging.getLogger("mlflow").setLevel(logging.WARNING)


def check_data_updates():
    project_root = os.getenv('PROJECT_ROOT', os.path.join(os.path.dirname(__file__), '..', '..'))
    sys.path.insert(0, os.path.join(project_root, 'src', 'data'))
    
    try:
        from data_updater import check_and_update_data
        from make_dataset import main
    except ImportError as e:
        return False
    
    data_updated = check_and_update_data()
    
    if data_updated:
        START_YEAR = 2023
        main(START_YEAR)
    
    return data_updated


def run_data_prep(**context):
    project_root = os.getenv('PROJECT_ROOT', os.path.join(os.path.dirname(__file__), '..', '..'))
    os.chdir(project_root)
    
    sys.path.insert(0, os.path.join(project_root, 'src', 'data'))
    
    try:
        from prep_data import main
    except ImportError as e:
        return
    
    data_was_updated = context['task_instance'].xcom_pull(task_ids='check_data_updates')
    
    if data_was_updated:
        print("Data preparation: Data was updated, using fixed random seed (reproducible split)")
    else:
        print("Data preparation: No recent data update, using random train/test split")
    
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'
    main(START_YEAR, TARGET, use_fixed_seed=data_was_updated)
    print(f"Data prep completed for {TARGET}, fixed_seed={data_was_updated}")


def run_training():
    project_root = os.getenv('PROJECT_ROOT', os.path.join(os.path.dirname(__file__), '..', '..'))
    os.chdir(project_root)
    
    sys.path.insert(0, os.path.join(project_root, 'src', 'models'))
    
    try:
        from run_training import main as run_training_main
    except ImportError as e:
        print(f"Import error in run_training: {e}")
        return
    
    print("Starting complete training pipeline...")
    run_training_main()
    print("Complete training pipeline finished successfully")


def run_prediction():
    project_root = os.getenv('PROJECT_ROOT', os.path.join(os.path.dirname(__file__), '..', '..'))
    os.chdir(project_root)
    
    sys.path.insert(0, os.path.join(project_root, 'src', 'models'))
    
    try:
        from predict import main
    except ImportError as e:
        print(f"Import error in run_prediction: {e}")
        return
    
    START_YEAR = 2023
    TARGET = 'AttendanceTimeSeconds'
    main(START_YEAR, TARGET)
    print("Prediction completed")


def generate_and_store_predictions():
    import sys
    import os
    import subprocess
    import json
    
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
    except NameError:
        project_root = os.getcwd()
    
    subprocess_code = f"""
import sys
sys.path.insert(0, '{os.path.join(project_root, "src")}')
sys.path.insert(0, '{os.path.join(project_root, "src", "misc")}')

from models.prediction_engine import PredictionEngine
import json

try:
    engine = PredictionEngine('{project_root}')
    result = engine.generate_and_store_predictions(
        start_year=2023,
        target='AttendanceTimeSeconds',
        max_predictions=100
    )
    
    print("RESULT_START")
    print(json.dumps(result, default=str))
    print("RESULT_END")
    
except Exception as e:
    print(f"SUBPROCESS_ERROR: {{e}}")
    import traceback
    traceback.print_exc()
    raise
"""
    
    try:
        conda_python = '/Users/jansta/miniconda3/envs/lfb-env/bin/python'
        env = os.environ.copy()
        env['PYTHONPATH'] = f"{project_root}/src:{project_root}/src/misc"
        
        result = subprocess.run(
            [conda_python, '-c', subprocess_code],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            cwd=project_root
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"MLflow prediction failed in subprocess: {result.stderr}")
        
        output_lines = result.stdout.strip().split('\n')
        result_start = None
        result_end = None
        
        for i, line in enumerate(output_lines):
            if line == "RESULT_START":
                result_start = i + 1
            elif line == "RESULT_END":
                result_end = i
                break
        
        if result_start is not None and result_end is not None:
            result_json = '\n'.join(output_lines[result_start:result_end])
            prediction_result = json.loads(result_json)
            return prediction_result
        else:
            raise RuntimeError("Could not parse subprocess prediction result")
        
    except subprocess.TimeoutExpired:
        raise RuntimeError("MLflow prediction subprocess timeout")
    except Exception as e:
        raise
        result_end = None
        
        for i, line in enumerate(output_lines):
            if line == "RESULT_START":
                result_start = i + 1
            elif line == "RESULT_END":
                result_end = i
                break
        
        if result_start is not None and result_end is not None:
            result_json = '\n'.join(output_lines[result_start:result_end])
            prediction_result = json.loads(result_json)
            
            print(f"✅ Subprocess MLflow prediction completed!")
            print(f"   Generated: {prediction_result['data_info']['total_predictions']} predictions")
            print(f"   Stored: {prediction_result['data_info']['stored_predictions']} in database")
            print(f"   Model: {prediction_result['model_info']['name']} v{prediction_result['model_info']['version']}")
            
            return prediction_result
        else:
            print("❌ Could not parse subprocess result")
            print(f"   Full output: {result.stdout}")
            raise RuntimeError("Could not parse subprocess prediction result")
        
    except subprocess.TimeoutExpired:
        print("❌ Subprocess timed out after 10 minutes")
        raise RuntimeError("MLflow prediction subprocess timeout")
    except Exception as e:
        print(f"❌ Subprocess execution failed: {e}")
        raise


def log_pipeline_completion(**context):
    project_root = os.getenv('PROJECT_ROOT')
    
    data_was_updated = context['task_instance'].xcom_pull(task_ids='check_data_updates')
    
    log_msg = f"LFB Pipeline completed successfully at {datetime.now()}"
    if data_was_updated:
        log_msg += " - Data was updated, used fixed randomization"
    else:
        log_msg += " - No data update, used random train/test split"
    
    return log_msg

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
    'lfb_unified_pipeline',
    default_args=default_args,
    description='London Fire Brigade Unified ML Pipeline',
    schedule='0 * * * *',
    catchup=False,
    tags=['lfb', 'wdstf', 'unified', 'ml-pipeline'],
)

check_data_task = PythonOperator(
    task_id='check_updates_and_process_data',
    python_callable=check_data_updates,
    dag=dag,
)

prep_data_task = PythonOperator(
    task_id='prepare_data',
    python_callable=run_data_prep,
    dag=dag,
)

training_task = PythonOperator(
    task_id='run_training_pipeline',
    python_callable=run_training,
    dag=dag,
    execution_timeout=timedelta(minutes=60)
)

prediction_task = PythonOperator(
    task_id='run_prediction',
    python_callable=run_prediction,
    dag=dag,
)

store_predictions_task = PythonOperator(
    task_id='generate_and_store_predictions',
    python_callable=generate_and_store_predictions,
    dag=dag,
    execution_timeout=timedelta(minutes=15),  # Add timeout for prediction task
    pool='default_pool',  # Use default pool to manage resource usage
)

logging_task = PythonOperator(
    task_id='log_completion',
    python_callable=log_pipeline_completion,
    dag=dag,
)

check_data_task >> prep_data_task >> training_task >> prediction_task >> store_predictions_task >> logging_task