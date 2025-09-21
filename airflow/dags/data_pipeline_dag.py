from datetime import datetime, timedelta
import sys
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.exceptions import AirflowSkipException
import os
from dotenv import load_dotenv

load_dotenv()

def run_make_dataset():
    """Run data update check and process data if updated"""
    project_root = os.getenv('PROJECT_ROOT')
    os.chdir(project_root)
    
    sys.path.append(os.path.join(project_root, 'src', 'data'))
    
    from data_updater import check_and_update_data
    from make_dataset import main
    
    # Use your data_updater function
    data_updated = check_and_update_data()
    
    if data_updated:
        START_YEAR = 2021
        main(START_YEAR)
        print(f"Data was updated - processing completed for year {START_YEAR}")
    else:
        print("No data updates detected")
    
    return data_updated

def conditional_trigger(**context):
    """Only trigger training if data was updated"""
    data_updated = context['task_instance'].xcom_pull(task_ids='check_and_process_data')
    
    if not data_updated:
        raise AirflowSkipException("No data update - skipping training trigger")
    
    print("Data was updated - triggering training pipeline")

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
    'lfb_data_pipeline',
    default_args=default_args,
    description='London Fire Brigade ML Data Pipeline',
    schedule='0 */4 * * *',  # every 4 hours
    catchup=False,
    tags=['lfb', 'wdstf', 'data-processing'],
)

# Check for data updates and process if needed
check_and_process_task = PythonOperator(
    task_id='check_and_process_data',
    python_callable=run_make_dataset,
    dag=dag,
)

# Conditional trigger based on data update result
conditional_trigger_task = PythonOperator(
    task_id='conditional_trigger',
    python_callable=conditional_trigger,
    dag=dag,
)

# Trigger training DAG
trigger_training_task = TriggerDagRunOperator(
    task_id='trigger_training',
    trigger_dag_id='lfb_training_pipeline',
    wait_for_completion=False,
    dag=dag,
)

# Flow: check data -> conditional trigger -> training
check_and_process_task >> conditional_trigger_task >> trigger_training_task