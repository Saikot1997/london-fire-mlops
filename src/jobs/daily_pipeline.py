# daily_pipeline.py

import sys
from pathlib import Path
import datetime
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data import update_database
from src.models import experiment_svd_gridsearch


def daily_pipeline():
    """
    Main function to run the daily pipeline.
    This function downloads raw data and updates the database.
    """
    print("----------------------------")
    print("    " + str(datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")))
    print("----------------------------")
    print("Starting daily pipeline...")

    print("Downloading raw data and updating database with new data...")
    update_database.main()
    
    print("Starting hyperparameter tuning...")
    experiment_svd_gridsearch.main()

    print("Daily pipeline completed successfully.\n")
    

if __name__ == "__main__":
    daily_pipeline()