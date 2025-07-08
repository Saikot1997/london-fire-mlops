import os
import sys
import datetime
import pathlib
import urllib.request
import zipfile
from dotenv import load_dotenv

load_dotenv()
MOVIELENS_DATASET = os.getenv("MOVIELENS_DATASET", "ml-latest-small")

def download_raw_data():
    # Determine absolute path to data/raw/ relative to this script
    script_path = pathlib.Path(__file__).resolve()
    project_path = script_path.parent.parent.parent
    raw_dir = project_path.joinpath('data', 'raw')
    print(script_path.parent.parent.parent)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Dataset settings
    datasets = [MOVIELENS_DATASET]  # ["ml-latest-small", "ml-20m", "ml-latest"]
    source_url = "https://files.grouplens.org/datasets/movielens/"

    # Timestamp for logging/optional use
    now = datetime.datetime.utcnow()
    iso_time = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    save_time = now.strftime("%Y%m%d_%H%M")
    # print(iso_time)

    # Download logic
    for ds in datasets:
        ds_path = raw_dir / ds
        zip_path = raw_dir / f"{ds}.zip"

        # if ds_path.exists():
        #     print(f"Directory {ds_path} already exists. No download necessary.")
        #     continue

        print(f"Downloading {ds}.zip ...")
        url = f"{source_url}{ds}.zip"
        urllib.request.urlretrieve(url, zip_path)

        print(f"Unzipping {zip_path} ...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)

        print(f"Removing {zip_path} ...")
        zip_path.unlink()

if __name__ == "__main__":
    download_raw_data()