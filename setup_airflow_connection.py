import os
import subprocess
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get project root from environment
project_root = os.getenv('PROJECT_ROOT')

if not project_root:
    raise ValueError("PROJECT_ROOT not found in environment variables. Make sure .env file is created.")

os.environ['AIRFLOW_HOME'] = os.path.join(project_root, 'airflow')


print(f"Setting up Airflow connection for: {project_root}")

# Initialize Airflow database
print("Initializing Airflow database...")
subprocess.run(['airflow', 'db', 'migrate'], check=True)
print("Airflow database initialized")

# Use Airflow CLI to create connection
cmd = [
    'airflow', 'connections', 'add', 'we-didnt-start-the-fire',
    '--conn-type', 'fs',
    '--conn-description', 'WDSTF ML project root',
    '--conn-extra', f'{{"path": "{project_root}"}}'
]

try:
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("Connection 'we-didnt-start-the-fire' created successfully!")
    print(f"Path: {project_root}")
except subprocess.CalledProcessError as e:
    if "already exists" in e.stderr:
        print("Connection already exists, updating...")
        # Delete and recreate
        subprocess.run(['airflow', 'connections', 'delete', 'we-didnt-start-the-fire'], capture_output=True)
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("Connection updated successfully!")
    else:
        print(f"Error: {e.stderr}")
        raise