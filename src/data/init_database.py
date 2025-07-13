import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pathlib import Path
import os
import bcrypt
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.data.db_utils import get_engine, connect_db
from src.data.update_database import create_tables, update_database, add_test_users
from dotenv import load_dotenv

load_dotenv()
MOVIELENS_DATASET = os.getenv("MOVIELENS_DATASET", "ml-latest-small")
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / MOVIELENS_DATASET


def delete_tables(conn):
    with conn.cursor() as cur:
        print("Dropping existing tables (if any)...")
        cur.execute("""
            DROP TABLE IF EXISTS moviegenres CASCADE;
            DROP TABLE IF EXISTS ratings CASCADE;
            DROP TABLE IF EXISTS users CASCADE;
            DROP TABLE IF EXISTS tags CASCADE;
            DROP TABLE IF EXISTS links CASCADE;
            DROP TABLE IF EXISTS genres CASCADE;
            DROP TABLE IF EXISTS movies CASCADE;
        """)

def main():
    print("Connecting to database ...")
    
    with connect_db() as conn:
        delete_tables(conn)
        create_tables(conn)
        update_database(conn, data_path=DATA_PATH)
        add_test_users(conn)


if __name__ == "__main__":
    main()
