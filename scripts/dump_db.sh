#!/bin/bash
set -e

# Ensure target directory exists
mkdir -p data/db

echo "Dumping database 'movielens' ..."
docker exec -t pg_container pg_dump -U admin -d movielens > data/db/movielens.sql
echo "Dump completed: data/raw/movielens.sql"