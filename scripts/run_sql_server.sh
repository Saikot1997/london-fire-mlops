#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/../"
source "$PROJECT_DIR/.env"

set -e

docker-compose up -d db
docker-compose up -d pgadmin
docker ps

# Wait until pg_isready returns success inside the container
until docker exec pg_container pg_isready -U admin > /dev/null 2>&1; do
  sleep 1
done

docker exec -it pg_container psql -U admin -d movielens