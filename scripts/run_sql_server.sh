#!/bin/bash
set -e

docker-compose up -d
docker ps

# Wait until pg_isready returns success inside the container
until docker exec pg_container pg_isready -U admin > /dev/null 2>&1; do
  sleep 1
done

docker exec -it pg_container psql -U admin -d movielens