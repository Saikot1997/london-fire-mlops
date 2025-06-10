#!/bin/bash
set -e

docker container stop pg_container pgadmin4_container
docker container rm pg_container pgadmin4_container
docker ps