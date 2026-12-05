#!/usr/bin/env bash
# We run this file from the top folder of your repository with: uv run bash run.sh
# Reads data/bakery.db, writes submission.csv.
set -euo pipefail

python -m src.pipeline data/bakery.db submission.csv
