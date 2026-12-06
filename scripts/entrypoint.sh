#!/bin/sh
set -e
python /app/scripts/bootstrap.py
exec "$@"
