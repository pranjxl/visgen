#!/usr/bin/env bash
# Render build: install, static files, database migrations, text encoder download.
set -o errexit

pip install --upgrade pip
pip install -r requirements.txt
python manage.py collectstatic --no-input
python manage.py migrate --no-input
python manage.py fetch_encoder
