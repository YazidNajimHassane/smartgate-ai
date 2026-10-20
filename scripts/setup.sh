#!/usr/bin/env bash
set -e

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install ultralytics opencv-python
echo "Environment ready. Activate it with: source venv/bin/activate"
