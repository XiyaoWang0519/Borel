#!/bin/sh
# Build in a clean Linux release directory. No system changes or service startup.
set -eu
cd "$(dirname "$0")/../.."
python3 -m venv .venv
py=.venv/bin/python
"$py" -m pip install 'torch>=2.9,<3' --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install 'pybind11>=2.12' 'numpy>=1.26' 'waitress==3.0.2'
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/$py"
cmake --build build --target _gd_core -j 2
PYTHONPATH=python:. "$py" -m play.public --help
