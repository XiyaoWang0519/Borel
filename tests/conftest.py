"""Make `gd` (the pybind11 package) and the oracle importable from the tests, and
define the shared device and torch-numerics fixtures (helpers: `tests/helpers.py`)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "python", ROOT / "oracle", ROOT):
    sys.path.insert(0, str(p))
# GD_PACKAGE_DIR: a side build of the `gd` package (python/CMakeLists.txt
# GD_PYTHON_OUTPUT_DIR) that takes precedence over python/gd.
if os.environ.get("GD_PACKAGE_DIR"):
    sys.path.insert(0, os.environ["GD_PACKAGE_DIR"])

import pytest  # noqa: E402

from tests.helpers import DEVICES, torch_mode  # noqa: E402

pytest.register_assert_rewrite("tests.support")


@pytest.fixture(params=DEVICES)
def device(request):
    """CPU, and CUDA where available (skipped otherwise)."""
    return request.param


@pytest.fixture
def single_thread():
    with torch_mode(threads=1):
        yield


@pytest.fixture
def deterministic():
    with torch_mode(deterministic=True):
        yield


@pytest.fixture
def no_tf32():
    with torch_mode(tf32=False):
        yield


@pytest.fixture
def exact_torch(single_thread, deterministic, no_tf32):
    """One thread, deterministic algorithms and no TF32, for bitwise path comparisons."""
