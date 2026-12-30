"""Array aliases shared by every module."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
"""A matrix or vector of floats."""

LabelArray = NDArray[Any]
"""A vector of author labels (strings)."""
