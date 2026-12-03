"""
Time Series Prediction with Transformers

This package contains the implementation of a Transformer-based architecture
for Time Series Prediction (TSR) of chaotic dynamical systems.

Author: Friedrich Zeddies
Project: DST&ML Final Project - WS2024/25
"""

__version__ = "1.0.0"
__author__ = "Friedrich Zeddies"

# Import main modules for easy access
from .dataset import TransformerDataset
from .transformer_timeseries import TimeSeriesTransformer
from .positional_encoder import PositionalEncoder
from . import inference
from . import utils
from . import psd

__all__ = [
    "TransformerDataset",
    "TimeSeriesTransformer", 
    "PositionalEncoder",
    "inference",
    "utils",
    "psd"
]
