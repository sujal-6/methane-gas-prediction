"""Methane yield forecasting from crop anaerobic digestion (TCN / LSTM / RNN)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("methane-prediction")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

__all__ = ["__version__"]
