## Import the required libraries for the program
from __future__ import annotations
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict
import numpy as np
import yaml

## Define the load configuration function for loading yaml configuration file
def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load project YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)

## Define the ensure directories function for checking the directories
def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create all required project directories idempotently."""
    for key in ("raw_dir", "interim_dir", "processed_dir", "models_dir", "reports_dir", "figures_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    for extra in ("notebooks", "tests", "dashboard"):
        Path(extra).mkdir(parents=True, exist_ok=True)

## Define the global seed function for seeding randomly for the libraries
def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

## Define the get logger function for getting the logs for the project
def get_logger(name: str = "flowcast") -> logging.Logger:
    """Configure a clean console and file logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger