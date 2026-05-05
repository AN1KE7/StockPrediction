import os
import logging
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_config() -> dict:
    return {
        "model_path": os.getenv("MODEL_PATH", "models/lstm_model.h5"),
        "data_path": os.getenv("DATA_PATH", "data/stock_data.csv"),
        "sequence_length": int(os.getenv("SEQUENCE_LENGTH", 60)),
        "epochs": int(os.getenv("EPOCHS", 10)),
        "batch_size": int(os.getenv("BATCH_SIZE", 32)),
        "default_stock": os.getenv("DEFAULT_STOCK", "AAPL"),
        "dash_port": int(os.getenv("DASH_PORT", 8050)),
        "dash_debug": os.getenv("DASH_DEBUG", "False").lower() == "true",
    }


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def resolve_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
