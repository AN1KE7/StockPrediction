import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.preprocess import prepare_data
from src.utils import get_config, get_logger, resolve_path, ensure_dir

logger = get_logger("train")
config = get_config()


def build_model(input_shape: tuple) -> Sequential:
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    logger.info("Model compiled — %d parameters", model.count_params())
    return model


def train_model(stock: str | None = None):
    stock = stock or config["default_stock"]
    data = prepare_data(stock)

    model = build_model((data["X_train"].shape[1], 1))

    early_stop = EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    logger.info("Training on %s for up to %d epochs…", stock, config["epochs"])

    history = model.fit(
        data["X_train"],
        data["y_train"],
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    predictions = model.predict(data["X_test"])
    predictions = data["scaler"].inverse_transform(predictions)
    actual = data["scaler"].inverse_transform(data["y_test"].reshape(-1, 1))
    rmse = float(np.sqrt(np.mean((predictions - actual) ** 2)))
    logger.info("Test RMSE: %.4f", rmse)

    model_path = resolve_path(config["model_path"])
    ensure_dir(model_path.parent)
    model.save(str(model_path))
    logger.info("Model saved → %s", model_path)

    return model, history, rmse


if __name__ == "__main__":
    stock_arg = sys.argv[1] if len(sys.argv) > 1 else None
    train_model(stock_arg)
