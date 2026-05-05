import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from tensorflow.keras.models import load_model

from src.preprocess import prepare_data
from src.utils import get_config, get_logger, resolve_path

logger = get_logger("predict")
config = get_config()


def load_trained_model():
    model_path = resolve_path(config["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"No model found at {model_path}. Run train.py first."
        )
    model = load_model(str(model_path))
    logger.info("Model loaded from %s", model_path)
    return model


def predict_test(stock: str | None = None) -> dict:
    stock = stock or config["default_stock"]
    data = prepare_data(stock)
    model = load_trained_model()

    raw_preds = model.predict(data["X_test"])
    predictions = data["scaler"].inverse_transform(raw_preds).flatten()
    actual = data["scaler"].inverse_transform(
        data["y_test"].reshape(-1, 1)
    ).flatten()

    rmse = float(np.sqrt(np.mean((predictions - actual) ** 2)))
    logger.info("Prediction RMSE for %s: %.4f", stock, rmse)

    seq_len = config["sequence_length"]
    test_dates = data["dates"][data["split_idx"] + seq_len :]
    min_len = min(len(predictions), len(actual), len(test_dates))
    test_dates = test_dates[:min_len]
    predictions = predictions[:min_len]
    actual = actual[:min_len]

    return {
        "dates": test_dates,
        "actual": actual,
        "predicted": predictions,
        "rmse": rmse,
        "stock": stock,
    }


def predict_future(stock: str | None = None, days: int = 7) -> dict:
    stock = stock or config["default_stock"]
    data = prepare_data(stock)
    model = load_trained_model()
    scaler = data["scaler"]
    seq_len = config["sequence_length"]

    close_scaled, _ = _scale_close(data["close"], scaler)
    seed = close_scaled[-seq_len:].reshape(1, seq_len, 1)

    future_preds = []
    current_input = seed.copy()

    for _ in range(days):
        pred = model.predict(current_input, verbose=0)
        future_preds.append(pred[0, 0])
        new_step = pred.reshape(1, 1, 1)
        current_input = np.concatenate([current_input[:, 1:, :], new_step], axis=1)

    future_prices = scaler.inverse_transform(
        np.array(future_preds).reshape(-1, 1)
    ).flatten()

    logger.info("Future %d-day forecast generated for %s", days, stock)
    return {"prices": future_prices.tolist(), "stock": stock, "days": days}


def _scale_close(close_values: np.ndarray, scaler):
    return scaler.transform(close_values.reshape(-1, 1)), scaler


if __name__ == "__main__":
    stock_arg = sys.argv[1] if len(sys.argv) > 1 else None
    result = predict_test(stock_arg)
    print(f"\n📈 {result['stock']} — Test RMSE: {result['rmse']:.4f}")
    print(f"   Predicted {len(result['predicted'])} data points\n")

    future = predict_future(stock_arg)
    print(f"🔮 Next {future['days']}-day forecast:")
    for i, price in enumerate(future["prices"], 1):
        print(f"   Day {i}: ${price:.2f}")
