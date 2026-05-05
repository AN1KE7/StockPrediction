import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.utils import get_config, get_logger, resolve_path

logger = get_logger("preprocess")
config = get_config()


def load_data(stock: str | None = None) -> pd.DataFrame:
    csv_path = resolve_path(config["data_path"])
    logger.info("Loading data from %s", csv_path)

    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values(["Stock", "Date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    if stock:
        df = df.loc[df["Stock"] == stock].reset_index(drop=True)
        logger.info("Filtered to %s — %d rows", stock, len(df))

    return df


def get_available_stocks() -> list[str]:
    csv_path = resolve_path(config["data_path"])
    df = pd.read_csv(csv_path, usecols=["Stock"])
    return sorted(df["Stock"].unique().tolist())


def create_scaler() -> MinMaxScaler:
    return MinMaxScaler(feature_range=(0, 1))


def scale_series(series: np.ndarray, scaler: MinMaxScaler, fit: bool = True):
    data = series.reshape(-1, 1)
    if fit:
        scaled = scaler.fit_transform(data)
    else:
        scaled = scaler.transform(data)
    return scaled, scaler


def create_sequences(data: np.ndarray, seq_len: int | None = None):
    seq_len = seq_len or config["sequence_length"]
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len : i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def prepare_data(stock: str | None = None, train_ratio: float = 0.8):
    stock = stock or config["default_stock"]
    df = load_data(stock)
    close_values = df["Close"].values

    scaler = create_scaler()
    scaled, scaler = scale_series(close_values, scaler, fit=True)

    split_idx = int(len(scaled) * train_ratio)
    train_data = scaled[:split_idx]
    test_data = scaled[split_idx - config["sequence_length"] :]

    X_train, y_train = create_sequences(train_data)
    X_test, y_test = create_sequences(test_data)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    logger.info(
        "Data ready — train: %d samples, test: %d samples",
        X_train.shape[0],
        X_test.shape[0],
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "dates": df["Date"].values,
        "close": close_values,
        "split_idx": split_idx,
        "stock": stock,
    }
