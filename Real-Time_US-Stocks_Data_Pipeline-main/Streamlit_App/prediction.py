# ============================================================
# prediction.py
# Local Stock Prediction using Saved Per-Ticker Models
# ============================================================

from pathlib import Path
from io import BytesIO
import os
import re
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import joblib
import pyarrow.parquet as pq
from minio import Minio
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models" / "Huber"
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "stocks")


# ============================================================
# Configuration
# ============================================================

WINDOW_SIZE = 20
HORIZON = 5


# ============================================================
# Exact scaler used during training
# ============================================================

class TrainOnlyScaler:

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x):

        self.mean_ = x.mean(
            axis=0,
            keepdims=True
        )

        self.std_ = x.std(
            axis=0,
            keepdims=True
        )

        self.std_ = np.where(
            self.std_ < 1e-8,
            1.0,
            self.std_
        )

        return self

    def transform(self, x):

        return (
            x - self.mean_
        ) / self.std_

    def inverse(self, x_scaled, col=0):

        return (
            x_scaled * self.std_[0, col]
            + self.mean_[0, col]
        )


# ============================================================
# Fix old notebook pickle
# ============================================================

setattr(
    sys.modules["__main__"],
    "TrainOnlyScaler",
    TrainOnlyScaler
)


# ============================================================
# MinIO data access
# ============================================================

def get_minio_client() -> Minio:
    endpoint_url = urlparse(
        MINIO_ENDPOINT
        if "://" in MINIO_ENDPOINT
        else f"http://{MINIO_ENDPOINT}"
    )
    if not endpoint_url.netloc:
        raise ValueError(f"Invalid MINIO_ENDPOINT: {MINIO_ENDPOINT}")

    return Minio(
        endpoint_url.netloc,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=endpoint_url.scheme == "https",
    )


# ============================================================
# Get stock history from MinIO Parquet
# ============================================================

def get_stock_history(
    ticker: str
) -> pd.DataFrame:

    ticker = ticker.upper().strip()

    client = get_minio_client()
    prefix = f"clean/ticker={ticker}/"
    objects = sorted(
        item.object_name
        for item in client.list_objects(
            MINIO_BUCKET,
            prefix=prefix,
            recursive=True,
        )
        if item.object_name.endswith(".parquet")
        and ".spark-staging-" not in item.object_name
    )
    if not objects:
        raise FileNotFoundError(
            f"No Parquet history found for {ticker} in "
            f"s3://{MINIO_BUCKET}/{prefix}. Run the Kafka-to-MinIO "
            "streaming pipeline and confirm this ticker is present."
        )

    frames = []
    for object_name in objects:
        response = client.get_object(MINIO_BUCKET, object_name)
        try:
            parquet_bytes = response.read()
        finally:
            response.close()
            response.release_conn()

        table = pq.read_table(BytesIO(parquet_bytes))
        missing_columns = {"date", "close", "volume"} - set(table.column_names)
        if missing_columns:
            raise ValueError(
                f"Parquet object {object_name} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        frame = table.select(["date", "close", "volume"]).to_pandas()
        frame["ticker"] = ticker
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "date": "Date",
            "close": "Close",
            "volume": "Volume",
        }
    )
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = (
        df.dropna(subset=["Date", "Close", "Volume"])
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError(f"MinIO contains no usable price history for {ticker}.")
    return df


def evaluate_ticker(ticker: str) -> dict:
    ticker = ticker.upper().strip()
    if not re.fullmatch(r"[A-Z]{1,5}", ticker):
        raise ValueError("Invalid ticker symbol.")

    history = get_stock_history(ticker)
    work = history.copy()
    work["log_volume"] = np.log1p(work["Volume"].clip(lower=0))
    work["return_1d"] = work["Close"].pct_change()
    work = work.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["Date", "Close", "return_1d", "log_volume"]
    ).reset_index(drop=True)

    if len(work) < WINDOW_SIZE + HORIZON + 40:
        raise ValueError(
            f"Not enough history to train and evaluate {ticker}: "
            f"found {len(work)} usable rows; at least "
            f"{WINDOW_SIZE + HORIZON + 40} are required."
        )

    prices = work["Close"].to_numpy(dtype=np.float64)
    features_raw = work[["return_1d", "log_volume"]].to_numpy(dtype=np.float64)
    dates = work["Date"].to_numpy()
    train_end = int(len(work) * 0.70)
    validation_end = int(len(work) * 0.85)

    samples = []
    for end_index in range(WINDOW_SIZE - 1, len(work) - HORIZON):
        target_index = end_index + HORIZON
        samples.append(
            (
                end_index,
                target_index,
                features_raw[end_index - WINDOW_SIZE + 1:end_index + 1],
                (prices[target_index] - prices[end_index])
                / max(prices[end_index], 1e-12),
            )
        )

    train_samples = [sample for sample in samples if sample[1] < train_end]
    test_samples = [sample for sample in samples if sample[0] >= validation_end]
    if len(train_samples) < 40 or len(test_samples) < 5:
        raise ValueError(
            f"Not enough chronological train/test windows for {ticker} "
            f"(train={len(train_samples)}, test={len(test_samples)})."
        )

    scaler = TrainOnlyScaler().fit(features_raw[:train_end])
    x_train = np.asarray(
        [scaler.transform(sample[2]).reshape(-1) for sample in train_samples],
        dtype=np.float64,
    )
    x_test = np.asarray(
        [scaler.transform(sample[2]).reshape(-1) for sample in test_samples],
        dtype=np.float64,
    )
    y_train = np.asarray([sample[3] for sample in train_samples])
    y_test = np.asarray([sample[3] for sample in test_samples])
    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-8:
        y_std = 1.0

    model = HuberRegressor(epsilon=1.35, alpha=0.001, max_iter=500)
    model.fit(x_train, (y_train - y_mean) / y_std)
    y_pred = model.predict(x_test) * y_std + y_mean
    true_directions = np.sign(y_test)
    direction_mask = true_directions != 0
    test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    naive_rmse = float(np.sqrt(mean_squared_error(y_test, np.zeros_like(y_test))))

    return {
        "ticker": ticker,
        "model": "Huber",
        "train_samples": len(train_samples),
        "test_samples": len(test_samples),
        "test_start": pd.Timestamp(dates[test_samples[0][1]]).strftime("%Y-%m-%d"),
        "test_end": pd.Timestamp(dates[test_samples[-1][1]]).strftime("%Y-%m-%d"),
        "rmse": test_rmse,
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "dir_acc": (
            float(
                (
                    np.sign(y_pred[direction_mask])
                    == true_directions[direction_mask]
                ).mean()
            )
            if direction_mask.any()
            else float("nan")
        ),
        "naive_rmse": naive_rmse,
        "rmse_vs_naive_pct": (
            100.0 * (naive_rmse - test_rmse) / naive_rmse
            if naive_rmse > 0
            else float("nan")
        ),
    }


# ============================================================
# Prepare latest 20 days
# ============================================================

def prepare_prediction_features(
    df: pd.DataFrame
):

    if len(df) < WINDOW_SIZE + 1:

        raise ValueError(
            f"Not enough stock history. "
            f"Need at least {WINDOW_SIZE + 1} "
            f"rows but found {len(df)}."
        )

    work = df.copy()

    # --------------------------------------------------------
    # EXACTLY like training
    # --------------------------------------------------------

    work["log_volume"] = np.log1p(
        work["Volume"]
        .fillna(
            work["Volume"].median()
        )
    )

    work["return_1d"] = (
        work["Close"].pct_change()
    )

    work = work.dropna(
        subset=[
            "return_1d",
            "log_volume"
        ]
    ).reset_index(
        drop=True
    )

    if len(work) < WINDOW_SIZE:

        raise ValueError(
            f"Not enough valid rows after "
            f"feature calculation. "
            f"Need {WINDOW_SIZE}, "
            f"found {len(work)}."
        )

    # Latest 20 rows
    latest = work.tail(
        WINDOW_SIZE
    ).copy()

    features_raw = latest[
        [
            "return_1d",
            "log_volume"
        ]
    ].to_numpy(
        dtype=np.float64
    )

    return latest, features_raw


# ============================================================
# Load model + metadata
# ============================================================

def load_ticker_model(
    ticker: str
):

    ticker = ticker.upper().strip()

    model_path = (
        MODELS_DIR
        / f"{ticker}.joblib"
    )

    meta_path = (
        MODELS_DIR
        / f"{ticker}_meta.joblib"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found:\n"
            f"{model_path}"
        )

    if not meta_path.exists():

        raise FileNotFoundError(
            f"Metadata not found:\n"
            f"{meta_path}"
        )

    model = joblib.load(
        model_path
    )

    meta = joblib.load(
        meta_path
    )

    return model, meta


# ============================================================
# Main prediction function
# ============================================================

def predict_ticker(
    ticker: str
):

    ticker = ticker.upper().strip()

    if not re.fullmatch(
        r"[A-Z]{1,5}",
        ticker
    ):

        raise ValueError(
            "Invalid ticker symbol."
        )

    # --------------------------------------------------------
    # 1. Load saved model
    # --------------------------------------------------------

    model, meta = load_ticker_model(
        ticker
    )

    # --------------------------------------------------------
    # 2. Get historical data from Chroma
    # --------------------------------------------------------

    history = get_stock_history(
        ticker
    )

    # --------------------------------------------------------
    # 3. Build exact training features
    # --------------------------------------------------------

    latest, features_raw = (
        prepare_prediction_features(
            history
        )
    )

    # --------------------------------------------------------
    # 4. Load training scaler
    # --------------------------------------------------------

    feat_scaler = meta[
        "feat_scaler"
    ]

    y_mean = float(
        meta["y_mean"]
    )

    y_std = float(
        meta["y_std"]
    )

    # --------------------------------------------------------
    # 5. Apply EXACT feature scaling
    # --------------------------------------------------------

    features_scaled = (
        feat_scaler.transform(
            features_raw
        )
    )

    # --------------------------------------------------------
    # 6. Flatten exactly like classical models
    #
    # Training:
    #
    # (20, 2) -> (1, 40)
    # --------------------------------------------------------

    X = features_scaled.reshape(
        1,
        WINDOW_SIZE * 2
    )

    # --------------------------------------------------------
    # 7. Model prediction
    # --------------------------------------------------------

    predicted_scaled = model.predict(
        X
    )

    predicted_scaled = float(
        np.asarray(
            predicted_scaled
        ).reshape(-1)[0]
    )

    # --------------------------------------------------------
    # 8. Inverse target scaling
    #
    # Training:
    #
    # y_scaled = (return - y_mean) / y_std
    #
    # Therefore:
    #
    # return = prediction * y_std + y_mean
    # --------------------------------------------------------

    predicted_return = (
        predicted_scaled * y_std
        + y_mean
    )

    # --------------------------------------------------------
    # 9. Current/latest price
    # --------------------------------------------------------

    current_price = float(
        latest.iloc[-1]["Close"]
    )

    latest_date = (
        latest.iloc[-1]["Date"]
    )

    # --------------------------------------------------------
    # 10. Implied future price
    # --------------------------------------------------------

    predicted_price = (
        current_price
        * (1.0 + predicted_return)
    )

    # --------------------------------------------------------
    # 11. Direction
    # --------------------------------------------------------

    if predicted_return > 0:

        direction = "UP"

    elif predicted_return < 0:

        direction = "DOWN"

    else:

        direction = "FLAT"

    # --------------------------------------------------------
    # 12. Result
    # --------------------------------------------------------

    result = {

        "ticker": ticker,

        "model": "Huber",

        "latest_date": (
            latest_date.strftime(
                "%Y-%m-%d"
            )
        ),

        "current_price": (
            current_price
        ),

        "predicted_return": (
            float(predicted_return)
        ),

        "predicted_return_pct": (
            float(
                predicted_return * 100
            )
        ),

        "predicted_price": (
            float(predicted_price)
        ),

        "direction": direction,

        "horizon_days": HORIZON,

        "window_days": WINDOW_SIZE,

        "rows_used": WINDOW_SIZE,

        "history_rows_available": len(
            history
        ),
    }

    return result


# ============================================================
# Pretty standalone test
# ============================================================

if __name__ == "__main__":

    ticker = input(
        "Enter ticker: "
    ).strip().upper()

    try:

        result = predict_ticker(
            ticker
        )

        print(
            "\n"
            + "=" * 60
        )

        print(
            f"Ticker: "
            f"{result['ticker']}"
        )

        print(
            f"Model: "
            f"{result['model']}"
        )

        print(
            f"Latest date: "
            f"{result['latest_date']}"
        )

        print(
            f"Current price: "
            f"${result['current_price']:.2f}"
        )

        print(
            f"Predicted 5-day return: "
            f"{result['predicted_return_pct']:.2f}%"
        )

        print(
            f"Implied future price: "
            f"${result['predicted_price']:.2f}"
        )

        print(
            f"Direction: "
            f"{result['direction']}"
        )

        print(
            f"Rows used: "
            f"{result['rows_used']}"
        )

        print(
            "=" * 60
        )

    except Exception as e:

        print(
            "\nERROR:"
        )

        print(e)