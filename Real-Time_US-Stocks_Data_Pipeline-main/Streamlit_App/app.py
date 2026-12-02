# ============================================================
# Stock AI Assistant
# RAG + ML Prediction + Model Performance
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path
from streamlit_autorefresh import st_autorefresh
import psycopg2
import plotly.graph_objects as go
import plotly.express as px


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Stock AI Assistant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Refresh the dashboard once every minute so it re-reads the latest MinIO
# clean data and analytics added by the pipeline.
st_autorefresh(interval=60 * 1000, key="minute-dashboard-refresh")


# ============================================================
# Live PostgreSQL batch dashboard
# ============================================================

@st.cache_data(ttl=60, show_spinner=False)
def load_streaming_batches(limit: int = 500) -> pd.DataFrame:
    connection = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "stocks_analytics"),
        user=os.getenv("POSTGRES_USER", "stocks"),
        password=os.getenv("POSTGRES_PASSWORD", "stocks123"),
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    ticker,
                    window_date,
                    window_start,
                    window_end,
                    avg_close,
                    total_volume,
                    event_count
                FROM streaming_window_summary
                ORDER BY window_start DESC, ticker
                LIMIT %s
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            columns = [
                "ticker",
                "window_date",
                "window_start",
                "window_end",
                "avg_close",
                "total_volume",
                "event_count",
            ]
            return pd.DataFrame(rows, columns=columns)
    finally:
        connection.close()


@st.cache_data(ttl=60, show_spinner=False)
def load_analytics_table(table: str) -> pd.DataFrame:
    allowed_tables = {
        "stock_summary",
        "price_volatility",
        "top_performers",
        "volume_leaders",
    }
    if table not in allowed_tables:
        raise ValueError("Table is not available to the dashboard.")

    connection = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "stocks_analytics"),
        user=os.getenv("POSTGRES_USER", "stocks"),
        password=os.getenv("POSTGRES_PASSWORD", "stocks123"),
    )
    try:
        return pd.read_sql_query(
            f'SELECT * FROM "{table}"',
            connection,
        )
    finally:
        connection.close()


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

METRICS_PATH = BASE_DIR / "metrics_all_models.csv"
WALK_FORWARD_PATH = BASE_DIR / "walk_forward.csv"


# ============================================================
# Imports
# ============================================================

import prediction
from prediction import evaluate_ticker, predict_ticker

# Fix for metadata files created in Kaggle
# where TrainOnlyScaler was stored under __main__
import __main__

__main__.TrainOnlyScaler = prediction.TrainOnlyScaler


# ============================================================
# Styling
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #777;
        margin-bottom: 1.5rem;
    }

    .prediction-box {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #ddd;
        margin-top: 1rem;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
    }

    [data-testid="stHeader"], [data-testid="stToolbar"] {
        background: rgba(14, 17, 23, 0.95);
    }

    [data-testid="stSidebar"] {
        background-color: #20232a;
    }

    h1, h2, h3, p, span, label {
        color: #f5f7fa;
    }

    /* ========================================================
       BIG TABS
       ======================================================== */

    button[data-baseweb="tab"] {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        padding: 0.8rem 1.8rem !important;
        min-height: 55px !important;
    }

    button[data-baseweb="tab"] p {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Header
# ============================================================

st.markdown(
    '<div class="main-title">📈 Stock AI Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Hybrid Stock Analysis System using RAG, Machine Learning,
    and historical market data.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    ticker = st.text_input(
        "Stock Ticker",
        value="AACG",
        max_chars=5,
        help="Example: AACG, AAPL, MSFT",
    ).strip().upper()

    st.divider()

    st.subheader("System Status")

    chroma_path = BASE_DIR / "chroma_db"

    if chroma_path.exists():
        st.success("🟢 ChromaDB: Connected")
    else:
        st.info("ℹ️ ChromaDB is only needed for RAG chat; ML uses MinIO.")

    models_path = BASE_DIR / "models" / "Huber"

    if models_path.exists():
        st.success("🟢 ML Models: Available")
    else:
        st.error("🔴 ML Models: Not Found")

    if METRICS_PATH.exists():
        try:
            ml_metrics_count = len(pd.read_csv(METRICS_PATH))
            st.success(f"🟢 ML Metrics: Available ({ml_metrics_count:,} rows)")
        except Exception:
            st.warning("🟡 ML Metrics: Invalid CSV")
    else:
        st.warning("🟡 ML Metrics: Not Found")

    st.divider()

    st.caption(
        "Prediction model: Huber Regressor"
    )

    st.caption(
        "Forecast horizon: 5 trading days"
    )

    st.caption(
        "Input window: 20 trading days"
    )


# ============================================================
# Tabs
# ============================================================

tab_batch, tab_chat, tab_prediction, tab_ml = st.tabs(
    [
        "⚡ Live Batch Dashboard",
        "💬 Chat / RAG",
        "🤖 Prediction",
        "📊 ML Performance",
    ]
)


# ============================================================
# TAB 1 — LIVE 1-MINUTE BATCH DASHBOARD
# ============================================================

with tab_batch:

    st.header("📊 US Stocks Analytics")
    st.caption("Live Spark batches and PostgreSQL analytics")

    overview_tab, deep_dive_tab, volatility_tab = st.tabs(
        [
            "Market Overview",
            "Ticker Deep-Dive",
            "Volume & Volatility",
        ]
    )

    try:
        batches = load_streaming_batches()
        stock_summary = load_analytics_table("stock_summary")
        volatility = load_analytics_table("price_volatility")
        top_performers = load_analytics_table("top_performers")
        volume_leaders = load_analytics_table("volume_leaders")

        if not batches.empty:
            batches["window_start"] = pd.to_datetime(
                batches["window_start"],
                utc=True,
            )

        with overview_tab:
            if batches.empty:
                st.warning("No live batch data yet. Trigger the Airflow DAG.")

            total_tickers = (
                stock_summary["ticker"].nunique()
                if not stock_summary.empty
                else 0
            )
            total_volume = (
                pd.to_numeric(stock_summary["total_volume"], errors="coerce").sum()
                if "total_volume" in stock_summary
                else 0
            )
            if total_volume == 0 and not batches.empty:
                total_volume = pd.to_numeric(
                    batches["total_volume"],
                    errors="coerce",
                ).sum()
            latest_window = (
                batches["window_start"].max()
                if not batches.empty
                else None
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tracked tickers", f"{total_tickers:,}")
            m2.metric("Latest batch", latest_window.strftime("%H:%M") if latest_window is not None else "No data")
            m3.metric("Batch events", f"{int(pd.to_numeric(batches['event_count'], errors='coerce').sum()) if not batches.empty else 0:,}")
            m4.metric("Total volume", f"{total_volume:,.0f}")

            c1, c2 = st.columns([1.4, 1])
            with c1:
                st.subheader("Top gainers")
                if not top_performers.empty and "ticker" in top_performers:
                    gainers = top_performers.nlargest(10, "pct_change")
                elif not batches.empty:
                    first_last = (
                        batches.sort_values("window_start")
                        .groupby("ticker", as_index=False)
                        .agg(first_close=("avg_close", "first"), last_close=("avg_close", "last"))
                    )
                    first_last["pct_change"] = (
                        (first_last["last_close"] - first_last["first_close"])
                        / first_last["first_close"].replace(0, pd.NA)
                        * 100
                    )
                    gainers = first_last.nlargest(10, "pct_change")
                else:
                    gainers = pd.DataFrame()

                if not gainers.empty:
                    fig = px.bar(
                        gainers,
                        x="pct_change",
                        y="ticker",
                        orientation="h",
                        color="pct_change",
                        color_continuous_scale=["#8CC2FF", "#1F77B4"],
                    )
                    fig.update_layout(
                        height=360,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#F5F7FA"),
                        coloraxis_showscale=False,
                        yaxis={"categoryorder": "total ascending"},
                        margin=dict(l=20, r=20, t=20, b=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with c2:
                st.subheader("Latest 1-minute batches")
                if not batches.empty:
                    latest = batches["window_start"].max()
                    latest_rows = batches[batches["window_start"] == latest]
                    st.dataframe(
                        latest_rows[
                            ["ticker", "avg_close", "total_volume", "event_count"]
                        ].sort_values("event_count", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                    )

        with deep_dive_tab:
            tickers = (
                stock_summary["ticker"].dropna().astype(str).unique().tolist()
                if not stock_summary.empty
                else sorted(batches["ticker"].dropna().astype(str).unique().tolist())
            )
            selected = st.selectbox(
                "Select ticker",
                tickers,
                index=tickers.index(ticker) if ticker in tickers else 0,
                key="batch-ticker",
            ) if tickers else None

            if selected:
                ticker_summary = stock_summary[
                    stock_summary["ticker"].astype(str) == selected
                ]
                ticker_batches = (
                    batches[batches["ticker"].astype(str) == selected]
                    .sort_values("window_start")
                )

                avg_close = (
                    float(ticker_summary.iloc[0]["avg_close"])
                    if not ticker_summary.empty and "avg_close" in ticker_summary
                    else (
                        float(ticker_batches["avg_close"].iloc[-1])
                        if not ticker_batches.empty
                        else 0
                    )
                )
                total_volume = (
                    float(ticker_summary.iloc[0]["total_volume"])
                    if not ticker_summary.empty and "total_volume" in ticker_summary
                    else (
                        float(ticker_batches["total_volume"].sum())
                        if not ticker_batches.empty
                        else 0
                    )
                )

                d1, d2, d3 = st.columns(3)
                d1.metric("Average close", f"${avg_close:,.2f}")
                d2.metric("Total volume", f"{total_volume:,.0f}")
                d3.metric(
                    "Batches",
                    f"{ticker_batches['window_start'].nunique() if not ticker_batches.empty else 0:,}",
                )

                if not ticker_batches.empty:
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=ticker_batches["window_start"],
                            y=ticker_batches["avg_close"],
                            mode="lines+markers",
                            name="Average close",
                            line=dict(color="#1F77B4", width=3),
                        )
                    )
                    fig.update_layout(
                        height=430,
                        title=f"{selected} 1-Minute Average Close",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=20, r=20, t=50, b=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.subheader("Recent ticker batches")
                st.dataframe(
                    ticker_batches[
                        ["window_start", "window_end", "avg_close", "total_volume", "event_count"]
                    ].sort_values("window_start", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )

        with volatility_tab:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Highest volatility")
                if not volatility.empty:
                    high = volatility.nlargest(15, "close_stddev")
                elif not batches.empty:
                    high = (
                        batches.groupby("ticker", as_index=False)["avg_close"]
                        .std()
                        .rename(columns={"avg_close": "close_stddev"})
                        .dropna(subset=["close_stddev"])
                        .nlargest(15, "close_stddev")
                    )
                else:
                    high = pd.DataFrame()

                if not high.empty:
                    fig = px.bar(
                        high,
                        x="close_stddev",
                        y="ticker",
                        orientation="h",
                        color="close_stddev",
                        color_continuous_scale=["#FFD39B", "#F28E2B"],
                    )
                    fig.update_layout(
                        height=390,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#F5F7FA"),
                        coloraxis_showscale=False,
                        yaxis={"categoryorder": "total ascending"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with c2:
                st.subheader("Most traded stocks")
                if not volume_leaders.empty:
                    traded = volume_leaders.nlargest(15, "total_volume")
                    fig = px.bar(
                        traded,
                        x="total_volume",
                        y="ticker",
                        orientation="h",
                        color="total_volume",
                        color_continuous_scale=["#A3D9A5", "#59A14F"],
                    )
                    fig.update_layout(
                        height=390,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#F5F7FA"),
                        coloraxis_showscale=False,
                        yaxis={"categoryorder": "total ascending"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Recent batch activity")
            if not batches.empty:
                batch_volume = (
                    batches.groupby("ticker", as_index=False)["event_count"]
                    .sum()
                    .nlargest(20, "event_count")
                )
                fig = px.bar(
                    batch_volume,
                    x="ticker",
                    y="event_count",
                    color="event_count",
                    color_continuous_scale=["#CDB4DB", "#765D8C"],
                )
                fig.update_layout(
                    height=350,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F5F7FA"),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)

    except psycopg2.Error as exc:
        st.error("Cannot read live batch data from PostgreSQL.")
        st.exception(exc)
    except Exception as exc:
        st.error("Could not load the batch dashboard.")
        st.exception(exc)


# ============================================================
# TAB 2 — CHAT / RAG
# ============================================================

with tab_chat:

    st.header("💬 Stock RAG Assistant")

    st.write(
        "Ask questions about historical stock data, "
        "model results, and walk-forward evaluation."
    )

    st.info(
        f"Current ticker: **{ticker}**"
    )

    question = st.text_area(
        "Ask your question",
        placeholder=(
            "Example:\n"
            "What happened to AACG in 2025?\n"
            "Show me the historical prices of AACG.\n"
            "What are the model results for AACG?"
        ),
        height=120,
    )

    ask_button = st.button(
        "🔎 Ask",
        type="primary",
        key="rag_button",
    )

    if ask_button:

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            with st.spinner(
                "Searching stock knowledge base..."
            ):

                try:

                    query = question.strip()

                    words = query.upper().split()

                    ticker_in_question = any(
                        word.strip(".,!?()[]")
                        == ticker
                        for word in words
                    )

                    if not ticker_in_question:

                        query = (
                            f"{query} "
                            f"for stock {ticker}"
                        )

                    from rag_chat import ask_rag

                    result = ask_rag(query)

                    answer = result.get(
                        "answer",
                        "No answer returned."
                    )

                    sources = result.get(
                        "sources",
                        []
                    )

                    st.subheader(
                        "Answer"
                    )

                    st.write(answer)

                    if sources:

                        with st.expander(
                            "📚 Retrieved Sources"
                        ):

                            for i, source in enumerate(
                                sources,
                                start=1
                            ):

                                st.markdown(
                                    f"**Source {i}**"
                                )

                                if isinstance(
                                    source,
                                    dict
                                ):

                                    document = source.get(
                                        "document",
                                        source.get(
                                            "text",
                                            ""
                                        )
                                    )

                                    metadata = source.get(
                                        "metadata",
                                        {}
                                    )

                                    if document:
                                        st.write(document)

                                    if metadata:
                                        st.caption(
                                            str(metadata)
                                        )

                                else:
                                    st.write(source)

                                if i < len(sources):
                                    st.divider()

                except ImportError as e:
                    st.error(
                        "RAG dependencies are not installed. Run "
                        "`pip install -r requirements-rag.txt` in "
                        "Streamlit_App to enable RAG chat."
                    )
                    st.exception(e)

                except Exception as e:

                    st.error("RAG Error")
                    st.exception(e)


# ============================================================
# TAB 2 — ML PREDICTION
# ============================================================

with tab_prediction:

    st.header("🤖 ML Stock Prediction")

    st.write(
        """
        This prediction is generated directly by the saved
        per-ticker **Huber Regression model**.

        The LLM is **not** used to generate the numerical
        prediction.
        """
    )

    st.warning(
        "⚠️ This is a machine-learning estimate, "
        "not financial advice."
    )

    predict_button = st.button(
        f"🚀 Predict {ticker}",
        type="primary",
        key="prediction_button",
    )

    if predict_button:

        if not ticker:

            st.error(
                "Please enter a ticker."
            )

        else:

            with st.spinner(
                f"Running ML prediction for {ticker}..."
            ):

                try:

                    result = predict_ticker(ticker)

                    st.subheader(
                        f"📊 {ticker} Prediction"
                    )

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric(
                            "Current Price",
                            f"${result['current_price']:.2f}",
                        )

                    with col2:

                        return_pct = (
                            result[
                                "predicted_return_pct"
                            ]
                        )

                        st.metric(
                            "Predicted 5-Day Return",
                            f"{return_pct:.2f}%",
                        )

                    with col3:

                        st.metric(
                            "Implied Future Price",
                            f"${result['predicted_price']:.2f}",
                        )

                    with col4:

                        direction = result["direction"]

                        if direction == "UP":
                            direction_display = "🟢 UP"

                        elif direction == "DOWN":
                            direction_display = "🔴 DOWN"

                        else:
                            direction_display = "⚪ FLAT"

                        st.metric(
                            "Direction",
                            direction_display,
                        )

                    st.divider()

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.write("**Model**")
                        st.write(result["model"])

                    with col2:

                        st.write("**Latest Data**")
                        st.write(result["latest_date"])

                    with col3:

                        st.write("**Historical Rows Used**")
                        st.write(result["rows_used"])

                    st.divider()

                    st.subheader(
                        "🧠 Prediction Pipeline"
                    )

                    st.markdown(
                        """
                        **MinIO Parquet price history**

                        ↓

                        **Latest 20 trading days**

                        ↓

                        **return_1d + log_volume**

                        ↓

                        **Training scaler**

                        ↓

                        **Huber Regressor**

                        ↓

                        **5-day predicted return**

                        ↓

                        **Implied future price**
                        """
                    )

                    with st.expander(
                        "🔍 Technical Prediction Details"
                    ):

                        st.json(result)

                except FileNotFoundError as e:

                    st.error(
                        "❌ Model/Data Not Found"
                    )

                    st.write(str(e))

                except ValueError as e:

                    st.error(
                        "❌ Prediction Error"
                    )

                    st.write(str(e))

                except Exception as e:

                    st.error(
                        "❌ Unexpected Error"
                    )

                    st.exception(e)


# ============================================================
# TAB 3 — ML PERFORMANCE
# ============================================================

with tab_ml:

    st.header("📊 Machine Learning Performance")

    st.write(
        """
        Evaluation results from the ML training pipeline.
        Models were evaluated per ticker using the held-out
        test set.
        """
    )

    # ========================================================
    # Load metrics
    # ========================================================

    if not METRICS_PATH.exists():

        st.info(
            "The saved all-ticker metrics file is not present. "
            "You can run a fresh Huber train/test evaluation for the "
            "selected ticker using its MinIO history."
        )
        st.caption(
            "The evaluation trains on the first 70% of history, leaves "
            "a 15% validation gap, and reports results on the final 15%. "
            "It does not replace the saved prediction model."
        )

        if st.button(
            f"Evaluate {ticker} with MinIO data",
            type="primary",
            key="minio_huber_evaluation",
        ):
            with st.spinner(f"Training and evaluating Huber for {ticker}..."):
                try:
                    evaluation = evaluate_ticker(ticker)
                except Exception as exc:
                    st.error(f"Could not evaluate {ticker} using MinIO data.")
                    st.exception(exc)
                else:
                    row = pd.DataFrame([{
                        "ticker": evaluation["ticker"],
                        "model": evaluation["model"],
                        "rmse": evaluation["rmse"],
                        "mae": evaluation["mae"],
                        "dir_acc": evaluation["dir_acc"],
                        "naive_rmse": evaluation["naive_rmse"],
                        "rmse_vs_naive_pct": evaluation["rmse_vs_naive_pct"],
                        "train_samples": evaluation["train_samples"],
                        "test_samples": evaluation["test_samples"],
                        "test_start": evaluation["test_start"],
                        "test_end": evaluation["test_end"],
                    }])
                    if METRICS_PATH.exists():
                        existing = pd.read_csv(METRICS_PATH)
                        existing = existing[
                            ~(
                                (existing.get("ticker", pd.Series(dtype=str)) == ticker)
                                & (existing.get("model", pd.Series(dtype=str)) == "Huber")
                            )
                        ]
                        row = pd.concat([existing, row], ignore_index=True)
                    row.to_csv(METRICS_PATH, index=False)

                    st.success(
                        f"Evaluation complete for {ticker} "
                        f"({evaluation['test_start']} to {evaluation['test_end']})."
                    )
                    metric_cols = st.columns(4)
                    metric_cols[0].metric(
                        "Test RMSE",
                        f"{evaluation['rmse']:.4f}",
                    )
                    metric_cols[1].metric(
                        "Test MAE",
                        f"{evaluation['mae']:.4f}",
                    )
                    metric_cols[2].metric(
                        "Directional Accuracy",
                        f"{evaluation['dir_acc']:.1%}",
                    )
                    metric_cols[3].metric(
                        "RMSE vs zero-return baseline",
                        f"{evaluation['rmse_vs_naive_pct']:.1f}%",
                    )
                    st.caption(
                        f"Training windows: {evaluation['train_samples']:,} · "
                        f"Test windows: {evaluation['test_samples']:,}. "
                        "A positive baseline comparison means lower RMSE than "
                        "predicting zero return."
                    )

    else:

        try:

            metrics_df = pd.read_csv(
                METRICS_PATH
            )

            # ------------------------------------------------
            # Make sure numeric columns are numeric
            # ------------------------------------------------

            numeric_columns = [
                "rmse",
                "mae",
                "dir_acc",
                "pred_std",
                "pred_std_ratio",
                "rmse_vs_naive_pct",
            ]

            for col in numeric_columns:

                if col in metrics_df.columns:

                    metrics_df[col] = pd.to_numeric(
                        metrics_df[col],
                        errors="coerce"
                    )

            # ==================================================
            # Dataset overview
            # ==================================================

            st.subheader(
                "📋 Evaluation Dataset"
            )

            c1, c2, c3, c4 = st.columns(4)

            with c1:

                if "ticker" in metrics_df.columns:

                    ticker_count = (
                        metrics_df["ticker"]
                        .nunique()
                    )

                    st.metric(
                        "Tickers",
                        f"{ticker_count:,}"
                    )

                else:

                    st.metric(
                        "Rows",
                        f"{len(metrics_df):,}"
                    )

            with c2:

                if "model" in metrics_df.columns:

                    model_count = (
                        metrics_df["model"]
                        .nunique()
                    )

                    st.metric(
                        "Models",
                        f"{model_count:,}"
                    )

                else:

                    st.metric(
                        "Models",
                        "N/A"
                    )

            # ------------------------------------------------
            # Median instead of mean
            # ------------------------------------------------

            with c3:

                if "rmse" in metrics_df.columns:

                    median_rmse = (
                        metrics_df["rmse"]
                        .replace(
                            [np.inf, -np.inf],
                            np.nan
                        )
                        .median()
                    )

                    st.metric(
                        "Median RMSE",
                        f"{median_rmse:.4f}"
                    )

            with c4:

                if "mae" in metrics_df.columns:

                    median_mae = (
                        metrics_df["mae"]
                        .replace(
                            [np.inf, -np.inf],
                            np.nan
                        )
                        .median()
                    )

                    st.metric(
                        "Median MAE",
                        f"{median_mae:.4f}"
                    )

            st.caption(
                "Median is used because a small number of "
                "extreme ticker-level errors strongly distort "
                "the arithmetic mean."
            )

            # ==================================================
            # Model comparison
            # ==================================================

            st.divider()

            st.subheader(
                "🏆 Model Comparison"
            )

            if "model" in metrics_df.columns:

                numeric_metrics = [
                    col
                    for col in [
                        "rmse",
                        "mae",
                        "dir_acc",
                        "pred_std_ratio",
                        "rmse_vs_naive_pct",
                    ]
                    if col in metrics_df.columns
                ]

                if numeric_metrics:

                    # ------------------------------------------------
                    # Use MEDIAN across tickers
                    # ------------------------------------------------

                    grouped = (
                        metrics_df
                        .groupby(
                            "model",
                            as_index=False
                        )[numeric_metrics]
                        .median()
                    )

                    if "rmse" in grouped.columns:

                        grouped = grouped.sort_values(
                            "rmse"
                        )

                    # ------------------------------------------------
                    # Display comparison table
                    # ------------------------------------------------

                    st.dataframe(
                        grouped,
                        use_container_width=True,
                        hide_index=True,
                    )

                    # ------------------------------------------------
                    # Best model
                    # ------------------------------------------------

                    if "rmse" in grouped.columns:

                        best_row = grouped.iloc[0]

                        st.success(
                            f"🏆 Best model by median RMSE: "
                            f"**{best_row['model']}** "
                            f"with RMSE = "
                            f"**{best_row['rmse']:.4f}**"
                        )

                    # ==================================================
                    # RMSE BAR CHART
                    # ==================================================

                    if "rmse" in grouped.columns:

                        st.subheader(
                            "📉 RMSE by Model"
                        )

                        rmse_chart = (
                            grouped[
                                [
                                    "model",
                                    "rmse"
                                ]
                            ]
                            .set_index("model")
                        )

                        st.bar_chart(
                            rmse_chart,
                            use_container_width=True,
                        )

                    # ==================================================
                    # MAE BAR CHART
                    # ==================================================

                    if "mae" in grouped.columns:

                        st.subheader(
                            "📊 MAE by Model"
                        )

                        mae_chart = (
                            grouped[
                                [
                                    "model",
                                    "mae"
                                ]
                            ]
                            .set_index("model")
                        )

                        st.bar_chart(
                            mae_chart,
                            use_container_width=True,
                        )

                    # ==================================================
                    # Direction Accuracy BAR CHART
                    # ==================================================

                    if "dir_acc" in grouped.columns:

                        st.subheader(
                            "🎯 Directional Accuracy by Model"
                        )

                        dir_df = (
                            grouped[
                                [
                                    "model",
                                    "dir_acc"
                                ]
                            ]
                            .set_index("model")
                            .copy()
                        )

                        dir_df["dir_acc"] = (
                            dir_df["dir_acc"] * 100
                        )

                        st.bar_chart(
                            dir_df,
                            use_container_width=True,
                        )

                    # ==================================================
                    # Prediction Stability BAR CHART
                    # ==================================================

                    if "pred_std_ratio" in grouped.columns:

                        st.subheader(
                            "📐 Prediction Standard Deviation Ratio"
                        )

                        std_chart = (
                            grouped[
                                [
                                    "model",
                                    "pred_std_ratio"
                                ]
                            ]
                            .set_index("model")
                        )

                        st.bar_chart(
                            std_chart,
                            use_container_width=True,
                        )

            # ==================================================
            # Selected ticker performance
            # ==================================================

            st.divider()

            st.subheader(
                f"🔎 Performance for {ticker}"
            )

            if "ticker" in metrics_df.columns:

                ticker_df = metrics_df[
                    metrics_df["ticker"]
                    .astype(str)
                    .str.upper()
                    == ticker
                ].copy()

                if ticker_df.empty:

                    st.info(
                        f"No metrics found for {ticker}."
                    )

                else:

                    # ------------------------------
                    # Table
                    # ------------------------------

                    display_columns = [
                        col
                        for col in [
                            "ticker",
                            "model",
                            "rmse",
                            "mae",
                            "dir_acc",
                            "pred_std_ratio",
                            "rmse_vs_naive_pct",
                        ]
                        if col in ticker_df.columns
                    ]

                    st.dataframe(
                        ticker_df[
                            display_columns
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                    # ------------------------------
                    # Best model for ticker
                    # ------------------------------

                    if "rmse" in ticker_df.columns:

                        ticker_clean = (
                            ticker_df
                            .replace(
                                [np.inf, -np.inf],
                                np.nan
                            )
                            .dropna(
                                subset=["rmse"]
                            )
                        )

                        if not ticker_clean.empty:

                            best_ticker = (
                                ticker_clean
                                .sort_values("rmse")
                                .iloc[0]
                            )

                            st.success(
                                f"🏆 Best model for "
                                f"**{ticker}**: "
                                f"**{best_ticker['model']}** "
                                f"(RMSE = "
                                f"{best_ticker['rmse']:.4f})"
                            )

                            # ==========================================
                            # Selected ticker charts
                            # ==========================================

                            st.subheader(
                                f"📊 {ticker} Model Comparison"
                            )

                            chart_cols = st.columns(2)

                            # RMSE
                            if "rmse" in ticker_df.columns:

                                with chart_cols[0]:

                                    ticker_rmse_chart = (
                                        ticker_df[
                                            [
                                                "model",
                                                "rmse"
                                            ]
                                        ]
                                        .set_index("model")
                                    )

                                    st.write(
                                        "**RMSE**"
                                    )

                                    st.bar_chart(
                                        ticker_rmse_chart,
                                        use_container_width=True,
                                    )

                            # MAE
                            if "mae" in ticker_df.columns:

                                with chart_cols[1]:

                                    ticker_mae_chart = (
                                        ticker_df[
                                            [
                                                "model",
                                                "mae"
                                            ]
                                        ]
                                        .set_index("model")
                                    )

                                    st.write(
                                        "**MAE**"
                                    )

                                    st.bar_chart(
                                        ticker_mae_chart,
                                        use_container_width=True,
                                    )

                            # Direction Accuracy
                            if "dir_acc" in ticker_df.columns:

                                st.write(
                                    "**Directional Accuracy**"
                                )

                                ticker_dir_chart = (
                                    ticker_df[
                                        [
                                            "model",
                                            "dir_acc"
                                        ]
                                    ]
                                    .set_index("model")
                                    .copy()
                                )

                                ticker_dir_chart[
                                    "dir_acc"
                                ] *= 100

                                st.bar_chart(
                                    ticker_dir_chart,
                                    use_container_width=True,
                                )

            # ==================================================
            # Raw metrics
            # ==================================================

            with st.expander(
                "📄 View Complete Metrics Dataset"
            ):

                st.dataframe(
                    metrics_df,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as e:

            st.error(
                "Could not load ML metrics."
            )

            st.exception(e)


# ============================================================
# WALK-FORWARD ANALYSIS
# ============================================================

with tab_ml:

    st.divider()

    st.subheader(
        "🔄 Walk-Forward Evaluation"
    )

    st.write(
        """
        Walk-forward evaluation shows how the selected model
        behaves across chronological evaluation periods,
        rather than relying only on a single test split.
        """
    )

    if not WALK_FORWARD_PATH.exists():

        st.info(
            "walk_forward.csv was not found."
        )

    else:

        try:

            wf_df = pd.read_csv(
                WALK_FORWARD_PATH
            )

            if "ticker" in wf_df.columns:

                ticker_wf = wf_df[
                    wf_df["ticker"]
                    .astype(str)
                    .str.upper()
                    == ticker
                ].copy()

            else:

                ticker_wf = wf_df.copy()

            if ticker_wf.empty:

                st.info(
                    f"No walk-forward results found "
                    f"for {ticker}."
                )

            else:

                st.dataframe(
                    ticker_wf,
                    use_container_width=True,
                    hide_index=True,
                )

                numeric_cols = (
                    ticker_wf
                    .select_dtypes(
                        include=np.number
                    )
                    .columns
                    .tolist()
                )

                if numeric_cols:

                    st.subheader(
                        "📈 Walk-Forward Metrics"
                    )

                    # Use median here as well
                    summary = (
                        ticker_wf[
                            numeric_cols
                        ]
                        .median()
                        .to_frame("Median")
                    )

                    st.dataframe(
                        summary,
                        use_container_width=True,
                    )

                    # ------------------------------------------------
                    # Walk-forward chart
                    # ------------------------------------------------

                    chart_cols = [
                        col
                        for col in [
                            "rmse",
                            "mae",
                            "dir_acc"
                        ]
                        if col in ticker_wf.columns
                    ]

                    if chart_cols:

                        st.subheader(
                            "📊 Walk-Forward Performance"
                        )

                        wf_chart = (
                            ticker_wf[
                                chart_cols
                            ]
                            .copy()
                        )

                        if "dir_acc" in wf_chart.columns:

                            wf_chart["dir_acc"] *= 100

                        st.line_chart(
                            wf_chart,
                            use_container_width=True,
                        )

            with st.expander(
                "📄 View Complete Walk-Forward Dataset"
            ):

                st.dataframe(
                    wf_df,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as e:

            st.error(
                "Could not load walk-forward results."
            )

            st.exception(e)


# ============================================================
# Footer
# ============================================================

st.divider()

st.caption(
    "Stock AI Assistant • RAG + Machine Learning"
)

st.caption(
    "Numerical predictions are generated by the saved ML "
    "models, not by the language model."
)
