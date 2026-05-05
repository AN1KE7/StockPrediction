import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dash import Dash, html, dcc, Input, Output, State
import dash

from src.preprocess import load_data, get_available_stocks
from src.predict import predict_test, predict_future
from src.utils import get_config, get_logger
from app.components import (
    COLORS, LAYOUT_STYLE, card, metric_box, header,
    price_chart, prediction_chart, forecast_chart,
)

logger = get_logger("app")
config = get_config()

_cache: dict = {}


def _get_cached(key: str, loader):
    if key not in _cache:
        _cache[key] = loader()
    return _cache[key]


app = Dash(
    __name__,
    title="Stock Predictor",
    update_title="Loading…",
    suppress_callback_exceptions=True,
)

app.index_string = """<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap"
          rel="stylesheet">
    {%css%}
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: """ + COLORS["bg"] + """; }
        .Select-control, .Select-menu-outer {
            background: """ + COLORS["card"] + """ !important;
            border-color: """ + COLORS["card_border"] + """ !important;
            color: #e2e8f0 !important;
        }
        .Select-value-label, .Select-placeholder {
            color: #e2e8f0 !important;
        }
        .VirtualizedSelectOption {
            background: """ + COLORS["card"] + """;
            color: #e2e8f0;
        }
        .VirtualizedSelectFocusedOption {
            background: """ + COLORS["primary"] + """ !important;
        }
        .custom-tab {
            background: transparent !important;
            border: none !important;
            color: """ + COLORS["text_muted"] + """ !important;
            font-weight: 600;
            padding: 12px 24px !important;
            font-family: 'Inter', sans-serif !important;
        }
        .custom-tab--selected {
            background: """ + COLORS["card"] + """ !important;
            color: """ + COLORS["primary_light"] + """ !important;
            border-bottom: 3px solid """ + COLORS["primary"] + """ !important;
            border-radius: 8px 8px 0 0 !important;
        }
        ._dash-loading { color: """ + COLORS["primary"] + """ !important; }
    </style>
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>"""

app.layout = html.Div(
    [
        header(),
        html.Div(id="kpi-row", style={
            "display": "flex",
            "gap": "16px",
            "marginBottom": "24px",
            "flexWrap": "wrap",
        }),
        dcc.Tabs(
            id="main-tabs",
            value="tab-price",
            children=[
                dcc.Tab(label="📈  Price Chart", value="tab-price",
                        className="custom-tab",
                        selected_className="custom-tab--selected"),
                dcc.Tab(label="🤖  Predictions", value="tab-pred",
                        className="custom-tab",
                        selected_className="custom-tab--selected"),
                dcc.Tab(label="🔮  Forecast", value="tab-forecast",
                        className="custom-tab",
                        selected_className="custom-tab--selected"),
            ],
            style={"marginBottom": "20px"},
        ),
        dcc.Loading(
            id="tab-loading",
            type="dot",
            color=COLORS["primary"],
            children=html.Div(id="tab-content"),
        ),
    ],
    style=LAYOUT_STYLE,
)


@app.callback(
    Output("stock-selector", "options"),
    Output("stock-selector", "value"),
    Input("stock-selector", "id"),
)
def populate_dropdown(_):
    stocks = get_available_stocks()
    options = [{"label": s, "value": s} for s in stocks]
    default = config["default_stock"] if config["default_stock"] in stocks else stocks[0]
    return options, default


@app.callback(
    Output("kpi-row", "children"),
    Output("tab-content", "children"),
    Input("main-tabs", "value"),
    Input("stock-selector", "value"),
)
def render_tab(tab: str, stock: str):
    if not stock:
        return [], html.P("Select a stock to begin.", style={"color": COLORS["text_muted"]})

    if tab == "tab-price":
        return _render_price_tab(stock)
    elif tab == "tab-pred":
        return _render_prediction_tab(stock)
    elif tab == "tab-forecast":
        return _render_forecast_tab(stock)
    return [], html.P("Unknown tab")


def _render_price_tab(stock: str):
    df = _get_cached(f"data_{stock}", lambda: load_data(stock))
    kpis = [
        metric_box("Latest Close", f"${df['Close'].iloc[-1]:.2f}", COLORS["primary"]),
        metric_box("All-Time High", f"${df['Close'].max():.2f}", COLORS["success"]),
        metric_box("All-Time Low", f"${df['Close'].min():.2f}", COLORS["danger"]),
        metric_box("Data Points", f"{len(df):,}", COLORS["accent_cyan"]),
    ]
    fig = price_chart(df["Date"], df["Close"], stock)
    content = card([dcc.Graph(figure=fig, config={"displayModeBar": False})])
    return kpis, content


def _render_prediction_tab(stock: str):
    try:
        result = _get_cached(f"pred_{stock}", lambda: predict_test(stock))
    except FileNotFoundError:
        return [], card([
            html.P("⚠️  No trained model found.", style={"color": COLORS["danger"], "fontSize": "18px"}),
            html.P("Run  python src/train.py  first.", style={"color": COLORS["text_muted"]}),
        ])

    kpis = [
        metric_box("Test RMSE", f"{result['rmse']:.4f}", COLORS["primary"]),
        metric_box("Test Samples", f"{len(result['predicted']):,}", COLORS["accent_cyan"]),
        metric_box("Last Actual", f"${result['actual'][-1]:.2f}", COLORS["success"]),
        metric_box("Last Predicted", f"${result['predicted'][-1]:.2f}", COLORS["primary_light"]),
    ]
    fig = prediction_chart(result["dates"], result["actual"], result["predicted"], stock)
    content = card([dcc.Graph(figure=fig, config={"displayModeBar": False})])
    return kpis, content


def _render_forecast_tab(stock: str):
    try:
        future = _get_cached(f"forecast_{stock}", lambda: predict_future(stock, days=7))
    except FileNotFoundError:
        return [], card([
            html.P("⚠️  No trained model found.", style={"color": COLORS["danger"], "fontSize": "18px"}),
            html.P("Run  python src/train.py  first.", style={"color": COLORS["text_muted"]}),
        ])

    prices = future["prices"]
    kpis = [
        metric_box("Day 1", f"${prices[0]:.2f}", COLORS["primary"]),
        metric_box("Day 7", f"${prices[-1]:.2f}", COLORS["accent_cyan"]),
        metric_box(
            "Trend",
            "▲ Bullish" if prices[-1] > prices[0] else "▼ Bearish",
            COLORS["success"] if prices[-1] > prices[0] else COLORS["danger"],
        ),
    ]
    fig = forecast_chart(prices, stock)
    content = card([dcc.Graph(figure=fig, config={"displayModeBar": False})])
    return kpis, content


if __name__ == "__main__":
    logger.info("Starting dashboard on port %d", config["dash_port"])
    app.run(debug=config["dash_debug"], port=config["dash_port"])
