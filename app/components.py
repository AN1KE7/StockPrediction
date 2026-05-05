import plotly.graph_objects as go
from dash import html, dcc


COLORS = {
    "bg": "#0f0f14",
    "card": "#1a1a24",
    "card_border": "#2a2a3a",
    "primary": "#6366f1",
    "primary_light": "#818cf8",
    "success": "#22c55e",
    "danger": "#ef4444",
    "text": "#e2e8f0",
    "text_muted": "#94a3b8",
    "grid": "#1e1e2e",
    "accent_cyan": "#06b6d4",
}

LAYOUT_STYLE = {
    "backgroundColor": COLORS["bg"],
    "color": COLORS["text"],
    "fontFamily": "'Inter', 'Segoe UI', sans-serif",
    "minHeight": "100vh",
    "padding": "24px 32px",
}


def card(children, **style_overrides):
    base_style = {
        "backgroundColor": COLORS["card"],
        "border": f"1px solid {COLORS['card_border']}",
        "borderRadius": "14px",
        "padding": "24px",
        "marginBottom": "20px",
        "boxShadow": "0 4px 24px rgba(0,0,0,0.25)",
    }
    base_style.update(style_overrides)
    return html.Div(children, style=base_style)


def metric_box(title: str, value: str, color: str = COLORS["primary"]):
    return html.Div(
        [
            html.P(title, style={
                "margin": "0 0 4px",
                "fontSize": "12px",
                "textTransform": "uppercase",
                "letterSpacing": "1px",
                "color": COLORS["text_muted"],
            }),
            html.H3(value, style={
                "margin": "0",
                "fontSize": "28px",
                "fontWeight": "700",
                "color": color,
            }),
        ],
        style={
            "backgroundColor": COLORS["card"],
            "border": f"1px solid {COLORS['card_border']}",
            "borderRadius": "12px",
            "padding": "18px 22px",
            "minWidth": "180px",
            "textAlign": "center",
        },
    )


def header():
    return html.Div(
        [
            html.Div([
                html.H1("📈 Stock Predictor", style={
                    "margin": "0",
                    "fontSize": "28px",
                    "fontWeight": "800",
                    "background": f"linear-gradient(135deg, {COLORS['primary']}, {COLORS['accent_cyan']})",
                    "WebkitBackgroundClip": "text",
                    "WebkitTextFillColor": "transparent",
                }),
                html.P("LSTM-powered price forecasting", style={
                    "margin": "4px 0 0",
                    "color": COLORS["text_muted"],
                    "fontSize": "14px",
                }),
            ]),
            html.Div([
                html.Label("Stock", style={
                    "fontSize": "12px",
                    "color": COLORS["text_muted"],
                    "marginBottom": "4px",
                    "display": "block",
                }),
                dcc.Dropdown(
                    id="stock-selector",
                    placeholder="Select stock…",
                    clearable=False,
                    style={
                        "width": "200px",
                        "backgroundColor": COLORS["card"],
                        "color": "#fff",
                        "border": "none",
                    },
                ),
            ]),
        ],
        style={
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "center",
            "marginBottom": "24px",
        },
    )


def price_chart(dates, close, stock: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=close, mode="lines", name="Close",
        line=dict(color=COLORS["primary"], width=2),
        fill="tozeroy", fillcolor="rgba(99,102,241,0.08)",
    ))
    _apply_dark_layout(fig, f"{stock} — Historical Close Price")
    return fig


def prediction_chart(dates, actual, predicted, stock: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=actual, mode="lines", name="Actual",
        line=dict(color=COLORS["accent_cyan"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=predicted, mode="lines", name="Predicted",
        line=dict(color=COLORS["primary_light"], width=2, dash="dot"),
    ))
    _apply_dark_layout(fig, f"{stock} — Actual vs Predicted")
    return fig


def forecast_chart(prices: list, stock: str) -> go.Figure:
    days = [f"Day {i}" for i in range(1, len(prices) + 1)]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=days, y=prices, name="Forecast",
        marker_color=COLORS["primary"], marker_line_width=0, opacity=0.7,
    ))
    fig.add_trace(go.Scatter(
        x=days, y=prices, mode="lines+markers", name="Trend",
        line=dict(color=COLORS["accent_cyan"], width=2), marker=dict(size=8),
    ))
    _apply_dark_layout(fig, f"{stock} — 7-Day Forecast")
    return fig


def _apply_dark_layout(fig: go.Figure, title: str):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=COLORS["text"])),
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], family="Inter, sans-serif"),
        xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], showgrid=True),
        yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], showgrid=True),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["text_muted"])),
        margin=dict(l=50, r=20, t=50, b=40),
        hovermode="x unified",
    )
