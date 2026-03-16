import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.graph_objects as go
import joblib

from model import build_model
from feature_engineering import FEATURE_COLS

FEATURE_COLS = [
    "innings",
    "balls_bowled",
    "score",
    "wickets",
    "runs_off_bat",
    "extras",
    "total_runs",
    "is_wicket",
    "over",
    "ball",
    "recent_runs",
    "run_rate",
    "required_run_rate"
]

# Page config

st.set_page_config(
    page_title="🏏 Cricket Win Predictor",
    page_icon="🏏",
    layout="wide",
)

# Constants

MODEL_PATH  = "models/lstm_best.pt"
SCALER_PATH = "models/lstm_best_scaler.pkl"
DATA_PATH   = "data/processed/matches.csv"
SEQ_LEN     = 20
TOTAL_BALLS = 120   # T20


# Cached loaders

@st.cache_resource
def load_model_and_scaler():
    device = torch.device("cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = build_model(
        ckpt["arch"],
        n_features=ckpt["n_features"],
        seq_len=ckpt["seq_len"],
        **ckpt["model_kwargs"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scaler, venue_enc = joblib.load(SCALER_PATH)
    return model, scaler, venue_enc


@st.cache_data
def load_match_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])

# Inference

def predict_win_prob(model, hist):
    SEQ_LEN = 15
    FEATURE_SIZE = 13
    if len(hist) < SEQ_LEN:
        pad = [[0.0]*FEATURE_SIZE]*(SEQ_LEN-len(hist))
        hist = pad + hist
    hist = hist[-SEQ_LEN:]
    x = torch.tensor(hist, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    return prob


def build_feature_vector(
    innings: int,
    score: int,
    wickets: int,
    balls_bowled: int,
    recent_6: int,
    target: int,
    venue_id: int,
    scaler,
) -> list[float]:
    balls_remaining   = max(TOTAL_BALLS - balls_bowled, 0)
    wickets_remaining = 10 - wickets
    crr = (score / max(balls_bowled, 1)) * 6
    runs_required = max(target - score, 0) if innings == 2 else 0
    rrr = (runs_required / max(balls_remaining, 1)) * 6 if innings == 2 else 0
    pressure = rrr / max(crr, 0.1) if innings == 2 else 0
    pct = balls_bowled / max(TOTAL_BALLS, 1)
    phase = 0 if pct < 0.25 else (1 if pct < 0.75 else 2)

    raw = np.array([[
        innings, score, wickets, balls_bowled, balls_remaining,
        wickets_remaining, crr, rrr, runs_required, recent_6,
        pressure, phase, venue_id,
    ]], dtype=np.float32)
    scaled = scaler.transform(raw)[0]
    return scaled.tolist()


# Win-probability gauge

def win_prob_gauge(prob: float, team: str) -> go.Figure:
    color = "#22c55e" if prob >= 0.5 else "#ef4444"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(prob * 100, 1),
        delta={"reference": 50},
        number={"suffix": "%", "font": {"size": 42}},
        title={"text": f"<b>{team}</b><br>Win Probability", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  30], "color": "#fee2e2"},
                {"range": [30, 70], "color": "#fef9c3"},
                {"range": [70, 100], "color": "#dcfce7"},
            ],
            "threshold": {"line": {"color": "black", "width": 4}, "value": 50},
        }
    ))
    fig.update_layout(margin=dict(t=60, b=0, l=20, r=20), height=280)
    return fig


# Probability line chart

def prob_line_chart(history: list[float], team: str) -> go.Figure:
    x = list(range(1, len(history) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=[p * 100 for p in history],
        mode="lines", fill="tozeroy",
        line=dict(color="#2563eb", width=2),
        fillcolor="rgba(37,99,235,0.15)",
        name=team,
    ))
    fig.add_hline(y=50, line_dash="dash", line_color="grey")
    fig.update_layout(
        title="Live Win Probability",
        xaxis_title="Ball Number",
        yaxis_title="Win Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=350,
        margin=dict(t=40, b=40),
    )
    return fig

# Sidebar — model status

def sidebar_status():
    st.sidebar.header("⚙️ Model Status")
    model_file = Path(MODEL_PATH)
    if model_file.exists():
        st.sidebar.success(f"✅ Model loaded: `{MODEL_PATH}`")
        try:
            ckpt = torch.load(MODEL_PATH, map_location="cpu")
            st.sidebar.info(
                f"**Architecture:** {ckpt.get('arch','?').upper()}  \n"
                f"**Best val AUC:** {ckpt.get('val_auc', 0):.4f}  \n"
                f"**Features:** {ckpt.get('n_features','?')}  \n"
                f"**Seq length:** {ckpt.get('seq_len','?')}"
            )
        except Exception:
            pass
    else:
        st.sidebar.error("❌ No trained model found.  \nRun `python src/train.py` first.")
    return model_file.exists()

# Tab 1 — Live Entry

def tab_live_entry(model, scaler, venue_enc):
    st.header("🎯 Live Match Entry")
    st.markdown(
        "Enter ball-by-ball data as the match progresses. "
        "The model updates the win probability after every delivery.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Match Setup")
        batting_team = st.text_input("Batting team", value="Team A")
        bowling_team = st.text_input("Bowling team", value="Team B")
        innings      = st.selectbox("Innings", [1, 2])
        venues       = list(venue_enc.classes_)
        venue        = st.selectbox("Venue", venues)
        venue_id     = int(venue_enc.transform([venue])[0])
        target       = st.number_input("Target (2nd innings only)", min_value=0, value=0, step=1)

        st.subheader("Current State")
        score       = st.number_input("Score",       min_value=0, value=0, step=1)
        wickets     = st.slider("Wickets fallen", 0, 10, 0)
        balls_bowled = st.number_input("Balls bowled", min_value=0, max_value=120, value=0, step=1)
        recent_6    = st.number_input("Runs in last 6 balls", min_value=0, value=0, step=1)

        add = st.button("➕ Add delivery", use_container_width=True)
        reset = st.button("🔄 Reset match", use_container_width=True)

    if "live_history" not in st.session_state:
        st.session_state.live_history    = []
        st.session_state.prob_history    = []

    if reset:
        st.session_state.live_history = []
        st.session_state.prob_history = []
        st.rerun()

    if add:
        fv = build_feature_vector(
            innings, score, wickets, balls_bowled, recent_6, target, venue_id, scaler)
        st.session_state.live_history.append(fv)
        prob = predict_win_prob(model, st.session_state.live_history)
        st.session_state.prob_history.append(prob)

    with col2:
        if st.session_state.prob_history:
            prob = st.session_state.prob_history[-1]
            st.plotly_chart(win_prob_gauge(prob, batting_team), use_container_width=True)
            st.plotly_chart(
                prob_line_chart(st.session_state.prob_history, batting_team),
                use_container_width=True,)
            st.metric("Deliveries entered", len(st.session_state.live_history))
        else:
            st.info("Add deliveries to see the win probability.")

# Tab 2 — Historical Replay

def tab_historical(model, scaler, df):
    st.header("📼 Historical Match Replay")
    st.markdown("Select a match from the dataset and replay its win-probability curve.")

    match_ids = df["match_id"].unique()[:200]
    selected  = st.selectbox("Select match ID", match_ids)

    match_df = df[df["match_id"] == selected].sort_values(["innings", "balls_bowled"])
    if match_df.empty:
        st.warning("No data for this match.")
        return

    info_cols = st.columns(4)
    meta = match_df.iloc[0]
    info_cols[0].metric("Match ID", str(meta["match_id"]))
    info_cols[1].metric("Date",     str(meta.get("date", "?"))[:10])
    info_cols[2].metric("Venue",    str(meta.get("venue", "?")))
    info_cols[3].metric("Winner",   "Batting team" if meta["batting_team_won"] == 1 else "Bowling team")

    if len(FEATURE_COLS) == 0:
        st.error("Feature columns not defined.")
        return

    if not all(col in match_df.columns for col in FEATURE_COLS):
        st.warning("Required feature columns missing in dataset.")
        return

    probs = []
    history = []
    for _, row in match_df.iterrows():
        fv = []
        for col in FEATURE_COLS:
            if col in match_df.columns:
                try:
                    fv.append(float(row[col]))
                except:
                    fv.append(0.0)
            else:
                fv.append(0.0)

# Ensure exactly 13 features
    if len(fv) < 13:
        fv.extend([0.0] * (13 - len(fv)))
    elif len(fv) > 13:
        fv = fv[:13]
        history.append(fv)
        prob = predict_win_prob(model, history)
        probs.append(prob)

    balls = match_df["balls_bowled"].values
    batting = str(meta.get("batting_team", "Batting team"))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=balls, y=[p*100 for p in probs],
        mode="lines", fill="tozeroy",
        line=dict(color="#7c3aed", width=2),
        fillcolor="rgba(124,58,237,0.12)",
        name="Win probability",
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="grey", annotation_text="50%")
    fig.update_layout(
        title=f"Win probability — {batting}",
        xaxis_title="Ball number",
        yaxis_title="Win probability (%)",
        yaxis=dict(range=[0, 100]),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View raw data"):
        st.dataframe(match_df[["innings","over","balls_bowled","score","wickets","batting_team_won"]].reset_index(drop=True))


# Main app


def main():
    st.title("🏏 Cricket Match Win Predictor")
    st.markdown(
        "A deep learning system that tracks ball-by-ball match state "
        "and predicts the batting team's probability of winning in real time.")

    model_ready = sidebar_status()

    tab_live, tab_history, tab_about = st.tabs(
        ["🎯 Live Entry", "📼 Historical Replay", "ℹ️ About"]
    )

    if not model_ready:
        st.warning("Please train a model first: `python src/train.py`")
        return

    model, scaler, venue_enc = load_model_and_scaler()

    with tab_live:
        tab_live_entry(model, scaler, venue_enc)

    with tab_history:
        if Path(DATA_PATH).exists():
            df = load_match_data()
            tab_historical(model, scaler, df)
        else:
            st.info("Processed data not found. Run `python src/data_pipeline.py` first.")

    with tab_about:
        st.markdown("""
## How it works

This app uses a deep learning model (LSTM / GRU / Transformer) trained on
ball-by-ball Cricsheet data to predict the probability that the **batting team**
wins at any point in a match.

### Features used
| Feature | Description |
|---------|-------------|
| `score` | Current total runs |
| `wickets` | Wickets fallen |
| `balls_bowled / remaining` | Progress through the innings |
| `CRR` | Current run rate |
| `RRR` | Required run rate (2nd innings) |
| `pressure_index` | RRR ÷ CRR |
| `recent_6_balls` | Runs in last 6 deliveries |
| `innings_phase` | Powerplay / middle / death |
| `venue` | Encoded ground |

### Architecture
The model takes a sliding window of the last **20 deliveries** as a sequence
and outputs a single sigmoid probability. Three architectures are supported:
LSTM, GRU, and Transformer Encoder.

### Dataset
[Cricsheet](https://cricsheet.org/) — open ball-by-ball data for international
and league cricket matches.
        """)
if __name__ == "__main__":
    main()
