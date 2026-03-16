import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
from pathlib import Path

# Constants

FORMAT_BALLS = {
    "t20":  120,
    "odi":  300,
    "test": float("inf"),
}

SEQUENCE_LENGTH = 20
FEATURE_COLS: list[str] = []


# Phase helper

def _phase(balls_bowled: int, total_balls: int) -> int:
    """0 = powerplay, 1 = middle, 2 = death."""
    pct = balls_bowled / max(total_balls, 1)
    if pct < 0.25:
        return 0
    elif pct < 0.75:
        return 1
    return 2


# Core feature engineering

def engineer_features(
    df: pd.DataFrame,
    total_balls: int = 120,
    scaler_path: str | None = None,
    fit_scaler: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    df = df.copy()

    #Basic derived columns
    df["balls_remaining"]   = (total_balls - df["balls_bowled"]).clip(lower=0)
    df["wickets_remaining"] = 10 - df["wickets"]

    # CRR: runs per ball * 6  (avoid divide-by-zero)
    df["crr"] = df["score"] / df["balls_bowled"].replace(0, np.nan).fillna(1) * 6

    # RRR: only meaningful in 2nd innings
    # Pre-initialize so columns always exist regardless of apply behavior
    df["runs_required"] = np.nan
    df["rrr"]           = np.nan

    def _add_rrr(group):
        group = group.copy()
        mid = group[group["innings"] == 2]
        if mid.empty:
            group["runs_required"] = np.nan
            group["rrr"]           = np.nan
            return group

        first_inn = group[group["innings"] == 1]
        target = first_inn["score"].max() + 1 if not first_inn.empty else np.nan

        group.loc[group["innings"] == 2, "runs_required"] = (
            target - group.loc[group["innings"] == 2, "score"]
        ).clip(lower=0)
        group.loc[group["innings"] == 2, "rrr"] = (
            group.loc[group["innings"] == 2, "runs_required"]
            / group.loc[group["innings"] == 2, "balls_remaining"]
            .replace(0, np.nan).fillna(1)
            * 6
        )
        group.loc[group["innings"] == 1, "runs_required"] = np.nan
        group.loc[group["innings"] == 1, "rrr"]           = np.nan
        return group

    df = df.groupby("match_id", group_keys=False).apply(_add_rrr, include_groups=False)

    # Safety net — restore columns if apply dropped them
    if "rrr" not in df.columns:
        df["rrr"] = 0.0
    if "runs_required" not in df.columns:
        df["runs_required"] = 0.0

    # Pressure index (RRR / CRR)
    df["pressure_index"] = df["rrr"] / df["crr"].replace(0, np.nan).fillna(1)

    # Innings phase
    df["innings_phase"] = df.apply(
        lambda r: _phase(r["balls_bowled"], total_balls), axis=1
    )

    # Fill NaN for 1st innings RRR columns with 0
    df["runs_required"]  = df["runs_required"].fillna(0)
    df["rrr"]            = df["rrr"].fillna(0)
    df["pressure_index"] = df["pressure_index"].fillna(0)

    #Encode venue
    global FEATURE_COLS

    if fit_scaler:
        venue_enc = LabelEncoder()
        df["venue_enc"] = venue_enc.fit_transform(df["venue"].astype(str))
    else:
        # Load the saved encoder so venue → int mapping is identical to training
        if scaler_path and Path(scaler_path).exists():
            _scaler, venue_enc = joblib.load(scaler_path)
        else:
            # Fallback: fit on current data with a warning
            import warnings
            warnings.warn(
                "fit_scaler=False but no scaler file found. "
                "Venue encoder will be re-fit on current data — "
                "predictions may be incorrect.",
                UserWarning, stacklevel=2,
            )
            venue_enc = LabelEncoder()
            venue_enc.fit(df["venue"].astype(str))

        # Map unseen venues to 0 (unknown)
        known = set(venue_enc.classes_)
        df["venue_enc"] = df["venue"].astype(str).apply(
            lambda v: venue_enc.transform([v])[0] if v in known else 0
        )

    #Numeric feature list
    FEATURE_COLS = [
        "innings",
        "score",
        "wickets",
        "balls_bowled",
        "balls_remaining",
        "wickets_remaining",
        "crr",
        "rrr",
        "runs_required",
        "recent_6_balls",
        "pressure_index",
        "innings_phase",
        "venue_enc",
    ]

    #Scale
    scaler = StandardScaler()
    if fit_scaler:
        df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS]).astype(np.float32)
        if scaler_path:
            Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump((scaler, venue_enc), scaler_path)
            print(f"[ok] Scaler saved → {scaler_path}")
    else:
        if scaler_path and Path(scaler_path).exists():
            scaler, venue_enc = joblib.load(scaler_path)
        df[FEATURE_COLS] = scaler.transform(df[FEATURE_COLS]).astype(np.float32)

    return df, scaler


# Sequence generation

def build_sequences(
    df: pd.DataFrame,
    seq_len: int = SEQUENCE_LENGTH,
    target_col: str = "batting_team_won",
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) arrays of shape (N, seq_len, n_features) and (N,).

    Sequences are built per match × innings. A sequence at ball t uses
    balls [t-seq_len+1 … t] and the label is the eventual match outcome.
    """
    f_cols = feature_cols or FEATURE_COLS
    X_list, y_list = [], []


    df = df.copy()
    df["innings"] = df["innings"].astype("int8")

    groups = df.groupby(["match_id", "innings"])

    for _, grp in groups:
        grp  = grp.sort_values("balls_bowled").reset_index(drop=True)
        feat = grp[f_cols].values       # (T, n_features)
        labs = grp[target_col].values   # (T,)

        if len(grp) < seq_len:
            continue                    # skip very short innings

        #    the arrays to be reset on every group and the function to return
        #    after the very first group that passed the length check.
        #    Moved to outside — X_list / y_list now correctly accumulate across
        #    ALL groups before the arrays are built and returned.
        for end in range(seq_len, len(grp) + 1, 3):  # step=3 to reduce size
            X_list.append(feat[end - seq_len: end].astype(np.float32))
            y_list.append(labs[end - 1])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    print(f"[sequences] X: {X.shape}, y: {y.shape}, "f"positive rate: {y.mean():.2%}")
    return X, y

# Train / val / test split (temporal)

def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by match date to avoid data leakage.
    Returns (train_df, val_df, test_df).
    """
    match_dates = (
        df.groupby("match_id")["date"].min()
        .sort_values()
        .reset_index()
    )
    n         = len(match_dates)
    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))

    train_ids = set(match_dates.iloc[:train_end]["match_id"])
    val_ids   = set(match_dates.iloc[train_end:val_end]["match_id"])
    test_ids  = set(match_dates.iloc[val_end:]["match_id"])

    train_df = df[df["match_id"].isin(train_ids)]
    val_df   = df[df["match_id"].isin(val_ids)]
    test_df  = df[df["match_id"].isin(test_ids)]

    print(f"[split] train={len(train_ids)} val={len(val_ids)} "f"test={len(test_ids)} matches")
    return train_df, val_df, test_df