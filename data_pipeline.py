import os
import yaml
import zipfile
import argparse
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

CRICSHEET_URLS = {
    "t20s": "https://cricsheet.org/downloads/t20s.zip",
    "odis": "https://cricsheet.org/downloads/odis.zip",
    "tests": "https://cricsheet.org/downloads/tests.zip",
    "ipl":  "https://cricsheet.org/downloads/ipl.zip",
}

def download_cricsheet(format_key: str, dest_dir: str) -> Path:
    """Download and unzip a Cricsheet YAML archive."""
    url = CRICSHEET_URLS[format_key]
    zip_path = Path(dest_dir) / f"{format_key}.zip"
    out_dir  = Path(dest_dir) / format_key

    if out_dir.exists():
        print(f"[skip] {format_key} already extracted at {out_dir}")
        return out_dir

    print(f"[download] {url}")
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, stream=True, timeout=120)
    r.raise_for_status()
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)

    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    zip_path.unlink()
    print(f"[ok] Extracted to {out_dir}")
    return out_dir.mkdir

# YAML parsing

def parse_yaml_file(filepath: Path) -> list[dict]:
    """
    Parse one Cricsheet YAML file and return a list of ball-level records.
    Returns an empty list if the file cannot be parsed or is incomplete.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            match = yaml.safe_load(f)
    except Exception as e:
        print(f"[warn] Could not parse {filepath.name}: {e}")
        return []

    info    = match.get("info", {})
    innings = match.get("innings", [])

    if not innings or len(innings) < 2:
        return []  # need both innings to know the result

    meta = {
        "match_id":   filepath.stem,
        "match_type": info.get("match_type", "unknown"),
        "venue":      info.get("venue", "unknown"),
        "city":       info.get("city", "unknown"),
        "date":       str(info.get("dates", ["unknown"])[0]),
        "teams":      info.get("teams", [None, None]),
    }

    # Determine winner
    outcome = info.get("outcome", {})
    winner  = outcome.get("winner", None)

    records = []

    for inn_idx, inn_data in enumerate(innings[:2]):
        inn_key  = list(inn_data.keys())[0]          # "1st innings" / "2nd innings"
        inn_info = inn_data[inn_key]
        batting_team = inn_info.get("team", "unknown")

        score      = 0
        wickets    = 0
        balls_bowled = 0
        recent_runs  = []          # sliding window of last 6 balls

        for over_data in inn_info.get("deliveries", []):
            for ball_key, delivery in over_data.items():
                over_num   = int(float(str(ball_key).split(".")[0]))
                ball_in_over = int(str(ball_key).split(".")[1]) if "." in str(ball_key) else 0

                runs_off_bat = delivery.get("runs", {}).get("batter", 0)
                extras       = delivery.get("runs", {}).get("extras", 0)
                total_runs   = delivery.get("runs", {}).get("total", 0)
                is_wicket    = 1 if delivery.get("wickets") else 0

                score        += total_runs
                wickets      += is_wicket
                balls_bowled += 1
                recent_runs.append(total_runs)
                if len(recent_runs) > 6:
                    recent_runs.pop(0)

                records.append({
                    **meta,
                    "innings":       inn_idx + 1,
                    "batting_team":  batting_team,
                    "over":          over_num,
                    "ball":          ball_in_over,
                    "balls_bowled":  balls_bowled,
                    "score":         score,
                    "wickets":       wickets,
                    "runs_off_bat":  runs_off_bat,
                    "extras":        extras,
                    "total_runs":    total_runs,
                    "is_wicket":     is_wicket,
                    "recent_6_balls": sum(recent_runs),
                    "winner":        winner,
                    "batting_team_won": int(batting_team == winner) if winner else None,
                })

    return records

# Cleaning

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with nulls in critical columns and fix dtypes."""
    critical = ["score", "wickets", "balls_bowled", "batting_team_won"]
    df = df.dropna(subset=critical).copy()
    df["batting_team_won"] = df["batting_team_won"].astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Remove tie / no-result matches (batting_team_won would be 0.5 or missing)
    df = df[df["batting_team_won"].isin([0, 1])]
    return df.reset_index(drop=True)

# Main pipeline

def build_dataset(raw_dir: str, output_csv: str, formats: list[str] = None) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    formats = formats or ["t20s", "ipl"]
    all_records = []

    for fmt in formats:
        fmt_dir = raw_path / fmt
        if not fmt_dir.exists():
            fmt_dir = download_cricsheet(fmt, str(raw_path))

        yaml_files = list(fmt_dir.glob("*.yaml"))
        print(f"[{fmt}] Parsing {len(yaml_files)} YAML files …")
        for yf in tqdm(yaml_files):
            all_records.extend(parse_yaml_file(yf))

    if not all_records:
        raise RuntimeError("No records parsed — check your raw data directory.")

    df = pd.DataFrame(all_records)
    df = clean_dataframe(df)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[done] Saved {len(df):,} ball records → {out_path}")
    return df

# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cricsheet → processed CSV")
    parser.add_argument("--input",   default="data/raw",                   help="Raw data directory")
    parser.add_argument("--output",  default="data/processed/matches.csv", help="Output CSV path")
    parser.add_argument("--formats", nargs="+", default=["t20s", "ipl"],   help="Cricsheet formats to include")
    args = parser.parse_args()

    build_dataset(args.input, args.output, args.formats)
