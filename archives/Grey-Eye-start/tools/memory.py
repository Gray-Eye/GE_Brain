import os, sys, sqlite3, argparse
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "standard"))


def extract(db_path, output_dir):
    if not os.path.exists(db_path):
        print(f"Not found: {db_path}")
        return
    import pandas as pd
    os.makedirs(output_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    ts = datetime.now().strftime('%Y%m%d%H%M')

    df = pd.read_sql_query("SELECT * FROM telemetry", conn)
    if not df.empty:
        p = os.path.join(output_dir, f"{ts}_telemetry.parquet")
        df.to_parquet(p, index=False)
        print(f"Telemetry: {os.path.basename(p)} ({len(df)} rows)")

    try:
        df2 = pd.read_sql_query("SELECT * FROM summaries", conn)
        if not df2.empty:
            p = os.path.join(output_dir, f"{ts}_summaries.parquet")
            df2.to_parquet(p, index=False)
            print(f"Summaries: {os.path.basename(p)} ({len(df2)} rows)")
    except Exception:
        pass
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export memory database to Parquet")
    parser.add_argument("db", nargs="?", default="ge_memory.db", help="Database path")
    parser.add_argument("--output", default=".", help="Output directory")
    args = parser.parse_args()
    extract(os.path.abspath(args.db) if not os.path.exists(args.db) else args.db, os.path.abspath(args.output))

    assert os.path.exists(args.output), "Output directory not created"
