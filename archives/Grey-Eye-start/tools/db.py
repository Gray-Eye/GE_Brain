import sqlite3, os, sys, argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "standard"))


def inspect(db, tables=None, sample=3):
    if not os.path.exists(db):
        print(f"Not found: {db}")
        return
    print(f"{os.path.basename(db)}  ({os.path.getsize(db)/1024:.1f} KB)\n")
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name!='sqlite_sequence'")
    for (name,) in cur.fetchall():
        if tables and name not in tables:
            continue
        cur.execute(f"PRAGMA table_info({name})")
        cols = cur.fetchall()
        cur.execute(f"SELECT COUNT(*) FROM {name}")
        count = cur.fetchone()[0]
        print(f"  {name}  ({count} rows)")
        for cid, cname, ctype, notnull, default, pk in cols:
            print(f"    {cname:20} {ctype:10} {'PK' if pk else ''}")
        if count and sample:
            cur.execute(f"SELECT * FROM {name} LIMIT {sample}")
            for r in cur.fetchall():
                print(f"    {r}")
        print()
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect SQLite databases")
    parser.add_argument("db", nargs="?", help="Database path")
    parser.add_argument("--tables", help="Filter tables (comma-separated)")
    parser.add_argument("--sample", type=int, default=3, help="Sample rows (0 to skip)")
    args = parser.parse_args()
    if args.db:
        inspect(os.path.abspath(args.db), set(args.tables.split(",")) if args.tables else None, args.sample)
    else:
        parser.print_help()
