"""
Migration script: add hardware monitoring columns and tables to ge_memory.db.
Backs up the existing database before modifying.
Safe to re-run (uses IF NOT EXISTS / idempotent ALTER).
"""

import os
import shutil
import sqlite3
import sys
from datetime import datetime

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRAIN_PATH = os.path.join(PARENT, "data", "memory", "ge_memory.db")
BACKUP_DIR = os.path.join(PARENT, "backups", "ge_memory")

def backup():
    os.makedirs(BACKUP_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BACKUP_DIR, f"ge_memory_pre_hw_migration_{ts}.db")
    shutil.copy2(BRAIN_PATH, backup_path)
    print(f"Backup: {backup_path}")
    return backup_path

def migrate():
    print(f"Opening: {BRAIN_PATH}")
    conn = sqlite3.connect(BRAIN_PATH)
    c = conn.cursor()

    new_cols = [
        ("hardware_id", "TEXT"),
        ("cpu_percent", "REAL DEFAULT 0"),
        ("ram_percent", "REAL DEFAULT 0"),
        ("temperature_cpu", "REAL DEFAULT 0"),
    ]
    for col_name, col_type in new_cols:
        try:
            c.execute(f"ALTER TABLE telemetry ADD COLUMN {col_name} {col_type}")
            print(f"  Added column: {col_name}")
        except sqlite3.OperationalError as e:
            if "duplicate column" in str(e):
                print(f"  Column exists (skipped): {col_name}")
            else:
                raise

    c.execute("""
        CREATE TABLE IF NOT EXISTS hardware_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hardware_id TEXT UNIQUE,
            first_seen REAL,
            last_seen REAL,
            session_count INTEGER DEFAULT 0,
            total_tokens INTEGER DEFAULT 0,
            avg_tps REAL,
            cpu_name TEXT,
            cpu_arch TEXT,
            cpu_bits INTEGER,
            cpu_cores INTEGER,
            cpu_physical_cores INTEGER,
            cpu_freq_mhz INTEGER,
            ram_total_gb REAL,
            ram_available_gb REAL,
            os_type TEXT,
            os_version TEXT,
            os_release TEXT,
            python_version TEXT,
            gpu_name TEXT,
            gpu_memory_total_mb INTEGER,
            gpu_available BOOLEAN,
            hardware_json TEXT
        )
    """)
    print("  Created table: hardware_profiles")

    c.execute("""
        CREATE TABLE IF NOT EXISTS hardware_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            hardware_id TEXT,
            cpu_percent REAL,
            ram_percent REAL,
            cpu_temp REAL,
            tokens_per_second REAL,
            response_time REAL,
            model_name TEXT,
            FOREIGN KEY (hardware_id) REFERENCES hardware_profiles(hardware_id)
        )
    """)
    print("  Created table: hardware_performance")

    conn.commit()
    conn.close()
    print("Migration complete.")

if __name__ == "__main__":
    if not os.path.exists(BRAIN_PATH):
        print(f"Brain DB not found at {BRAIN_PATH}. Run GE once to create it.")
        sys.exit(1)
    backup_path = backup()
    migrate()
    print(f"Backup saved at: {backup_path}")
