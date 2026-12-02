import os
import sys
import re
import glob
import shutil
from datetime import datetime

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRAIN_PATH = os.path.join(PARENT, "data", "memory", "ge_memory.db")
BACKUP_DIR = os.path.join(PARENT, "backups", "ge_memory")


def _get_snapshots():
    pattern = os.path.join(BACKUP_DIR, "ge_memory_*.db")
    return sorted(glob.glob(pattern))


def _format_snapshot(fp, index):
    basename = os.path.basename(fp)
    size_kb = os.path.getsize(fp) // 1024
    ts_str = basename.replace("ge_memory_", "").replace(".db", "")
    try:
        dt = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
        formatted_dt = dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        formatted_dt = "unknown date"
    return f"  {index}. {basename}    {size_kb} KB   {formatted_dt}"


def backup():
    os.makedirs(BACKUP_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ge_memory_{ts}.db"
    dest = os.path.join(BACKUP_DIR, filename)
    shutil.copy2(BRAIN_PATH, dest)
    size_kb = os.path.getsize(dest) // 1024
    print(f"Brain backup: {filename} ({size_kb} KB)")
    return dest


def ge_memory_backup():
    try:
        backup()
        print("Brain backup complete.")
    except Exception as e:
        print(f"Brain backup skipped (non-fatal): {e}")


def list_snapshots():
    files = _get_snapshots()
    if not files:
        print("No snapshots found.")
        return
    print(f"Snapshots in backups/ge_memory/:")
    for i, fp in enumerate(files, 1):
        print(_format_snapshot(fp, i))


def restore():
    files = _get_snapshots()
    if not files:
        print("No snapshots found.")
        return
    list_snapshots()
    try:
        choice = input("\nEnter number to restore: ").strip()
        idx = int(choice) - 1
        if idx < 0 or idx >= len(files):
            print("Invalid selection.")
            return
    except ValueError:
        print("Invalid input.")
        return
    selected = files[idx]
    basename = os.path.basename(selected)
    confirm = input(
        f"Restore ge_memory.db from {basename}? "
        f"This will OVERWRITE the current brain. (y/N): "
    ).strip()
    if confirm.lower() != "y":
        print("Restore cancelled.")
        return
    shutil.copy2(selected, BRAIN_PATH)
    print(f"Brain restored from: {basename}")


def prune():
    files = _get_snapshots()
    if len(files) <= 3:
        print(f"No snapshots to prune ({len(files)} snapshots, limit 3).")
        return
    to_delete = files[:-3]
    for fp in to_delete:
        os.remove(fp)
        print(f"Removed: {os.path.basename(fp)}")
    print(f"Pruned {len(to_delete)} snapshot(s). {len(files) - len(to_delete)} remaining.")


def prune_smart():
    files = _get_snapshots()
    if not files:
        print("No snapshots found.")
        return

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    groups = {
        "today": [],
        "yesterday": [],
        "last_week": [],
        "last_month": [],
    }

    pattern = re.compile(r"^ge_memory_\d{8}_\d{6}\.db$")

    for fp in files:
        basename = os.path.basename(fp)
        if not pattern.match(basename):
            print(f"Skipping non-standard filename: {basename}")
            continue
        ts_str = basename.replace("ge_memory_", "").replace(".db", "")
        try:
            dt = datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
        except ValueError:
            print(f"Skipping non-standard filename: {basename}")
            continue
        date_only = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        days_diff = (today - date_only).days

        if days_diff == 0:
            groups["today"].append(fp)
        elif days_diff == 1:
            groups["yesterday"].append(fp)
        elif 7 <= days_diff <= 9:
            groups["last_week"].append(fp)
        elif 28 <= days_diff <= 35:
            groups["last_month"].append(fp)

    to_keep = set()
    kept_info = {}

    for group_name, snapshots in groups.items():
        if not snapshots:
            display = group_name.replace("_", " ")
            print(f"No snapshots found for {display}.")
            continue
        latest = max(snapshots, key=lambda fp: os.path.basename(fp))
        to_keep.add(latest)
        kept_info[group_name] = os.path.basename(latest)
        display = group_name.replace("_", " ")
        print(f"Keeping ({display}): {os.path.basename(latest)}")

    if not to_keep:
        print("No snapshots matched any retention group. Nothing to keep.")

    standard_files = [fp for fp in files if pattern.match(os.path.basename(fp))]
    non_standard_files = [fp for fp in files if not pattern.match(os.path.basename(fp))]

    to_delete = [fp for fp in standard_files if fp not in to_keep]

    if non_standard_files:
        for fp in sorted(non_standard_files):
            print(f"Preserved (non-standard): {os.path.basename(fp)}")

    if not to_delete:
        print("All standard snapshots are already in retention groups. Nothing to delete.")
        return

    for fp in to_delete:
        os.remove(fp)
        print(f"Deleted: {os.path.basename(fp)}")

    kept_count = len(to_keep)
    deleted_count = len(to_delete)
    preserved_count = len(non_standard_files)
    print(f"Prune-smart complete. Kept {kept_count}, deleted {deleted_count}, preserved {preserved_count} non-standard.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in ("backup", "restore", "list", "prune", "prune-smart"):
        print("Usage: python tools/backup_brain.py [backup|restore|list|prune|prune-smart]")
        sys.exit(1)
    cmd = args[0]
    if cmd == "backup":
        backup()
    elif cmd == "restore":
        restore()
    elif cmd == "list":
        list_snapshots()
    elif cmd == "prune":
        prune()
    elif cmd == "prune-smart":
        prune_smart()
