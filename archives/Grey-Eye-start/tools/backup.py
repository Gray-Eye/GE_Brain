import os, sys, zipfile, argparse
from datetime import datetime

_EXCLUDE = {'__pycache__', '.git', '.ipynb_checkpoints', 'models', 'rag_docs', '.venv'}
_EXTS = {'.py', '.md', '.txt', '.json', '.yaml', '.yml', '.env', '.bat', '.sh', '.db'}


def backup(project_root, output_dir=None):
    output_dir = output_dir or os.path.join(project_root, "backups")
    os.makedirs(output_dir, exist_ok=True)
    name = f"ge_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
    path = os.path.join(output_dir, name)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(project_root):
            dirs[:] = [d for d in dirs if d not in _EXCLUDE]
            for f in files:
                if os.path.splitext(f)[1].lower() in _EXTS:
                    fp = os.path.join(root, f)
                    z.write(fp, os.path.relpath(fp, project_root))
    print(f"Backup: {name}  ({os.path.getsize(path)/1024/1024:.1f} MB)")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create project ZIP backup")
    parser.add_argument("root", nargs="?", default=".", help="Project root directory")
    parser.add_argument("--output", help="Output directory (default: <root>/backups)")
    args = parser.parse_args()
    path = backup(os.path.abspath(args.root), args.output)
    assert os.path.exists(path), "Backup file not created"
