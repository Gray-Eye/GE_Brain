"""Tests for tools.backup — backup function."""

import os
import tempfile
import zipfile

from tools.backup import backup


class TestBackup:
    def test_backup_creates_zip(self, tmp_data_dir):
        # Create a test file structure
        src = os.path.join(tmp_data_dir, "src")
        os.makedirs(src)
        with open(os.path.join(src, "test.py"), "w") as f:
            f.write("print('hello')")
        with open(os.path.join(src, "test.txt"), "w") as f:
            f.write("text content")

        output = os.path.join(tmp_data_dir, "backups")
        path = backup(tmp_data_dir, output_dir=output)

        assert os.path.exists(path)
        assert path.endswith(".zip")
        assert os.path.getsize(path) > 0

        # Verify contents
        with zipfile.ZipFile(path, "r") as z:
            names = z.namelist()
            assert any("src/test.py" in n for n in names)
            assert any("src/test.txt" in n for n in names)

    def test_backup_excludes_pycache(self, tmp_data_dir):
        src = os.path.join(tmp_data_dir, "src")
        os.makedirs(os.path.join(src, "__pycache__"))
        with open(os.path.join(src, "__pycache__", "cache.py"), "w") as f:
            f.write("cached")

        output = os.path.join(tmp_data_dir, "backups")
        path = backup(tmp_data_dir, output_dir=output)

        with zipfile.ZipFile(path, "r") as z:
            names = z.namelist()
            assert not any("__pycache__" in n for n in names)

    def test_backup_default_output(self, tmp_data_dir):
        path = backup(tmp_data_dir)
        expected_dir = os.path.join(tmp_data_dir, "backups")
        assert os.path.exists(expected_dir)
