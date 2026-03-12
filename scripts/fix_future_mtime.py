#!/usr/bin/env python3
"""Fix files whose modification time is in the future (e.g. from phone/NAS copy).
Sets their mtime to now so backups and sorting behave correctly.
Usage:
  python3 scripts/fix_future_mtime.py /Volumes/home/Backup/Audio-DJI-MIC   # dry run
  python3 scripts/fix_future_mtime.py /Volumes/home/Backup/Audio-DJI-MIC --fix
"""

import argparse
import os
import sys
from pathlib import Path
from time import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix future mtime on files in a directory.")
    parser.add_argument("dir", type=Path, help="Directory to scan (e.g. /Volumes/home/Backup/Audio-DJI-MIC)")
    parser.add_argument("--fix", action="store_true", help="Actually change mtime (default: dry run)")
    parser.add_argument("--ext", default=".wav", help="Only touch files with this extension (default: .wav)")
    parser.add_argument("--all", action="store_true", dest="all_exts", help="Touch any file, not just .wav")
    args = parser.parse_args()

    root = args.dir.expanduser().resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        sys.exit(1)

    now = time()
    future_files: list[tuple[Path, float]] = []

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if not args.all_exts and p.suffix.lower() != args.ext.lower():
            continue
        try:
            mtime = p.stat().st_mtime
            if mtime > now:
                future_files.append((p, mtime))
        except OSError as e:
            print(f"Skip {p}: {e}", file=sys.stderr)

    if not future_files:
        print("No files with mtime in the future.")
        return

    print(f"Found {len(future_files)} file(s) with mtime in the future:")
    for path, mtime in sorted(future_files, key=lambda x: x[0]):
        from datetime import datetime
        dt = datetime.fromtimestamp(mtime)
        print(f"  {path.relative_to(root)}  mtime={dt.isoformat()}")

    if args.fix:
        for path, _ in future_files:
            try:
                os.utime(path, (now, now))
                print(f"Fixed: {path.relative_to(root)}")
            except OSError as e:
                print(f"Error fixing {path}: {e}", file=sys.stderr)
        print("Done.")
    else:
        print("\nDry run. Run with --fix to set their mtime to now.")


if __name__ == "__main__":
    main()
