#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

# =========================
# Config
# =========================

# Inbox: WAV files to watch. Override with env INBOX_DIR.
INBOX_DIR = Path(
    os.environ.get("INBOX_DIR", "/Volumes/home/Backup/Audio-DJI-MIC/Walking")
).expanduser().resolve()

# Output: where to write transcript .txt and summary .md. Override with env OUT_DIR.
OUT_DIR = Path(
    os.environ.get("OUT_DIR", "/Volumes/home/Documents/WalkingNotes")
).expanduser().resolve()

# sqlite 固定本地位置（不建议放 iCloud，避免同步锁/冲突）
DB_PATH = Path("~/WavNotes/wavnotes.sqlite3").expanduser()

POLL_SECONDS = 3600  # 1 hour

# 你的 txt -> md 脚本
MD_SCRIPT = Path("~/icodeit/ideas/audio-notes/scripts/process_transcript.py").expanduser()
OLLAMA_MODEL = "qwen2.5:latest"
# 长转录分块参数（传给 process_transcript）
CHUNK_SIZE = 2500
MAX_PREDICT_PER_CHUNK = 3200

# faster-whisper
WHISPER_MODEL_SIZE = "medium"
WHISPER_LANGUAGE = None
WHISPER_DEVICE = "auto"
WHISPER_COMPUTE_TYPE = "auto"
_WHISPER_MODEL = None  # lazy-loaded singleton

# Notifications: Mac banner (osascript). Set False to get only phone (ntfy) notifications.
NOTIFY_ENABLED = True
RESTART_ON_LOOP_ERROR = True  # restart script after a main-loop exception

# Push to phone via ntfy (https://ntfy.sh). Subscribe to NOTIFY_NTFY_TOPIC in the ntfy app.
NOTIFY_PUSH = os.environ.get("NOTIFY_PUSH", "ntfy")  # "ntfy" or "" to disable
NOTIFY_NTFY_TOPIC = os.environ.get("NOTIFY_NTFY_TOPIC", "whisper").strip() or "whisper"

# If a DONE file's path now has content smaller than this, treat as iCloud eviction (don't re-queue).
EVICTION_SIZE_THRESHOLD = 1024  # bytes


# =========================
# Types
# =========================

@dataclass
class Row:
    id: int
    file_path: str
    sha256: str
    status: str
    transcript_path: Optional[str]
    markdown_path: Optional[str]


# =========================
# Helpers
# =========================


def _notify_local(title: str, body: str) -> None:
    """macOS only: display notification via osascript."""
    try:
        if sys.platform == "darwin":
            def esc(s: str) -> str:
                return (s or "").replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                ["osascript", "-e", f'display notification "{esc(body)}" with title "{esc(title)}"'],
                check=False,
                timeout=5,
                capture_output=True,
            )
    except Exception:
        pass


def _notify_push_ntfy(title: str, body: str) -> None:
    """Send to ntfy.sh (iOS/Android). Subscribe to NOTIFY_NTFY_TOPIC in ntfy app."""
    topic = (NOTIFY_NTFY_TOPIC or "whisper").strip() or "whisper"
    try:
        url = f"https://ntfy.sh/{topic}"
        payload = json.dumps({"title": (title or "").strip(), "message": (body or "").strip()}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as _:
            pass
    except Exception:
        pass


def notify(title: str, body: str) -> None:
    """Local notification (macOS) + optional push to phone (ntfy)."""
    if NOTIFY_ENABLED:
        _notify_local(title, body)
    if (NOTIFY_PUSH or "").strip().lower() == "ntfy":
        _notify_push_ntfy(title, body)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_processable_wav(p: Path) -> bool:
    if not p.is_file():
        return False
    if p.suffix.lower() != ".wav":
        return False
    try:
        return p.stat().st_size > 0
    except FileNotFoundError:
        return False


def make_prefix(wav: Path, sha256_hex: str) -> str:
    # 你可以改成你喜欢的命名规则：日期 + hash 前缀更稳
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = sha256_hex[:10]
    stem = wav.stem.replace(" ", "_")
    return f"{stem}_{ts}_{short}"


# =========================
# DB
# =========================

def db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def db_init(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL UNIQUE,
            sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            transcript_path TEXT,
            markdown_path TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);")
    conn.commit()


def db_upsert_new(
    conn: sqlite3.Connection,
    file_path: str,
    sha256_hex: str,
    current_size: Optional[int] = None,
) -> None:
    # 如果已经存在：
    # - sha 相同：不动
    # - sha 不同：若已是 DONE 且 current_size 很小，视为 iCloud 腾出空间后的占位，不重置
    # - 否则：重置为 NEW（说明同路径文件内容变了）
    cur = conn.execute("SELECT sha256, status FROM items WHERE file_path = ?", (file_path,))
    row = cur.fetchone()

    if row is None:
        conn.execute(
            """
            INSERT INTO items (file_path, sha256, status, created_at, updated_at)
            VALUES (?, ?, 'NEW', ?, ?)
            """,
            (file_path, sha256_hex, now_iso(), now_iso()),
        )
    else:
        old_sha, old_status = row
        if old_sha != sha256_hex:
            if old_status == "DONE" and current_size is not None and current_size < EVICTION_SIZE_THRESHOLD:
                # Likely iCloud eviction: local copy removed to save space; keep DONE.
                pass
            else:
                conn.execute(
                    """
                    UPDATE items
                    SET sha256 = ?, status = 'NEW',
                        transcript_path = NULL, markdown_path = NULL, error = NULL,
                        updated_at = ?
                    WHERE file_path = ?
                    """,
                    (sha256_hex, now_iso(), file_path),
                )

    conn.commit()


def db_fetch_next_work(conn: sqlite3.Connection) -> Optional[Row]:
    # 优先处理 NEW，其次 TRANSCRIBED（断点续跑）
    cur = conn.execute(
        """
        SELECT id, file_path, sha256, status, transcript_path, markdown_path
        FROM items
        WHERE status IN ('NEW', 'TRANSCRIBED', 'ERROR')
        ORDER BY
          CASE status
            WHEN 'NEW' THEN 0
            WHEN 'TRANSCRIBED' THEN 1
            WHEN 'ERROR' THEN 2
          END,
          id ASC
        LIMIT 1
        """
    )
    r = cur.fetchone()
    if not r:
        return None
    return Row(*r)


def db_set_status(
    conn: sqlite3.Connection,
    item_id: int,
    status: str,
    transcript_path: Optional[str] = None,
    markdown_path: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    conn.execute(
        """
        UPDATE items
        SET status = ?,
            transcript_path = COALESCE(?, transcript_path),
            markdown_path = COALESCE(?, markdown_path),
            error = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (status, transcript_path, markdown_path, error, now_iso(), item_id),
    )
    conn.commit()


# =========================
# Pipeline steps
# =========================

def get_whisper_model():
    """Load faster-whisper model once to avoid repeated heavy init."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _WHISPER_MODEL


def transcribe_wav_to_txt(wav_path: Path, out_txt: Path) -> None:
    model = get_whisper_model()

    segments, _info = model.transcribe(
        str(wav_path),
        language=WHISPER_LANGUAGE,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    lines = []
    for seg in segments:
        t = (seg.text or "").strip()
        if t:
            lines.append(t)

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_md_script(transcript_txt: Path, outdir: Path, prefix: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(MD_SCRIPT),
        "-i", str(transcript_txt),
        "-o", str(outdir),
        "-m", OLLAMA_MODEL,
        "--chunk-size", str(CHUNK_SIZE),
        "--max-predict-per-chunk", str(MAX_PREDICT_PER_CHUNK),
    ]
    subprocess.run(cmd, check=True)
    return outdir / f"{prefix}.md"


def process_item(conn: sqlite3.Connection, row: Row) -> None:
    wav = Path(row.file_path)

    if not wav.exists():
        db_set_status(conn, row.id, "ERROR", error="file missing")
        notify("WavNotes: Error", f"{wav.name}: file missing")
        return

    prefix = make_prefix(wav, row.sha256)
    transcript_txt = OUT_DIR / f"{prefix}.txt"
    t0 = time.perf_counter()

    try:
        if row.status == "NEW":
            eprint(f"[asr] {wav.name} -> {transcript_txt.name}")
            t_asr = time.perf_counter()
            transcribe_wav_to_txt(wav, transcript_txt)
            eprint(f"[asr] done in {time.perf_counter() - t_asr:.1f}s")
            db_set_status(conn, row.id, "TRANSCRIBED", transcript_path=str(transcript_txt), error=None)

        # DONE 阶段：调用你已有脚本生成 markdown
        # 如果上次已经有 transcript_path，就复用
        tpath = Path(row.transcript_path) if row.transcript_path else transcript_txt
        if not tpath.exists():
            # transcript 不见了，回退重做
            eprint(f"[warn] transcript missing, re-transcribe: {wav.name}")
            transcribe_wav_to_txt(wav, transcript_txt)
            tpath = transcript_txt
            db_set_status(conn, row.id, "TRANSCRIBED", transcript_path=str(tpath), error=None)

        eprint(f"[md] {tpath.name} -> {prefix}.md")
        t_md = time.perf_counter()
        md_path = run_md_script(tpath, OUT_DIR, prefix)
        eprint(f"[md] done in {time.perf_counter() - t_md:.1f}s")
        db_set_status(conn, row.id, "DONE", markdown_path=str(md_path), error=None)
        eprint(f"[ok] {wav.name} -> {md_path.name} (total {time.perf_counter() - t0:.1f}s)")
        notify("WavNotes: Done", f"{wav.name} → {md_path.name}")

    except Exception as e:
        db_set_status(conn, row.id, "ERROR", error=str(e))
        eprint(f"[err] {wav.name}: {e}")
        notify("WavNotes: Error", f"{wav.name}: {e}")


# =========================
# Main loop
# =========================

def scan_and_register(
    conn: sqlite3.Connection,
    last_seen_sizes: dict[str, int],
) -> None:
    """Register WAVs in DB. Only register when file size is stable across two polls
    (avoids processing iCloud placeholders or half-synced files multiple times)."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    current_sizes: dict[str, int] = {}
    for wav in sorted(
        p for p in INBOX_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    ):
        if not is_processable_wav(wav):
            continue
        try:
            size = wav.stat().st_size
        except (OSError, FileNotFoundError):
            continue
        path_str = str(wav.resolve())
        current_sizes[path_str] = size
        # Only register when size was already seen in previous poll (stable file)
        if last_seen_sizes.get(path_str) == size:
            sha = sha256_file(wav)
            db_upsert_new(conn, path_str, sha, current_size=size)
    last_seen_sizes.clear()
    last_seen_sizes.update(current_sizes)


def main():
    if not MD_SCRIPT.exists():
        raise FileNotFoundError(f"MD_SCRIPT not found: {MD_SCRIPT}")

    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = db_connect()
    db_init(conn)
    last_seen_sizes: dict[str, int] = {}  # path -> size from previous poll (iCloud stability)

    eprint(f"[watch] {INBOX_DIR}")
    eprint(f"[out]   {OUT_DIR}")
    eprint(f"[db]    {DB_PATH}")
    eprint(f"[poll]  {POLL_SECONDS}s")
    eprint(f"[md]    {MD_SCRIPT}")
    eprint(f"[model] {OLLAMA_MODEL}")
    eprint(f"[asr]   faster-whisper {WHISPER_MODEL_SIZE} lang={WHISPER_LANGUAGE}")
    if (NOTIFY_PUSH or "").strip().lower() == "ntfy":
        eprint(f"[push]  ntfy topic={NOTIFY_NTFY_TOPIC} (phone notifications enabled)")

    while True:
        try:
            scan_and_register(conn, last_seen_sizes)
            row = db_fetch_next_work(conn)
            if row:
                process_item(conn, row)
            else:
                time.sleep(POLL_SECONDS)
        except Exception as loop_err:
            eprint(f"[loop err] {loop_err}")
            notify("WavNotes: Error", str(loop_err))
            if RESTART_ON_LOOP_ERROR:
                eprint("[restart] re-executing in 5s...")
                time.sleep(5)
                os.execv(sys.executable, [sys.executable] + sys.argv)
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
