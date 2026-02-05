#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import json
import requests
import yaml

# -----------------------------
# Defaults / Paths
# -----------------------------
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_GENERATE_URL", "http://127.0.0.1:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:latest")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS_DIR = BASE_DIR / "prompts"
DEFAULT_EDIT_PROMPT_PATH = DEFAULT_PROMPTS_DIR / "edit_prompt.md"
DEFAULT_SUMMARY_PROMPT_PATH = DEFAULT_PROMPTS_DIR / "summary_prompt.md"


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


# -----------------------------
# Ollama caller (streaming)
# -----------------------------
def call_ollama(
    *,
    url: str,
    model: str,
    prompt: str,
    temperature: float = 0.2,
    timeout_sec: int = 300,
    num_predict: int = 4096,
    num_ctx: int = 16384,
    debug: bool = False,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }

    if debug:
        eprint(f"[debug] POST {url} (ctx={num_ctx}, predict={num_predict}, temp={temperature})")

    full_response: list[str] = []
    try:
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(10, timeout_sec),
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                obj = json.loads(line)
                if "response" in obj:
                    chunk = obj["response"]
                    full_response.append(chunk)
                    if debug:
                        print(".", end="", file=sys.stderr, flush=True)
                if obj.get("done"):
                    break
    except requests.exceptions.RequestException as e:
        eprint(f"\n[error] Ollama connection failed: {e}")
        sys.exit(1)

    if debug:
        eprint("\n")

    return "".join(full_response).strip()


# -----------------------------
# Output cleaning
# -----------------------------
def clean_llm_output(text: str) -> str:
    """Strip code fences and common leading boilerplate."""
    t = (text or "").strip()
    if not t:
        return ""

    # 1) Remove Markdown code fences
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()

    # 2) Strip common prefixes (single-pass)
    bad_prefixes = ["修订后的正文", "整理后的正文", "摘要", "核心内容", "正文：", "正文:"]
    for p in bad_prefixes:
        if t.startswith(f"【{p}】"):
            t = t[len(p) + 2 :].strip()
        if t.startswith(f"{p}："):
            t = t[len(p) + 1 :].strip()
        if t.startswith(f"{p}:"):
            t = t[len(p) + 1 :].strip()

    # 3) If model outputs '# 正文' at the top, strip it
    if t.startswith("# 正文"):
        t = t[len("# 正文") :].lstrip()

    # 4) Strip a common “lead-in” first line
    bad_leading_lines = ("以下为", "下面为", "整理结果", "整理后的", "修订后的")
    lines = t.splitlines()
    if lines and any(lines[0].strip().startswith(x) for x in bad_leading_lines):
        t = "\n".join(lines[1:]).strip()

    return t


# -----------------------------
# Markdown IO
# -----------------------------
def write_markdown(path: Path, front_matter: dict, body: str):
    fm = yaml.safe_dump(front_matter, allow_unicode=True, sort_keys=False).strip()
    content = f"---\n{fm}\n---\n\n# 正文\n\n{(body or '').strip()}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def read_markdown(path: Path) -> tuple[dict, str]:
    content = path.read_text(encoding="utf-8")
    if not content.strip().startswith("---"):
        raise ValueError(f"Not a front-matter markdown file: {path}")

    parts = content.split("\n---\n", 2)
    if len(parts) < 3:
        parts = content.split("---", 2)
        if len(parts) < 3:
            raise ValueError(f"Could not parse YAML front matter in: {path}")

    fm_str = parts[1].strip()
    rest = parts[2]
    body = rest.split("# 正文", 1)[1].strip() if "# 正文" in rest else rest.strip()
    front_matter = yaml.safe_load(fm_str) or {}
    return front_matter, body


# -----------------------------
# Chunking (Whisper-friendly)
# -----------------------------
def split_into_chunks(text: str, max_chars: int) -> list[str]:
    """
    Optimized for Whisper-style transcripts (many newlines, little punctuation).
    - Prefer splitting on line boundaries.
    - Avoid cutting a line in half unless a single line exceeds max_chars.
    """
    text = (text or "").strip()
    if not text:
        return []
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for ln in lines:
        # If one line is too long, flush buffer then hard split the line.
        if len(ln) > max_chars:
            if buf:
                chunks.append("\n".join(buf).strip())
                buf, buf_len = [], 0

            start = 0
            while start < len(ln):
                end = min(start + max_chars, len(ln))
                chunks.append(ln[start:end].strip())
                start = end
            continue

        add_len = len(ln) + (1 if buf else 0)  # +1 for newline if buffer not empty
        if buf and (buf_len + add_len > max_chars):
            chunks.append("\n".join(buf).strip())
            buf, buf_len = [ln], len(ln)
        else:
            buf.append(ln)
            buf_len += add_len if buf_len else len(ln)

    if buf:
        chunks.append("\n".join(buf).strip())

    return chunks


def break_long_paragraphs(text: str, max_sentences: int = 4) -> str:
    """Split any paragraph with more than max_sentences sentence endings into shorter paragraphs."""
    if not text or max_sentences < 1:
        return text
    # Sentence-ending chars (Chinese + common)
    endings = r"[。？！]"
    paras = re.split(r"\n\s*\n", text)
    out = []
    for p in paras:
        p = p.strip()
        if not p:
            continue
        # Count sentence endings in this paragraph
        parts = re.split(f"({endings})", p)
        # parts is like ["sent1", "。", "sent2", "？", ...]; pair them back
        sentences: list[str] = []
        buf = ""
        for i, part in enumerate(parts):
            buf += part
            if part and re.match(endings, part):
                sentences.append(buf.strip())
                buf = ""
        if buf.strip():
            sentences.append(buf.strip())
        n = len(sentences)
        if n <= max_sentences:
            out.append(p)
            continue
        # Rejoin sentences into groups of ~max_sentences, then join groups with \n\n
        group_size = max(2, (n + max_sentences - 1) // max_sentences)
        for j in range(0, n, group_size):
            block = "".join(sentences[j : j + group_size])
            if block.strip():
                out.append(block)
    return "\n\n".join(out)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Clean transcript & generate summary.")
    parser.add_argument("--input", "-i", required=True, help="Input file path (.txt or .md)")
    parser.add_argument("--outdir", "-o", default=None, help="Output directory for .md (default: same dir as input)")
    parser.add_argument("--summary-only", action="store_true", help="Only regenerate summary for an existing .md")
    parser.add_argument("--model", "-m", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ctx", type=int, default=16384, help="Context window size")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2500,
        help="For long transcripts: split into segments of this many chars, edit each with same prompt, then combine (0=disable). Default 2500.",
    )
    parser.add_argument(
        "--max-predict-per-chunk",
        type=int,
        default=3200,
        help="When chunking: max tokens to generate per chunk (limits output length per segment). Default 3200.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--debug", action="store_true")
    args, _unknown = parser.parse_known_args()

    input_path = Path(args.input).expanduser().resolve()
    edit_prompt_path = Path(DEFAULT_EDIT_PROMPT_PATH)
    summary_prompt_path = Path(DEFAULT_SUMMARY_PROMPT_PATH)

    edit_tmpl = edit_prompt_path.read_text(encoding="utf-8")
    sum_tmpl = summary_prompt_path.read_text(encoding="utf-8")

    # -------------------------
    # Summary-only mode
    # -------------------------
    if args.summary_only:
        eprint("[info] mode: summary-only")
        fm, body = read_markdown(input_path)
        p = sum_tmpl.format(text=body)
        raw_sum = call_ollama(
            url=DEFAULT_OLLAMA_URL,
            model=args.model,
            prompt=p,
            temperature=min(args.temperature, 0.15),
            num_ctx=args.ctx,
            debug=args.debug,
        )
        fm["summary"] = clean_llm_output(raw_sum).replace("\n", " ")
        write_markdown(input_path, fm, body)
        print(f"✅ Summary updated: {input_path}")
        return

    # -------------------------
    # Full processing mode
    # -------------------------
    raw_text = input_path.read_text(encoding="utf-8").strip()
    chunk_size = args.chunk_size
    use_chunks = chunk_size > 0 and len(raw_text) > chunk_size

    if use_chunks:
        chunks = split_into_chunks(raw_text, chunk_size)
        max_predict_chunk = args.max_predict_per_chunk
        eprint(f"[info] editing {input_path.name} in {len(chunks)} chunks (chunk_size={chunk_size}, max_predict_per_chunk={max_predict_chunk})...")

        # Same prompt for every chunk; one line so model knows to output only this segment.
        segment_note = "以下是长转录中的一段。只输出本段整理结果，不要总结或连接上下文。\n\n"

        body_parts: list[str] = []
        for i, seg in enumerate(chunks):
            eprint(f"[info] chunk {i + 1}/{len(chunks)} ({len(seg)} chars)")
            p_edit = segment_note + edit_tmpl.format(transcript=seg)
            # Limit output length per chunk so no runaway long output.
            num_predict = min(max(1200, int(len(seg) * 1.2) + 400), max_predict_chunk)

            edited_raw = call_ollama(
                url=DEFAULT_OLLAMA_URL,
                model=args.model,
                prompt=p_edit,
                temperature=min(args.temperature, 0.15),
                num_predict=num_predict,
                num_ctx=args.ctx,
                debug=args.debug,
            )
            body_parts.append(clean_llm_output(edited_raw))

        body = "\n\n".join([p for p in body_parts if p.strip()])
    else:
        eprint(f"[info] editing {input_path.name}...")
        p_edit = edit_tmpl.format(transcript=raw_text)
        edited_raw = call_ollama(
            url=DEFAULT_OLLAMA_URL,
            model=args.model,
            prompt=p_edit,
            temperature=min(args.temperature, 0.15),
            num_predict=4096,
            num_ctx=args.ctx,
            debug=args.debug,
        )
        body = clean_llm_output(edited_raw)

    # Post-pass: split any remaining long run-on paragraphs (e.g. from later chunks)
    body = break_long_paragraphs(body, max_sentences=4)

    # -------------------------
    # Summary
    # -------------------------
    eprint("[info] generating summary...")
    p_sum = sum_tmpl.format(text=body)
    sum_raw = call_ollama(
        url=DEFAULT_OLLAMA_URL,
        model=args.model,
        prompt=p_sum,
        temperature=min(args.temperature, 0.15),
        num_ctx=args.ctx,
        debug=args.debug,
    )
    summary = clean_llm_output(sum_raw).replace("\n", " ")

    # -------------------------
    # Write output
    # -------------------------
    if args.outdir:
        out_dir = Path(args.outdir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{input_path.stem}.md"
    else:
        out_path = input_path.with_suffix(".md")
    fm = {
        "id": input_path.stem,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "summary": summary,
        "tags": [],
    }
    write_markdown(out_path, fm, body)
    print(f"✅ Success: {out_path}")


if __name__ == "__main__":
    main()
