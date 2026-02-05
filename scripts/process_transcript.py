#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import json
import requests
import yaml

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_GENERATE_URL", "http://127.0.0.1:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:latest")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS_DIR = BASE_DIR / "prompts"
DEFAULT_EDIT_PROMPT_PATH = DEFAULT_PROMPTS_DIR / "edit_prompt.md"
DEFAULT_SUMMARY_PROMPT_PATH = DEFAULT_PROMPTS_DIR / "summary_prompt.md"


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def call_ollama(
    *,
    url: str,
    model: str,
    prompt: str,
    temperature: float = 0.2,
    timeout_sec: int = 200,
    num_predict: int = 200,
    debug: bool = False,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }

    if debug:
        eprint(f"[debug] POST {url} model={model} timeout={timeout_sec}s num_predict={num_predict}")

    with requests.post(
        url,
        json=payload,
        stream=True,
        timeout=(10, timeout_sec),
    ) as r:
        r.raise_for_status()

        parts = []
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            obj = json.loads(line)
            if "response" in obj:
                parts.append(obj["response"])
            if obj.get("done"):
                break

    return "".join(parts).strip()


def normalize_one_line(text: str) -> str:
    return " ".join(text.strip().split())


def parse_edited_body(text: str) -> str:
    t = text.strip()

    # 保险：把常见前缀剥掉（模型偶尔会手滑）
    prefixes = ["【修订后的正文】", "修订后的正文：", "修订后的正文:", "正文：", "正文:"]
    for p in prefixes:
        if t.startswith(p):
            t = t[len(p):].strip()

    return t


def write_markdown(path: Path, front_matter: dict, body: str):
    fm = yaml.safe_dump(front_matter, allow_unicode=True, sort_keys=False).strip()
    content = (
        "---\n"
        + fm
        + "\n---\n\n"
        + "# 正文\n\n"
        + body.strip()
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def load_prompt(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to transcript txt")
    parser.add_argument("--model", "-m", default=DEFAULT_OLLAMA_MODEL, help="Ollama model tag (default env OLLAMA_MODEL or qwen2.5:latest)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama generate URL (default env OLLAMA_GENERATE_URL or http://127.0.0.1:11434/api/generate)")
    parser.add_argument("--outdir", "-o", default=None, help="Output directory (default: same as input)")
    parser.add_argument("--prefix", default=None, help="Output filename prefix (default: input stem)")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds (default: 180)")
    parser.add_argument("--max-predict", type=int, default=4096, help="Cap for edit num_predict to avoid runaway generations")
    parser.add_argument("--summary-predict", type=int, default=200, help="num_predict for summary step")
    parser.add_argument("--no-summary", action="store_true", help="Skip summary generation/front matter summary")
    parser.add_argument("--edit-prompt", default=str(DEFAULT_EDIT_PROMPT_PATH), help="Path to edit prompt template (default: prompts/edit_prompt.md)")
    parser.add_argument("--summary-prompt", default=str(DEFAULT_SUMMARY_PROMPT_PATH), help="Path to summary prompt template (default: prompts/summary_prompt.md)")
    parser.add_argument("--debug", action="store_true", help="Print debug logs to stderr")
    args = parser.parse_args()

    eprint("[info] starting...")

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else input_path.parent
    prefix = args.prefix or input_path.stem
    output_md = outdir / f"{prefix}.md"

    edit_prompt_template = load_prompt(Path(args.edit_prompt).expanduser().resolve())
    summary_prompt_template = load_prompt(Path(args.summary_prompt).expanduser().resolve())

    raw_text = input_path.read_text(encoding="utf-8").strip()
    eprint(f"[info] loaded input: {input_path} ({len(raw_text)} chars)")

    # For editing: allow enough generation. (Still limited by ctx; long texts may require chunking.)
    num_predict_edit = min(int(len(raw_text) * 1.5), args.max_predict)

    # 1) Edit
    eprint(f"[info] calling ollama for edit... max_predict={num_predict_edit}")
    edit_prompt = edit_prompt_template.format(transcript=raw_text)

    t_edit = time.perf_counter()
    edited_full = call_ollama(
        url=args.ollama_url,
        model=args.model,
        prompt=edit_prompt,
        temperature=args.temperature,
        timeout_sec=args.timeout,
        num_predict=num_predict_edit,
        debug=args.debug,
    )
    eprint(f"[info] edit done in {time.perf_counter() - t_edit:.1f}s")

    edited_body = parse_edited_body(edited_full)
    eprint(f"[info] edit done. body_chars={len(edited_body)}")

    # 2) Summary (metadata only)
    summary = ""
    if not args.no_summary:
        eprint("[info] calling ollama for summary...")
        summary_prompt = summary_prompt_template.format(text=edited_body)

        t_summary = time.perf_counter()
        summary = normalize_one_line(
            call_ollama(
                url=args.ollama_url,
                model=args.model,
                prompt=summary_prompt,
                temperature=args.temperature,
                timeout_sec=args.timeout,
                num_predict=args.summary_predict,
                debug=args.debug,
            )
        )
        eprint(f"[info] summary done in {time.perf_counter() - t_summary:.1f}s")

        # Defensive prefix stripping
        for p in ["核心内容：", "核心内容:", "摘要：", "摘要:", "总结：", "总结:"]:
            if summary.startswith(p):
                summary = summary[len(p):].strip()

    # 3) Minimal YAML
    front_matter = {
        "id": prefix,
        "date": datetime.now().date().isoformat(),
        "source": {"transcript_raw": input_path.name},
        "summary": summary,
        "tags": [],
    }

    write_markdown(output_md, front_matter, edited_body)
    eprint(f"[info] wrote: {output_md}")
    print(f"✅ Done\nMarkdown: {output_md}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        eprint("[error] exception occurred:")
        eprint(str(ex))
        raise
