#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from datetime import datetime
from pathlib import Path

import json
import requests
import yaml

OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"

EDIT_PROMPT_TEMPLATE = """你是一名文字编辑，而不是作者。

你的任务是对“语音转录文本”进行整理和修订，而不是创作新内容。

【硬性规则】
- 不得添加原文中不存在的事实、观点或推论
- 不得扩写、拔高、总结原文意思
- 不得引入新的比喻、例子或结论
- 如果原文语义不清，只能保持原样或略微调整语序，不允许猜测

请对下面的转录文本进行以下处理：
1. 修正明显的错别字、语法问题和识别错误
2. 删除无意义的口头填充（例如：嗯、呃、然后、你知道吗、就是说 等）
3. 合并重复或明显多余的句子
4. 在不改变原意的前提下，调整语序，使表达更通顺
5. 保留第一人称和口语叙述风格

【输出协议（必须严格遵守）】
- 只允许输出一个区块：【修订后的正文】
- 不允许输出任何其他内容（包括“修改说明”、总结、评价、寒暄、致谢、额外标题、重复输出）
- 如果无法确定某句含义，只能保持原样或轻微调整语序，不允许猜测

请按协议输出结果。

下面是转录文本：
---
{transcript}
---
"""

SUMMARY_PROMPT_TEMPLATE = """你是一名内容分析助手。

请用 1–2 句话概括下面文本的核心内容，用于作为记录的元数据摘要。

【规则】
- 只能基于原文
- 不评价、不发挥
- 不使用列表
- 不超过 60 个字
- 输出必须只有摘要本身，不要任何前缀（例如“核心内容：”“摘要：”等）

正文如下：
---
{text}
---
"""


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def call_ollama(
    *,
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
        eprint(f"[debug] POST {OLLAMA_GENERATE_URL} model={model} timeout={timeout_sec}s num_predict={num_predict}")

    with requests.post(
        OLLAMA_GENERATE_URL,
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
    """
    Expect only:
      【修订后的正文】
      ...
    If marker missing, fall back to whole text.
    """
    marker_body = "【修订后的正文】"
    t = text.strip()

    if marker_body in t:
        t = t.split(marker_body, 1)[1].strip()

    # If model accidentally echoed marker again, cut at first repetition.
    if marker_body in t:
        t = t.split(marker_body, 1)[0].strip()

    return t.strip()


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to transcript txt")
    parser.add_argument("--model", "-m", default="qwen2.5:latest", help="Ollama model tag")
    parser.add_argument("--outdir", "-o", default=None, help="Output directory (default: same as input)")
    parser.add_argument("--prefix", default=None, help="Output filename prefix (default: input stem)")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds (default: 180)")
    parser.add_argument("--debug", action="store_true", help="Print debug logs to stderr")
    args = parser.parse_args()

    eprint("[info] starting...")

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else input_path.parent
    prefix = args.prefix or input_path.stem
    output_md = outdir / f"{prefix}.md"

    raw_text = input_path.read_text(encoding="utf-8").strip()
    eprint(f"[info] loaded input: {input_path} ({len(raw_text)} chars)")

    # For editing: allow enough generation. (Still limited by ctx; long texts may require chunking.)
    num_predict_edit = int(len(raw_text) * 1.5)

    # 1) Edit
    eprint("[info] calling ollama for edit...")
    edit_prompt = EDIT_PROMPT_TEMPLATE.format(transcript=raw_text)

    edited_full = call_ollama(
        model=args.model,
        prompt=edit_prompt,
        temperature=args.temperature,
        timeout_sec=args.timeout,
        num_predict=num_predict_edit,
        debug=args.debug,
    )

    edited_body = parse_edited_body(edited_full)
    eprint(f"[info] edit done. body_chars={len(edited_body)}")

    # 2) Summary (metadata only)
    eprint("[info] calling ollama for summary...")
    summary_prompt = SUMMARY_PROMPT_TEMPLATE.format(text=edited_body)

    summary = normalize_one_line(
        call_ollama(
            model=args.model,
            prompt=summary_prompt,
            temperature=args.temperature,
            timeout_sec=args.timeout,
            num_predict=200,
            debug=args.debug,
        )
    )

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
