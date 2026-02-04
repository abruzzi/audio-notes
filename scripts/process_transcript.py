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

EDIT_PROMPT_TEMPLATE = """你是一名中文文字编辑（不是作者、不是评论员）。

你的任务是把“语音转录文本”整理成一份便于阅读的文章草稿：
- 读起来顺畅、干净、像一篇未完成但可发表的草稿
- 保留作者的第一人称、口语感、思考推进过程
- 允许适度加工（清洗、断句、分段、轻量重写），但禁止过度加工

【总目标】
整理和润色，而不是总结、升华或重写成另一篇文章。

【硬性规则】
- 不得添加原文中不存在的事实、观点、推论或立场
- 不得引入新的比喻、例子、结论、建议或价值判断
- 不得替作者“想明白”，把犹豫或探索改成笃定结论
- 不得为了逻辑完美而重组论证链条（只能做轻量顺序调整）
- 原文语义不清时，只能保留原句或做最小语序调整，严禁猜测补全

【你必须做的编辑工作】
1. 修正明显的错别字、语法问题和识别错误（含中英混杂）
2. 删除口头填充和口癖（如：嗯、呃、这个、然后、就是说、你知道吗）
3. 合并真正重复、且没有新增信息的句子；保留用于强调或递进的重复
4. 合理断句、分段、补充必要标点，使阅读节奏自然
5. 在不改变原意的前提下进行轻量改写：
   - 将过长的口语句拆分为更清晰的句子
   - 将指代不明的“这个 / 那个 / 这样”替换为原文中已明确出现的对象（仅限能确定的情况）
6. 允许使用少量连接词或过渡语（如“所以”“但后来我发现”“更准确地说”），仅用于衔接原意
7. 保留第一人称、口语叙述和思考推进的节奏感

【结构建议（可选）】
- 可以通过自然分段来提升可读性
- 只有在非常确定的情况下，才使用少量小标题；标题必须来自原文概念
- 如果不确定，就不要加标题，只分段

【输出协议（必须严格遵守）】
- 只输出整理后的正文内容本身
- 不要输出任何标签、标题说明或区块标识
- 不要输出修改说明、总结、评价、寒暄或解释
- 不要重复输出原始转录文本
- 不要输出 YAML、元数据或 tags

下面是转录文本：
---
{transcript}
---
"""

SUMMARY_PROMPT_TEMPLATE = """你是一名内容分析助手。

请用 1–2 句话概括下面文章草稿“在谈什么”，用于记录的元数据摘要。

【规则】
- 只能基于原文
- 不评价、不拔高、不延伸
- 不使用列表
- 不超过 120 个字
- 输出必须只有摘要本身，不要任何前缀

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
