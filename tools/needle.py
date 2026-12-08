#!/usr/bin/env python3
"""LAB 22 · bonus · cửa 2: needle-in-a-haystack ở context dài (stdlib only).

Chèn một "kim" (mã chuyến ngẫu nhiên) vào văn bản LogiX dài N token ở độ sâu d, rồi hỏi lại mã đó.
Đúng = output chứa nguyên mã. Mỗi (model, độ dài, độ sâu) một lượt, greedy, thinking tắt.

  python3 tools/needle.py --models models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q8_0.gguf \
      --lengths 16384 32768 --depths 0.1 0.5 0.9

Ghi results/bonus/needle.json. Cùng một haystack và cùng mã kim cho mọi model (seed cố định).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "steps"))

from _common import save, stamp, table  # noqa: E402
from servekit.client import complete_sync  # noqa: E402
from servekit.prompts import DATA, NO_THINK  # noqa: E402
from servekit.server import llama_server, version  # noqa: E402

SYSTEM = "Bạn là Trợ lý Vận hành của LogiX-VN. Trả lời ngắn gọn, chỉ dựa trên tài liệu được cung cấp."


def n_tokens(url: str, text: str) -> int:
    req = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.loads(r.read())["tokens"])


def make_needle(rng: random.Random) -> tuple[str, str, str]:
    plate = f"{rng.choice(['29C', '51C', '43C', '15C', '65C'])}-{rng.randint(100, 999)}.{rng.randint(10, 99)}"
    code = f"LX-{rng.choice('ABCDEFGHKMNPRSTUVXY')}{rng.choice('ABCDEFGHKMNPRSTUVXY')}-{rng.randint(1000, 9999)}"
    sentence = f"Ghi chú nội bộ của điều phối: mã chuyến đặc biệt của xe tải biển số {plate} là {code}."
    question = f"Theo tài liệu, mã chuyến đặc biệt của xe tải biển số {plate} là gì? Chỉ trả lời đúng mã chuyến."
    return sentence, question, code


def build_haystack(paras: list[str], target_tokens: int, tok_per_char: float) -> list[str]:
    out, chars, i = [], 0, 0
    goal = target_tokens / tok_per_char
    while chars < goal:
        p = paras[i % len(paras)]
        out.append(p)
        chars += len(p) + 2
        i += 1
    return out


def fit_haystack(url: str, paras: list[str], target: int, tok_per_char: float) -> list[str]:
    """Estimate by characters, then trim paragraph by paragraph with real /tokenize counts until ≤ target."""
    hay = build_haystack(paras, target, tok_per_char)
    for _ in range(8):
        n = n_tokens(url, " ".join(hay))
        if n <= target:
            return hay
        hay = hay[:max(1, int(len(hay) * target / n * 0.998))]
    return hay


def prompt(paras: list[str], depth: float, sentence: str, question: str) -> str:
    k = round(len(paras) * depth)
    doc = " ".join(paras[:k] + [sentence] + paras[k:])
    user = f"<tài_liệu>\n{doc}\n</tài_liệu>\n\n{question}"
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{NO_THINK}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[16384, 32768], help="độ dài haystack (token)")
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--port", type=int, default=8794)
    a = ap.parse_args()

    # sentence-sized units (the text has only 7 paragraphs of ~1.7k tokens: too coarse to hit a token target)
    paras = [x.strip() for x in re.split(r"(?<=[.!?…])\s+", (DATA / "kld_text.txt").read_text(encoding="utf-8")) if x.strip()]
    rng = random.Random(a.seed)
    cases = [(L, d, *make_needle(rng)) for L in a.lengths for d in a.depths]  # same needles for every model
    ctx = max(a.lengths) + 2048  # haystack ≤ length, plus system, question, needle and answer
    rows, tok_per_char = [], None
    for m in a.models:
        name = Path(m).name
        log = ROOT / "results" / "logs" / f"needle-{Path(m).stem}.log"
        with llama_server(m, a.port, ctx, 1, ["-fa", "on"], log=log, wait_s=300) as (url, argv):
            if tok_per_char is None:  # calibrate once on the first model (same tokenizer for every quant)
                sample = " ".join(paras)
                tok_per_char = n_tokens(url, sample) / len(sample)
            for L, depth, sentence, question, code in cases:
                hay = fit_haystack(url, paras, L, tok_per_char)
                p = prompt(hay, depth, sentence, question)
                r = complete_sync(url, {"prompt": p, "n_predict": 64, "temperature": 0, "seed": 0, "cache_prompt": False},
                                  timeout=900)
                ok = r.ok and code.replace(" ", "") in r.text.replace(" ", "")
                row = {"model": name, "target_tokens": L, "prompt_tokens": r.timings.get("prompt_n"), "depth": depth,
                       "code": code, "answer": r.text.strip()[:80], "correct": ok, "ttft_s": r.ttft, "error": r.error}
                rows.append(row)
                print(f"{name:28} {L:>6} tok  depth {depth:.1f}  {'ĐÚNG' if ok else 'SAI '}  TTFT {r.ttft or 0:6.1f}s  → {row['answer']!r}")
    summary = {}
    for r in rows:
        k = f"{r['model']} @ {r['target_tokens']}"
        s = summary.setdefault(k, [0, 0])
        s[0] += r["correct"]
        s[1] += 1
    print(table([[k, f"{c}/{n}"] for k, (c, n) in summary.items()], ["model @ độ dài", "đúng"]))
    (ROOT / "results" / "bonus").mkdir(parents=True, exist_ok=True)
    save("bonus/needle.json", stamp(f"llama.cpp {version()}", ctx=ctx, server_extra=["-fa", "on"], depths=a.depths,
                                    lengths=a.lengths, seed=a.seed, summary={k: {"correct": c, "n": n} for k, (c, n) in summary.items()},
                                    rows=rows))


if __name__ == "__main__":
    main()
