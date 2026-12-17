"""Pilot: local LLM (Basalt + Qwen4-35B-A3B) finding personal data in raw decoded documents of gold-1000.

Compares the model's items with the gold spans (gold-1000/docs.jsonl, field `dec`) and with the earlier
gpt-oss-20b run (gold-1000/pii_gptoss20b.jsonl) by the same matching rule. Everything stays local:
the server is 127.0.0.1, raw outputs (contain PII) go to --out (outside the repo); the summary written
with --summary holds counts and speeds only, no document text.

Usage:
  python pii_pilot.py --gold DIR --out RUN_DIR --summary SUMMARY.json [--n-extra 62] [--n-neg 20]
                      [--concurrency 1] [--url http://127.0.0.1:8080] [--limit N]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SYSTEM = (
    "Ти — інструмент пошуку персональних даних у медичних документах українською мовою. "
    "Знайди в тексті всі фрагменти, що ідентифікують людину: ПІБ пацієнта (повні або частини, ініціали з прізвищем), "
    "ПІБ родичів, представників та інших осіб, ПІБ медичного персоналу, номери телефонів, адреси, "
    "номери документів, карток, полісів, ІПН, дати народження. "
    "Не включай назви хвороб, препаратів, закладів, посад без прізвища, епоніми (синдром Дауна тощо). "
    'Відповідай лише JSON-об\'єктом виду {"items":[{"text":"...","category":"..."}]}, де text — фрагмент, '
    "скопійований із документа дослівно, а category — одне з: ПАЦІЄНТ, ОСОБА, ПЕРСОНАЛ, ТЕЛЕФОН, АДРЕСА, НОМЕР, "
    'ДАТА_НАРОДЖЕННЯ. Кожен фрагмент — один раз. Якщо нічого немає, поверни {"items":[]}.'
)
CHUNK = 6000
OVERLAP = 300


def chunks(text: str) -> list[str]:
    if len(text) <= CHUNK:
        return [text]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + CHUNK])
        if i + CHUNK >= len(text):
            break
        i += CHUNK - OVERLAP
    return out


MODEL, REASONING, STREAM = "qwen4", None, False


def call(url: str, text: str, timeout: float = 600) -> dict:
    """One request. With STREAM, time to the first streamed token (≈ prefill) and the rest (≈ decode, incl. any
    reasoning tokens) are measured separately, the same way for every OpenAI-compatible engine."""
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if REASONING:
        body["reasoning_effort"] = REASONING
    if STREAM:
        body.update(stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, finish, usage, content = None, None, {}, ""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if not STREAM:
            resp = json.loads(r.read())
            content = resp["choices"][0]["message"].get("content") or ""
            usage, finish = resp.get("usage") or {}, resp["choices"][0].get("finish_reason")
        else:
            parts = []
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if ttft is None and (d.get("content") or d.get("reasoning") or d.get("reasoning_content")):
                        ttft = time.perf_counter() - t0
                    parts.append(d.get("content") or "")
                    finish = ch.get("finish_reason") or finish
            content = "".join(parts)
    dt = time.perf_counter() - t0
    items, err = [], None
    try:
        m = re.search(r"\{.*\}", content, re.S)
        items = json.loads(m.group(0)).get("items", []) if m else []
    except Exception as e:  # noqa: BLE001
        err = f"parse: {type(e).__name__}"
    return {"items": items, "err": err, "sec": dt, "ttft": ttft, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "finish": finish}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def coverage(text: str, item_texts: list[str]) -> tuple[bytearray, int, int]:
    """Mark chars of `text` covered by occurrences of item texts. Returns (mask, located, not_located)."""
    mask = bytearray(len(text))
    low = text.lower()
    located = missing = 0
    for t in item_texts:
        t = norm(str(t))
        if len(t) < 2:
            continue
        pat = re.compile(r"\s+".join(re.escape(w) for w in t.lower().split(" ")))
        hits = list(pat.finditer(low))
        if hits:
            located += 1
            for h in hits:
                mask[h.start():h.end()] = b"\x01" * (h.end() - h.start())
        else:
            missing += 1
    return mask, located, missing


def score(doc: dict, item_texts: list[str]) -> dict:
    text = doc["dec"]
    mask, located, missing = coverage(text, item_texts)
    found = Counter()
    total = Counter()
    for g in doc["gold"]:
        n = g["end_pos"] - g["start_pos"]
        total[g["label"]] += 1
        if n and sum(mask[g["start_pos"]:g["end_pos"]]) / n >= 0.5:
            found[g["label"]] += 1
    gold_mask = bytearray(len(text))
    for g in doc["gold"]:
        gold_mask[g["start_pos"]:g["end_pos"]] = b"\x01" * (g["end_pos"] - g["start_pos"])
    # items located in the text that touch no gold span
    outside = 0
    low = text.lower()
    for t in item_texts:
        t = norm(str(t))
        if len(t) < 2:
            continue
        pat = re.compile(r"\s+".join(re.escape(w) for w in t.lower().split(" ")))
        hits = list(pat.finditer(low))
        if hits and not any(any(gold_mask[h.start():h.end()]) for h in hits):
            outside += 1
    return {"found": dict(found), "total": dict(total), "items": len(item_texts), "located": located,
            "not_verbatim": missing, "outside_gold": outside}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n-extra", type=int, default=62)
    ap.add_argument("--n-neg", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="c1")
    ap.add_argument("--system-file", help="replace the built-in system prompt (e.g. prompt_policy.txt)")
    ap.add_argument("--model", default="qwen4", help="model name on the server (qwen4 / qwen4:35b-a3b / gpt-oss:20b)")
    ap.add_argument("--reasoning", help="reasoning_effort sent to the server (none, low, ...)")
    ap.add_argument("--stream", action="store_true", help="stream, measuring prefill (TTFT) and decode separately")
    a = ap.parse_args()
    global SYSTEM, MODEL, REASONING, STREAM
    MODEL, REASONING, STREAM = a.model, a.reasoning, a.stream
    if a.system_file:
        SYSTEM = Path(a.system_file).read_text(encoding="utf-8").strip()
    gold = Path(a.gold)
    docs = {d["document_id"]: d for d in map(json.loads, open(gold / "docs.jsonl", encoding="utf-8"))}
    prev = {x["document_id"]: x for x in map(json.loads, open(gold / "pii_gptoss20b.jsonl", encoding="utf-8"))}
    rnd = random.Random(443)
    base = [i for i in prev if i in docs]
    pos = sorted(i for i, d in docs.items() if d["gold"] and i not in prev)
    neg = sorted(i for i, d in docs.items() if not d["gold"] and d["dec"].strip() and i not in prev)
    sample = base + rnd.sample(pos, a.n_extra) + rnd.sample(neg, a.n_neg)
    if a.limit:
        sample = sample[:a.limit]
        base = [i for i in base if i in sample]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, k, c) for i in sample for k, c in enumerate(chunks(docs[i]["dec"]))]
    print(f"docs {len(sample)} (prev {len(base)}, extra {a.n_extra}, neg {a.n_neg}); requests {len(jobs)}; concurrency {a.concurrency}", flush=True)
    res: dict[int, list] = defaultdict(list)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(out / f"raw-{a.tag}.jsonl", "w", encoding="utf-8") as fo:
        futs = {ex.submit(call, a.url, c): (i, k) for i, k, c in jobs}
        for n, f in enumerate(cf.as_completed(futs), 1):
            i, k = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"items": [], "err": f"http: {type(e).__name__}: {e}"[:200], "sec": None,
                     "prompt_tokens": None, "completion_tokens": None, "finish": None}
            r.update(document_id=i, chunk=k)
            res[i].append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            tps = (r["completion_tokens"] or 0) / r["sec"] if r.get("sec") else 0
            print(f"{n}/{len(jobs)} doc {i}#{k} items={len(r['items'])} {r['sec'] or 0:.1f}s "
                  f"in={r['prompt_tokens']} out={r['completion_tokens']} {tps:.0f} tok/s {r['err'] or ''}", flush=True)
    wall = time.perf_counter() - t0

    def agg(scores):
        f, t = Counter(), Counter()
        s = Counter()
        for x in scores:
            f.update(x["found"]); t.update(x["total"])
            for k in ("items", "located", "not_verbatim", "outside_gold"):
                s[k] += x[k]
        return {"recall": round(sum(f.values()) / max(1, sum(t.values())), 4), "found": sum(f.values()),
                "gold": sum(t.values()), "by_label": {k: f"{f[k]}/{t[k]}" for k in sorted(t)}, **s}

    q = {i: score(docs[i], [it.get("text", "") for r in res[i] for it in r["items"] if isinstance(it, dict)]) for i in sample}
    g = {i: score(docs[i], [it.get("text", "") for it in prev[i]["items"]]) for i in base}
    reqs = [r for v in res.values() for r in v]
    ok = [r for r in reqs if r.get("sec")]
    out_tok = sum(r["completion_tokens"] or 0 for r in ok)
    # per-document counts only (no text) for paired comparisons between runs (compare_runs.py)
    (out / f"scores-{a.tag}.json").write_text(json.dumps({str(i): q[i] for i in sample}), encoding="utf-8")

    def med(xs):
        xs = sorted(x for x in xs if x is not None)
        return round(xs[len(xs) // 2], 3) if xs else None

    timing = {}
    if a.stream:
        st = [r for r in ok if r.get("ttft")]
        timing = {
            "ttft_sec_median": med(r["ttft"] for r in st),
            "prefill_tok_s_median": med((r["prompt_tokens"] or 0) / r["ttft"] for r in st),
            "decode_tok_s_median": med(((r["completion_tokens"] or 1) - 1) / (r["sec"] - r["ttft"]) for r in st
                                       if r["sec"] > r["ttft"] and (r["completion_tokens"] or 0) > 1),
            "sum_ttft_share": round(sum(r["ttft"] for r in st) / max(1e-9, sum(r["sec"] for r in st)), 3),
        }
    summary = {
        "tag": a.tag, "model": a.model, "reasoning": a.reasoning, "url": a.url, **timing,
        "concurrency": a.concurrency, "docs": len(sample), "requests": len(reqs),
        "errors": Counter((r["err"] or "").split(":")[0] for r in reqs if r["err"]),
        "finish": Counter(r["finish"] for r in reqs),
        "wall_sec": round(wall, 1), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok), "completion_tokens": out_tok,
        "aggregate_out_tok_s": round(out_tok / wall, 1),
        "per_request_out_tok_s_median": sorted((r["completion_tokens"] or 0) / r["sec"] for r in ok)[len(ok) // 2] if ok else None,
        "sec_per_doc": round(wall / len(sample), 2),
        "model_all": agg(q.values()),
        "model_on_prev38": agg(q[i] for i in base),
        "gptoss20b_on_prev38": agg(g.values()),
        "model_neg_docs_items": sum(q[i]["items"] for i in sample if not docs[i]["gold"]),
    }
    Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
