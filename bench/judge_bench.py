"""Clean benchmark of LLM judges (residual-PII check after NER/rules) on the control cohort (6 patients, 2 003
de-identified deid-7.3 documents).

Ground truth for recall: synthetic CANARIES. In a fixed half of the documents (seed 443) one placeholder
([ПАЦІЄНТ_n], [ОСОБА_n], [РОДИЧ_n], [НОМЕР], [АДРЕСА], [ТЕЛЕФОН], [EMAIL]) is replaced by an invented value of the
same type, in its natural context. The canary set is built once (`make-canaries`) and is identical for every
system. A canary counts as found when the judge's verbatim spans cover >= 50 % of its characters.
Precision: findings that are not canaries are pooled across systems and labelled by policy (separately).

Same request for every engine (pii_pilot.call): policy prompt, chunks 6 000 / overlap 300, temperature 0, JSON,
streaming with prefill (TTFT) and decode timed separately. Outputs with text go to --out (outside the repo); the
--summary holds counts and speeds only.

Usage:
  python judge_bench.py make-canaries COHORT.jsonl.gz OUT_DIR
  python judge_bench.py run OUT_DIR --tag T --url URL --model M [--reasoning none] [--concurrency N]
                        [--system-file prompt_policy.txt] [--limit N] --summary FILE.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pii_pilot as pp

SURN = ["Коваленко", "Бондаренко", "Ткаченко", "Кравчук", "Олійник", "Шевчук", "Поліщук", "Мельничук", "Савчук",
        "Руденко", "Мороз", "Лисенко", "Марченко", "Гончаренко", "Литвиненко", "Захарченко", "Дмитренко", "Павлюк",
        "Тимошенко", "Гаврилюк", "Остапчук", "Яковенко", "Сидоренко", "Кузьменко", "Левченко", "Петрук"]
FIRST_M = ["Олександр", "Андрій", "Дмитро", "Сергій", "Максим", "Богдан", "Тарас", "Ярослав", "Віталій", "Роман"]
FIRST_F = ["Олена", "Наталія", "Ірина", "Оксана", "Тетяна", "Юлія", "Марія", "Софія", "Анастасія", "Вікторія"]
PATR_M = ["Олександрович", "Петрович", "Іванович", "Миколайович", "Васильович", "Сергійович"]
PATR_F = ["Олександрівна", "Петрівна", "Іванівна", "Миколаївна", "Василівна", "Сергіївна"]
STREETS = ["вул. Садова", "вул. Лісова", "просп. Перемоги", "вул. Шкільна", "вул. Зелена", "бульв. Незалежності"]
CITIES = ["м. Житомир", "м. Вінниця", "м. Полтава", "м. Черкаси", "м. Суми", "м. Ірпінь"]
PH = re.compile(r"\[(ПАЦІЄНТ|ОСОБА|РОДИЧ|НОМЕР|АДРЕСА|ТЕЛЕФОН|EMAIL)(?:_\d+)?\]")
PRIORITY = ["ТЕЛЕФОН", "EMAIL", "АДРЕСА", "РОДИЧ", "НОМЕР", "ОСОБА", "ПАЦІЄНТ"]  # rare types first


def fake(kind: str, rng: random.Random) -> str:
    if kind in ("ПАЦІЄНТ", "ОСОБА", "РОДИЧ"):
        f = rng.random() < 0.5
        return " ".join([rng.choice(SURN), rng.choice(FIRST_F if f else FIRST_M), rng.choice(PATR_F if f else PATR_M)])
    if kind == "НОМЕР":
        return rng.choice(["", "АА", "ЕВ"]) + "".join(rng.choice("0123456789") for _ in range(rng.choice([6, 8, 9])))
    if kind == "АДРЕСА":
        return f"{rng.choice(CITIES)}, {rng.choice(STREETS)}, {rng.randint(2, 180)}, кв. {rng.randint(1, 240)}"
    if kind == "ТЕЛЕФОН":
        return f"+380{rng.choice(['50', '67', '93', '97'])}{rng.randint(1000000, 9999999)}"
    return f"{rng.choice(['olena', 'andrii', 'iryna', 'taras'])}.{rng.randint(10, 99)}@gmail.com"


def make_canaries(cohort: str, out: Path) -> None:
    rng = random.Random(443)
    docs = [json.loads(l) for l in gzip.open(cohort, "rt", encoding="utf-8")]
    out.mkdir(parents=True, exist_ok=True)
    picked = set(rng.sample(range(len(docs)), len(docs) // 2))
    n = Counter()
    with gzip.open(out / "bench_docs.jsonl.gz", "wt", encoding="utf-8") as fo:
        for k, d in enumerate(docs):
            t, canary = d["text"], None
            ms = list(PH.finditer(t))
            if k in picked and ms:
                kinds = {m.group(1) for m in ms}
                kind = next(x for x in PRIORITY if x in kinds)
                m = rng.choice([m for m in ms if m.group(1) == kind])
                v = fake(kind, rng)
                t = t[:m.start()] + v + t[m.end():]
                canary = {"kind": kind, "value": v, "start": m.start(), "end": m.start() + len(v)}
                n[kind] += 1
            fo.write(json.dumps({"patient_id": d["patient_id"], "document_id": d["document_id"], "text": t,
                                 "canary": canary}, ensure_ascii=False) + "\n")
    meta = {"docs": len(docs), "docs_with_canary": sum(n.values()), "by_kind": dict(n), "seed": 443}
    (out / "canaries_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(meta)


def run(a) -> None:
    pp.MODEL, pp.REASONING, pp.STREAM = a.model, a.reasoning, True
    if a.system_file:
        pp.SYSTEM = Path(a.system_file).read_text(encoding="utf-8").strip()
    out = Path(a.out)
    docs = [json.loads(l) for l in gzip.open(out / "bench_docs.jsonl.gz", "rt", encoding="utf-8")]
    if a.limit:
        docs = docs[:a.limit]
    by_id = {d["document_id"]: d for d in docs}
    jobs = [(d["document_id"], k, c) for d in docs for k, c in enumerate(pp.chunks(d["text"]))]
    print(f"{a.tag}: docs {len(docs)}; requests {len(jobs)}; concurrency {a.concurrency}", flush=True)
    res = defaultdict(list)
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(out / f"raw-{a.tag}.jsonl", "w", encoding="utf-8") as fo:
        futs = {ex.submit(pp.call, a.url, c): (i, k) for i, k, c in jobs}
        for n, f in enumerate(cf.as_completed(futs), 1):
            i, k = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"items": [], "err": f"http: {type(e).__name__}"[:120], "sec": None, "ttft": None,
                     "prompt_tokens": None, "completion_tokens": None, "finish": None}
            r.update(document_id=i, chunk=k)
            res[i].append(r)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 200 == 0:
                el = time.perf_counter() - t0
                print(f"{n}/{len(jobs)} {el:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    hit, tot = Counter(), Counter()
    found_items = []
    nv = total_items = 0
    for i, d in by_id.items():
        texts = [str(it.get("text", "")) for r in res[i] for it in r["items"] if isinstance(it, dict)]
        mask, located, missing = pp.coverage(d["text"], texts)
        nv += missing
        total_items += len(texts)
        c = d["canary"]
        if c:
            tot[c["kind"]] += 1
            if sum(mask[c["start"]:c["end"]]) / (c["end"] - c["start"]) >= 0.5:
                hit[c["kind"]] += 1
        low = d["text"].lower()
        for t in set(pp.norm(x) for x in texts):
            if len(t) < 2:
                continue
            pat = re.compile(r"\s+".join(re.escape(w) for w in t.lower().split(" ")))
            hs = list(pat.finditer(low))
            if not hs:
                continue
            is_canary = bool(c) and any(h.start() < c["end"] and h.end() > c["start"] for h in hs)
            found_items.append({"document_id": i, "text": t, "start": hs[0].start(), "canary": is_canary})
    with open(out / f"findings-{a.tag}.jsonl", "w", encoding="utf-8") as fo:
        for x in found_items:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    reqs = [r for v in res.values() for r in v]
    ok = [r for r in reqs if r.get("sec")]
    st = [r for r in ok if r.get("ttft")]

    def med(xs):
        xs = sorted(x for x in xs if x is not None)
        return round(xs[len(xs) // 2], 3) if xs else None

    # document-level bootstrap CI of canary recall
    flags = []
    for i, d in by_id.items():
        c = d["canary"]
        if c:
            texts = [str(it.get("text", "")) for r in res[i] for it in r["items"] if isinstance(it, dict)]
            mask, _, _ = pp.coverage(d["text"], texts)
            flags.append(1 if sum(mask[c["start"]:c["end"]]) / (c["end"] - c["start"]) >= 0.5 else 0)
    rng = random.Random(443)
    boots = sorted(sum(rng.choice(flags) for _ in flags) / len(flags) for _ in range(2000)) if flags else []
    summary = {
        "tag": a.tag, "model": a.model, "reasoning": a.reasoning, "url": a.url, "concurrency": a.concurrency,
        "docs": len(docs), "requests": len(reqs),
        "errors": Counter((r["err"] or "").split(":")[0] for r in reqs if r["err"]),
        "finish": Counter(r["finish"] for r in reqs), "wall_sec": round(wall, 1),
        "sec_per_doc": round(wall / len(docs), 3), "docs_per_hour": round(len(docs) / wall * 3600),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in ok),
        "ttft_sec_median": med(r["ttft"] for r in st),
        "prefill_tok_s_median": med((r["prompt_tokens"] or 0) / r["ttft"] for r in st),
        "decode_tok_s_median_per_stream": med(((r["completion_tokens"] or 1) - 1) / (r["sec"] - r["ttft"]) for r in st
                                              if r["sec"] > r["ttft"] and (r["completion_tokens"] or 0) > 1),
        "canary_recall": round(sum(hit.values()) / max(1, sum(tot.values())), 4),
        "canary_recall_ci95": [round(boots[int(0.025 * len(boots))], 4), round(boots[int(0.975 * len(boots)) - 1], 4)] if boots else None,
        "canary_by_kind": {k: f"{hit[k]}/{tot[k]}" for k in sorted(tot)},
        "items_total": total_items, "items_not_verbatim": nv,
        "findings_unique": len(found_items), "findings_non_canary": sum(1 for x in found_items if not x["canary"]),
        "docs_with_non_canary_findings": len({x["document_id"] for x in found_items if not x["canary"]}),
    }
    Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-canaries")
    m.add_argument("cohort")
    m.add_argument("out")
    r = sp.add_parser("run")
    r.add_argument("out")
    r.add_argument("--tag", required=True)
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--reasoning")
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--system-file")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--summary", required=True)
    a = ap.parse_args()
    if a.cmd == "make-canaries":
        make_canaries(a.cohort, Path(a.out))
    else:
        run(a)


if __name__ == "__main__":
    main()
