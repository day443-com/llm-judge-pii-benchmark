"""Score the synthetic mini-benchmark (100 % invented records, public) from the judge_bench summaries in bench/.

  python score_synthetic.py          -> bench/results.csv and a printed table (Ukrainian set)
  python score_synthetic.py en/bench  -> en/bench/results.csv (English set; tags syn-en-<stack>-x<ctx>-c<n>)

Same metrics as the main test: recall on planted canaries without bare numbers (NUMBER is not separable from allowed
internal record numbers under the policy), Wilson 95 % interval; speed at each stack's best point of the private grid.
Non-canary findings are reported as a count only: the raw outputs (bench/raw-*.jsonl, findings-*.jsonl) are public,
so anyone can inspect them.
"""
from __future__ import annotations

import csv, json, math, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE / (sys.argv[1] if len(sys.argv) > 1 else "bench")
STACK = {"basalt": "basalt+qwen4-nvfp4", "qwen4o": "ollama+qwen4-q4km", "gptoss": "ollama+gptoss-mxfp4",
         "lsq4": "llamaserver+qwen4-q4km", "lsgpt": "llamaserver+gptoss-mxfp4", "vllmgpt": "vllm+gptoss-mxfp4"}
NUMBERS = {"НОМЕР", "NUMBER"}  # Ukrainian and English set


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def main() -> None:
    rows = []
    for f in sorted(B.glob("summary-syn-*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        m = re.match(r"syn-(?:en-)?([a-z0-9]+)-x(\d+)-c(\d+)$", s["tag"])
        sys_, ctx, conc = m.groups()
        byk = s["canary_by_kind"]
        byk = byk if isinstance(byk, dict) else json.loads(byk)
        k = sum(int(v.split("/")[0]) for kk, v in byk.items() if kk not in NUMBERS)
        n = sum(int(v.split("/")[1]) for kk, v in byk.items() if kk not in NUMBERS)
        lo, hi = wilson(k, n)
        rows.append({"stack": STACK[sys_], "ctx": ctx, "concurrency": conc, "docs": s["docs"],
                     "errors": sum((s.get("errors") or {}).values()), "sec_per_doc": s["sec_per_doc"],
                     "docs_per_hour": s["docs_per_hour"], "completion_tokens": s["completion_tokens"],
                     "recall_wo_numbers": round(k / n, 4) if n else "", "recall_hits": k, "recall_n": n,
                     "recall_ci95_lo": round(lo, 4), "recall_ci95_hi": round(hi, 4),
                     "numbers_hit": next((byk[x] for x in NUMBERS if x in byk), "0/0"), "findings_non_canary": s.get("findings_non_canary"),
                     "by_kind": json.dumps(byk, ensure_ascii=False, sort_keys=True)})
    with open(B / "results.csv", "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['stack']:26s} {r['sec_per_doc']:.3f} s/doc  recall {r['recall_hits']}/{r['recall_n']} "
              f"= {r['recall_wo_numbers']} [{r['recall_ci95_lo']}, {r['recall_ci95_hi']}]  numbers {r['numbers_hit']}  "
              f"non-canary {r['findings_non_canary']}  err {r['errors']}")


if __name__ == "__main__":
    main()
