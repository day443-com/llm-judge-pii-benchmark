"""Every number of the article, computed ONLY from the public proof pack (proofs/data). No private input.

  python final_stats.py   -> proofs/data/final-stats.json and a printed summary

Recall: canaries without bare numbers (NUMBER is not separable from allowed internal record numbers under the policy),
95 % bootstrap CI over documents; paired bootstrap on the same documents for stack differences (5,000 resamples,
seed 443). Speed: full-cohort runs at each stack's best grid point.
Section "wsl": the same numbers for the 17-18.12 rerun with every engine inside WSL2 (session wsl1812); section
"anchors": Windows vs WSL at the Windows best points on the same 150 documents (Windows anchors re-run in that session).
"""
from __future__ import annotations

import csv, json, random
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
FULL = {"basalt+qwen4-nvfp4": ("1612", "basalt-best-full"), "ollama+qwen4-q4km": ("1612", "qwen4o-best-full"),
        "llamaserver+qwen4-q4km": ("1712", "lsq4-best-full"), "ollama+gptoss-mxfp4": ("1612", "gptoss-best-full"),
        "llamaserver+gptoss-mxfp4": ("1712", "lsgpt-best-full"), "vllm+gptoss-mxfp4": ("1712", "vllmgpt-best-full")}
PAIRS = [("basalt+qwen4-nvfp4", "ollama+qwen4-q4km"), ("basalt+qwen4-nvfp4", "llamaserver+qwen4-q4km"),
         ("llamaserver+qwen4-q4km", "ollama+qwen4-q4km"), ("llamaserver+gptoss-mxfp4", "ollama+gptoss-mxfp4"),
         ("vllm+gptoss-mxfp4", "ollama+gptoss-mxfp4"), ("vllm+gptoss-mxfp4", "llamaserver+gptoss-mxfp4"),
         ("basalt+qwen4-nvfp4", "llamaserver+gptoss-mxfp4"), ("basalt+qwen4-nvfp4", "vllm+gptoss-mxfp4")]
FULL_WSL = {st: ("wsl1812", run) for st, (_, run) in FULL.items()}
ANCHOR = {"basalt+qwen4-nvfp4": ("1612", "basalt-x8192-c3"), "ollama+qwen4-q4km": ("1612", "qwen4o-x16384-c1"),
          "ollama+gptoss-mxfp4": ("1612", "gptoss-x8192-c6"), "llamaserver+qwen4-q4km": ("1712", "lsq4-x8192-c4"),
          "llamaserver+gptoss-mxfp4": ("1712", "lsgpt-x8192-c8")}  # Windows best grid points (vLLM: no Windows build)
B = 5000


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def section(FULL, runs, can):
    rng = random.Random(443)
    hits = defaultdict(dict)           # stack -> doc -> (kind, hit)
    for r in can:
        for st, (sess, run) in FULL.items():
            if r["session"] == sess and r["run"] == run:
                hits[st][r["doc"]] = (r["kind"], int(r["hit"]))
    present = [s for s in FULL if s in hits]
    docs = sorted(set.intersection(*(set(hits[s]) for s in present)))
    docs_nn = [d for d in docs if hits[present[0]][d][0] != "NUMBER"]
    out = {"n_canaries": len(docs), "n_canaries_without_numbers": len(docs_nn), "stacks": {}, "paired": {}}
    boots = [[rng.choice(docs_nn) for _ in docs_nn] for _ in range(B)]
    for s in present:
        sess, run = FULL[s]
        r = runs[(sess, run)]
        rec = sum(hits[s][d][1] for d in docs_nn) / len(docs_nn)
        bs = [sum(hits[s][d][1] for d in b) / len(b) for b in boots]
        byk = defaultdict(lambda: [0, 0])
        for d in docs:
            k, h = hits[s][d]
            byk[k][0] += h; byk[k][1] += 1
        res = sorted(csv.DictReader(open(D / "resources" / f"{sess}-{run}.csv", encoding="utf-8")),
                     key=lambda x: float(x["t_sec"])) if (D / "resources" / f"{sess}-{run}.csv").exists() else []
        busy = [x for x in res if float(x["gpu_util"] or 0) > 10]
        med = lambda col: pct([float(x[col]) for x in busy], .5) if busy else None  # noqa: E731
        out["stacks"][s] = {
            "session": sess, "ctx": r["ctx"] or None, "concurrency": r["concurrency"],
            "sec_per_doc": float(r["sec_per_doc"]), "docs_per_hour": float(r["docs_per_hour"]),
            "ttft_sec_median": float(r["ttft_sec_median"] or 0), "completion_tokens": int(float(r["completion_tokens"])),
            "recall_wo_numbers": rec, "recall_ci95": [pct(bs, .025), pct(bs, .975)],
            "by_kind": {k: f"{a}/{n}" for k, (a, n) in sorted(byk.items())},
            "gpu_power_w_median": med("gpu_power_w"), "gpu_util_median": med("gpu_util"), "cpu_pct_median": med("cpu_pct"),
            "vram_mib_max": max((float(x["gpu_mem_mib"]) for x in res), default=None)}
    for a, b in PAIRS:
        if a in hits and b in hits:
            diff = (sum(hits[a][d][1] for d in docs_nn) - sum(hits[b][d][1] for d in docs_nn)) / len(docs_nn)
            bs = [(sum(hits[a][d][1] for d in x) - sum(hits[b][d][1] for d in x)) / len(x) for x in boots]
            out["paired"][f"{a} - {b}"] = {"diff": diff, "ci95": [pct(bs, .025), pct(bs, .975)]}
    return out, hits, present


def recall150(can, sess, run):
    xs = [int(r["hit"]) for r in can if r["session"] == sess and r["run"] == run and r["kind"] != "NUMBER"]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)


def main() -> None:
    runs = {(r["session"], r["run"]): r for r in csv.DictReader(open(D / "runs.csv", encoding="utf-8"))}
    can = list(csv.DictReader(open(D / "canaries.csv", encoding="utf-8")))
    out, hits, present = section(FULL, runs, can)
    wsl, _, _ = section(FULL_WSL, runs, can)
    out["wsl"] = wsl
    out["anchors"] = {}
    for st, (sess, run) in ANCHOR.items():
        short = run.split("-x")[0]
        grid = [(float(r["sec_per_doc"]), rr) for (ss, rr), r in runs.items()
                if ss == "wsl1812" and r["scope"] == "grid150" and rr.startswith(short + "-x") and r["sec_per_doc"]]
        rows = {"windows_first_session": (sess, run), "windows_anchor_same_session": ("wsl1812", f"anchor-win-{run}"),
                "wsl_same_point": ("wsl1812", run), "wsl_best_point": ("wsl1812", min(grid)[1] if grid else "")}
        a = {}
        for name, (ss, rr) in rows.items():
            if (ss, rr) in runs:
                rec, n = recall150(can, ss, rr)
                a[name] = {"run": rr, "sec_per_doc": float(runs[(ss, rr)]["sec_per_doc"]), "recall_wo_numbers": rec, "n": n}
        out["anchors"][st] = a
    pp = D / "precision-pool.csv"
    if pp.exists():
        prec = defaultdict(lambda: {"real_leaks": 0, "false_alarms": 0, "false_alarms_placeholder_only": 0, "unlabelled": 0})
        for r in csv.DictReader(open(pp, encoding="utf-8")):
            for s in present:
                if r.get(s) == "1":
                    key = "unlabelled" if r["label"] == "UNLABELLED" else ("real_leaks" if r["label"].startswith("LEAK_") else "false_alarms")
                    prec[s][key] += 1
                    if key == "false_alarms" and r.get("placeholder_only") == "1":
                        prec[s]["false_alarms_placeholder_only"] += 1
        out["precision_pool"] = dict(prec)
        prec = defaultdict(lambda: {"real_leaks": 0, "false_alarms": 0, "false_alarms_placeholder_only": 0, "unlabelled": 0})
        for r in csv.DictReader(open(pp, encoding="utf-8")):
            for s in wsl["stacks"]:
                if r.get("wsl:" + s) == "1":
                    key = "unlabelled" if r["label"] == "UNLABELLED" else ("real_leaks" if r["label"].startswith("LEAK_") else "false_alarms")
                    prec[s][key] += 1
                    if key == "false_alarms" and r.get("placeholder_only") == "1":
                        prec[s]["false_alarms_placeholder_only"] += 1
        out["wsl"]["precision_pool"] = dict(prec)
    (D / "final-stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for s, v in out["stacks"].items():
        print(f"{s:26s} {v['sec_per_doc']:.3f} s/doc {v['docs_per_hour']:7.0f}/h  recall {v['recall_wo_numbers']:.4f} "
              f"[{v['recall_ci95'][0]:.3f},{v['recall_ci95'][1]:.3f}] addr {v['by_kind'].get('ADDRESS')} "
              f"P {v['gpu_power_w_median']} W  VRAM {v['vram_mib_max']}  out {v['completion_tokens']}  "
              f"{out.get('precision_pool', {}).get(s)}")
    for k, v in out["paired"].items():
        print(f"{k:55s} {v['diff']*100:+.2f} pp [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]")
    print("-- WSL (all engines inside WSL2)")
    for s, v in out["wsl"]["stacks"].items():
        print(f"{s:26s} {v['sec_per_doc']:.3f} s/doc {v['docs_per_hour']:7.0f}/h  recall {v['recall_wo_numbers']:.4f} "
              f"[{v['recall_ci95'][0]:.3f},{v['recall_ci95'][1]:.3f}] addr {v['by_kind'].get('ADDRESS')} "
              f"P {v['gpu_power_w_median']} W  VRAM {v['vram_mib_max']}  out {v['completion_tokens']}  "
              f"{out['wsl'].get('precision_pool', {}).get(s)}")
    for k, v in out["wsl"]["paired"].items():
        print(f"{k:55s} {v['diff']*100:+.2f} pp [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]")
    print("-- anchors on 150 docs: s/doc (recall w/o numbers)")
    for s, a in out["anchors"].items():
        print(f"{s:26s} " + "  ".join(f"{k}={v['sec_per_doc']:.3f}({v['recall_wo_numbers']:.3f})" for k, v in a.items()))


if __name__ == "__main__":
    main()
