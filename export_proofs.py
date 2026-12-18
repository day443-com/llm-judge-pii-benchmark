"""Build the public proof pack of the judge benchmark from private run files - ALLOWLIST export.

Only explicitly named numeric / categorical fields are copied. No document text, finding fragment, context, name,
real document / patient ID or process name ever leaves this script. Document IDs become salted HMAC-SHA256 handles
(salt kept outside the repo and never published, so small ID ranges cannot be brute-forced).

  python export_proofs.py            -> proofs/data/*  (then run scan_pii.py, then manual review)

Sources (private, outside the repo): llm-pilot-basalt/cohort6/{grid (16.12), grid-llamacpp (17.12), logs-grid, gold,
grid-wsl (17-18.12: all six stacks inside WSL2 + Windows anchors of the same session)}.
"""
from __future__ import annotations

import csv, gzip, hashlib, hmac, json, os, re, secrets, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bench"))
import pii_pilot as pp  # noqa: E402  (coverage(): the same canary-hit rule judge_bench uses)

P = Path(os.environ.get("PILOT_DIR", "../llm-pilot-basalt"))  # raw run directory (not shipped)
K = P / "cohort6"
SESS = {"1612": (K / "grid", K / "logs-grid"), "1712": (K / "grid-llamacpp", K / "grid-llamacpp" / "logs"),
        "wsl1812": (K / "grid-wsl", K / "grid-wsl" / "logs")}
# foreign-load files of the measured WSL session only (earlier files there are setup/smoke and an aborted start, 17.12)
FOREIGN_FROM = {"wsl1812": "foreign-1217-2220"}
OUT = HERE / "data"
SALT_FILE = P / "proofs-salt.bin"           # private; never copied into the pack
STACK = {"basalt": "basalt+qwen4-nvfp4", "qwen4o": "ollama+qwen4-q4km", "gptoss": "ollama+gptoss-mxfp4",
         "lsq4": "llamaserver+qwen4-q4km", "lsgpt": "llamaserver+gptoss-mxfp4", "vllmgpt": "vllm+gptoss-mxfp4"}
TAG = re.compile(r"^(?:(anchor)-(?:win-)?)?(basalt|qwen4o|gptoss|lsq4|lsgpt|vllmgpt)-(?:x(\d+)-c(\d+)(-warm)?|(best-full))$")
# vLLM points whose first launch compiled kernels in-process and pushed VRAM past 16 GB (WDDM spill to system RAM,
# GPU at ~55 W): kept for transparency, flagged; the "-warm" re-run of the same point (compile cache warm) is the measurement.
SPILLED = {("1712", "vllmgpt-x16384-c6")}
SUMMARY_FIELDS = ["docs", "requests", "wall_sec", "sec_per_doc", "docs_per_hour", "prompt_tokens", "completion_tokens",
                  "ttft_sec_median", "prefill_tok_s_median", "decode_tok_s_median_per_stream", "canary_recall",
                  "items_total", "items_not_verbatim", "findings_unique", "findings_non_canary"]
RES_FIELDS = ["gpu_util", "gpu_mem_mib", "gpu_temp", "gpu_power_w", "sys_ram_used_gib", "cpu_pct"]
KINDS = {"ПАЦІЄНТ": "PATIENT", "ОСОБА": "PERSON", "РОДИЧ": "RELATIVE", "НОМЕР": "NUMBER", "АДРЕСА": "ADDRESS",
         "ТЕЛЕФОН": "PHONE", "EMAIL": "EMAIL"}


def salt() -> bytes:
    if not SALT_FILE.exists():
        SALT_FILE.write_bytes(secrets.token_bytes(32))
    return SALT_FILE.read_bytes()


S = salt()
h = lambda *xs: hmac.new(S, "\x1f".join(map(str, xs)).encode(), hashlib.sha256).hexdigest()[:12]  # noqa: E731


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else ""


def tags():
    for sess, (gdir, _) in SESS.items():
        for f in sorted(gdir.glob("summary-*.json")):
            m = TAG.match(f.stem[len("summary-"):])
            if m:
                yield sess, f.stem[len("summary-"):], m


def docs(gdir: Path) -> dict:
    with gzip.open(gdir / "bench_docs.jsonl.gz", "rt", encoding="utf-8") as fh:
        return {r["document_id"]: r for r in map(json.loads, fh)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs, check = [], []
    rq = gzip.open(OUT / "requests.csv.gz", "wt", encoding="utf-8", newline="")
    rw = csv.writer(rq); rw.writerow(["session", "run", "stack", "doc", "chunk", "sec", "ttft_sec", "prompt_tokens",
                                       "completion_tokens", "finish", "error", "n_items"])
    cf = open(OUT / "canaries.csv", "w", encoding="utf-8", newline="")
    cw = csv.writer(cf); cw.writerow(["session", "run", "stack", "doc", "kind", "hit"])
    cache = {}
    for sess, tag, m in tags():
        gdir, _ = SESS[sess]
        anchor, sys_, ctx, conc, warm, full = m.groups()
        s = json.loads((gdir / f"summary-{tag}.json").read_text(encoding="utf-8"))
        scope = "anchor150" if anchor else ("full" if full else "grid150")
        ci = s.get("canary_recall_ci95") or ["", ""]
        runs.append({"session": sess, "run": tag, "stack": STACK[sys_], "scope": scope, "ctx": ctx or "",
                     "concurrency": s.get("concurrency", conc or ""), **{k: num(s.get(k)) for k in SUMMARY_FIELDS},
                     "canary_ci95_lo": num(ci[0]), "canary_ci95_hi": num(ci[1]),
                     "errors": sum((s.get("errors") or {}).values()),
                     "note": "vram_spill" if (sess, tag) in SPILLED else ("warm_rerun" if warm else "")})
        if gdir not in cache:
            cache[gdir] = docs(gdir)
        D = cache[gdir]
        items = {}
        for line in (gdir / f"raw-{tag}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            its = [str(i.get("text", "")) for i in r.get("items") or [] if isinstance(i, dict)]
            items.setdefault(r["document_id"], []).extend(its)
            rw.writerow([sess, tag, STACK[sys_], h("doc", r["document_id"]), r.get("chunk"), num(r.get("sec")),
                         num(r.get("ttft")), num(r.get("prompt_tokens")), num(r.get("completion_tokens")),
                         r.get("finish") if r.get("finish") in ("stop", "length") else ("" if not r.get("finish") else "other"),
                         int(bool(r.get("err"))), len(its)])
        hit = tot = 0
        for d, its in items.items():
            c = D[d]["canary"]
            if not c:
                continue
            mask, _, _ = pp.coverage(D[d]["text"], its)
            ok = int(sum(mask[c["start"]:c["end"]]) / (c["end"] - c["start"]) >= 0.5)
            cw.writerow([sess, tag, STACK[sys_], h("doc", d), KINDS[c["kind"]], ok])
            hit += ok; tot += 1
        check.append((tag, hit, tot, s.get("canary_recall")))
    rq.close(); cf.close()
    with open(OUT / "runs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0])); w.writeheader(); w.writerows(runs)
    bad = [c for c in check if c[3] is not None and c[2] and abs(c[1] / c[2] - c[3]) > 0.0015]
    print(f"runs {len(runs)}; canary recompute mismatches: {bad or 'none'}")

    # resources and foreign load: relative time only, numeric columns only, no process names
    rdir = OUT / "resources"; rdir.mkdir(exist_ok=True)
    for sess, (_, ldir) in SESS.items():
        for f in sorted(ldir.glob("res-*.csv")):
            if f.stem.startswith("res-smoke-"):
                continue  # setup checks, not measurements
            rows = list(csv.DictReader(f.open(encoding="utf-8")))
            if not rows:
                continue
            t0 = float(rows[0]["t"])
            with open(rdir / f"{sess}-{f.stem[4:]}.csv", "w", encoding="utf-8", newline="") as o:
                w = csv.writer(o); w.writerow(["t_sec", *RES_FIELDS])
                for r in rows:
                    w.writerow([round(float(r["t"]) - t0, 1), *[r.get(k, "") for k in RES_FIELDS]])
        for f in sorted(ldir.glob("wslmem-*.csv")):  # RAM used inside the WSL VM (free -m), numeric only
            if f.stem.startswith("wslmem-smoke-"):
                continue
            # sampler line: "<epoch>,Mem: total used free ..." (the awk field filter was lost in quoting; parse here)
            rows = [(r[0], r[1].split()[2]) for r in csv.reader(f.open(encoding="utf-8"))
                    if len(r) == 2 and r[0].isdigit() and r[1].startswith("Mem:") and len(r[1].split()) > 2]
            if rows:
                t0 = int(rows[0][0])
                with open(rdir / f"{sess}-{f.stem}.csv", "w", encoding="utf-8", newline="") as o:
                    w = csv.writer(o); w.writerow(["t_sec", "wsl_ram_used_mib"])
                    w.writerows([int(r[0]) - t0, int(r[1])] for r in rows)
        with open(OUT / f"foreign-load-{sess}.csv", "w", encoding="utf-8", newline="") as o:
            w = csv.writer(o); w.writerow(["sample", "foreign_cpu_cores"])
            n = 0
            for f in sorted(ldir.glob("foreign*.csv")):
                if f.stem < FOREIGN_FROM.get(sess, ""):
                    continue
                for r in csv.reader(f.open(encoding="utf-8")):
                    if not r or not re.match(r"\d\d:\d\d:\d\d$", r[0]):
                        continue
                    v = r[3] if sess == "1612" and len(r) > 3 else r[1]
                    try:
                        w.writerow([n, float(v)]); n += 1
                    except ValueError:
                        pass

    # length distribution of the cohort (form of the workload, not content)
    D = docs(K / "grid")
    bins = [0, 250, 500, 1000, 2000, 3000, 4000, 6000, 10000, 20000, 10**9]
    c = Counter(next(i for i in range(len(bins) - 1) if bins[i] <= len(d["text"]) < bins[i + 1]) for d in D.values())
    with open(OUT / "cohort-length-histogram.csv", "w", encoding="utf-8", newline="") as o:
        w = csv.writer(o); w.writerow(["chars_from", "chars_to", "docs"])
        for i in range(len(bins) - 1):
            w.writerow([bins[i], bins[i + 1] if bins[i + 1] < 10**9 else "", c[i]])

    # blind precision pool: handle, label, which stacks found it (no fragment)
    try:
        import pool_extend as pe
        lab = pe.labels()
        found = {s: set(pe.findings(s)) for s in pe.STACKS
                 if (pe.STACKS[s] / f"findings-{s.split(':')[-1]}-best-full.jsonl").exists()}
        keys = set().union(*found.values())
        with open(OUT / "precision-pool.csv", "w", encoding="utf-8", newline="") as o:
            w = csv.writer(o); w.writerow(["finding", "label", "placeholder_only", *[("wsl:" if s.startswith("wsl:") else "") + STACK[s.split(":")[-1]] for s in found]])
            for k in sorted(keys, key=lambda k: h("f", *k)):
                w.writerow([h("f", *k), lab.get(k, "UNLABELLED"), int(bool(pe.MASK_ONLY.match(k[1]))),
                            *[int(k in found[s]) for s in found]])
    except FileNotFoundError as e:
        print("pool skipped:", e)

    # gold-1000 (human-labelled set): aggregate numbers only
    g = json.loads((K / "gold" / "compare.json").read_text(encoding="utf-8"))
    (OUT / "gold1000-recall.json").write_text(json.dumps(
        {"docs": g["docs"], "docs_with_gold": g["docs_with_gold"],
         "runs": {k: {x: v[x] for x in ("recall", "ci95", "items", "not_verbatim")} for k, v in g["runs"].items()},
         "paired": g["paired"]}, indent=1), encoding="utf-8")
    print("written:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
