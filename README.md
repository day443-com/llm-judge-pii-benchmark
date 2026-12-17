# Proof pack: LLM-as-a-judge after NER (16–17.12.2026)

Recompute every number of the article without access to a single clinical record.
Article: https://claude.ai/artifact/5zG1FhGbH7ruLA2mF79yz2 (English and Ukrainian).

Language: code and documentation are in English; the synthetic records, the policy prompt and the canary values are in
Ukrainian on purpose, because the judges are tested on Ukrainian clinical text (labels such as `ПАЦІЄНТ` are the
placeholder types the de-identifier writes).

Status: published 2026-12-17. Code: MIT; data and synthetic set: CC BY 4.0 (see `LICENSE`).

## What is inside

| Path | Content | Origin |
|---|---|---|
| `data/runs.csv` | one row per run: stack, scope (`grid150`, `anchor150`, `full`), context, concurrency, speed, tokens, recall, errors, `note` (`vram_spill`, `warm_rerun`) | allowlist export of run summaries |
| `data/requests.csv.gz` | one row per request: document handle, chunk, seconds, time to first token, tokens, finish reason, error flag, number of items | allowlist export of raw run logs |
| `data/canaries.csv` | one row per planted canary and run: document handle, kind (English), hit 0/1 | recomputed with the same hit rule as the benchmark |
| `data/precision-pool.csv` | 297 non-canary findings: finding handle, blind label, `placeholder_only`, one 0/1 column per stack | blind labels; fragments never exported |
| `data/resources/*.csv` | per-run GPU utilisation, power, VRAM, CPU over relative time | monitor traces |
| `data/foreign-load-*.csv` | foreign CPU load (cores) per minute during each session | load gate logs |
| `data/cohort-length-histogram.csv` | record lengths in bins | control cohort |
| `data/gold1000-recall.json` | gold-set sample: recall and paired differences (aggregates only) | human-labelled gold set |
| `data/final-stats.json` | every article number, written by `final_stats.py` | computed from `data/` only |
| `bench/` | `judge_bench.py`, `pii_pilot.py` (request and hit rule), `prompt_policy.txt` (the policy prompt every stack got) | benchmark code |
| `synthetic/` | 200 fully invented records, canaries, raw outputs and results of all six stacks | see `synthetic/README.md` |
| `MANIFEST.json` | SHA-256 and size of every file; software versions | `make_manifest.py` |

Documents and findings appear only as 12-hex handles: HMAC-SHA256 with a salt kept outside the pack (small ID
ranges cannot be brute-forced). No text, name, real ID, fragment or context is exported.

## Reproduce the article

```
python final_stats.py                 # recall [95% CI], paired differences, speed, power, VRAM, precision
python synthetic/score_synthetic.py   # synthetic mini-benchmark table
python make_manifest.py               # verify hashes against the shipped MANIFEST.json
```

| Article item | Source |
|---|---|
| Records per hour chart, full-cohort table (speed, power, VRAM, tokens) | `final-stats.json → stacks.*` (from `runs.csv` scope `full`, `resources/`) |
| Recall and 95% CI, addresses caught | `final-stats.json → stacks.*.recall_wo_numbers, recall_ci95, by_kind` (from `canaries.csv`) |
| Paired differences | `final-stats.json → paired` (5,000 paired resamples, seed 443) |
| False alarms, placeholder-only, real leaks | `final-stats.json → precision_pool` (from `precision-pool.csv`) |
| Tuning table and curves | `runs.csv`, scope `grid150`; vLLM 16k ×6/×8 from `note = warm_rerun`; the spilled launch is kept as `note = vram_spill` |
| Anchors (drift between sessions) | `runs.csv`, scope `anchor150` |
| VRAM spill (55 W vs 160 W) | `resources/1712-vllmgpt-x16384-c6.csv` vs `resources/1712-vllmgpt-x16384-c6-warm.csv` |
| Load control | `foreign-load-1612.csv`, `foreign-load-1712.csv` |
| Gold-set check | `gold1000-recall.json` |
| Synthetic table | `synthetic/bench/results.csv` |

Recall excludes bare-number canaries: under the policy a bare number cannot be told apart from an allowed internal
record number (no stack caught more than 4 of 230).

## Re-run the benchmark yourself

The clinical cohort cannot be shared; the synthetic set can. With any OpenAI-compatible server:

```
python bench/judge_bench.py run synthetic/bench --tag syn-mystack --url http://127.0.0.1:8000 --model MODEL \
  --concurrency 4 --system-file bench/prompt_policy.txt --summary synthetic/bench/summary-syn-mystack-x8192-c4.json
```

`bench/` holds the benchmark scripts (`judge_bench.py`, `pii_pilot.py`) and the policy prompt (`prompt_policy.txt`). Same rules as the article: temperature 0, JSON output,
chunks of 6,000 characters with 300 overlap.

## How the pack is checked before release

1. `export_proofs.py` copies only allowlisted fields and checks its own canary recomputation against the run summaries.
2. `scan_pii.py` is fail-closed: Cyrillic, `@`, phone-like or address-like strings, or integers of 6+ digits outside
   known numeric columns in `data/` stop the release; in `synthetic/` only reserved `+380 00` phones and `example.*`
   e-mails are allowed. A test with five injected violations failed all five.
3. Manual review of every file type.

## Known limits

Basalt couples engine and quantization (NVFP4 vs Q4_K_M). vLLM ran in WSL2 on a 16 GB laptop GPU. Two sessions
(16.12 and 17.12) are linked by same-session anchors (drift ≤ 6%). The precision pool holds 297 findings and 6 real
leaks. Labels were assigned blind by an LLM sub-agent under the policy and spot-checked by context cues.
