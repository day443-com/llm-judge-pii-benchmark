# Synthetic de-identified mini-cohort (public reproducibility benchmark)

Purpose: a publishable 200-document Ukrainian clinical cohort (30 invented patients, `patient_id` 900001..,
`document_id` 9000001..) for benchmarking local "LLM judge" engines that read a masked record and report personal
data still visible.

## How it is generated
`python make_synthetic_cohort.py synthetic_cohort.jsonl.gz` - deterministic templates, seed 443, standard library
only, byte-identical on rerun. Each line: `{"patient_id", "document_id", "text"}` (gzip, UTF-8). No real data was used
or read: names, places, numbers, clinic and phones are invented; medical content (ICD-10 codes, lab ranges, drugs)
is general knowledge. Text lengths follow the quantiles of the real cohort (approximately; see stats printed at the
end). The script ends with automated self-checks (no real mobile prefixes, e-mails only example.com/.org, no
common real surnames, only well-formed placeholders).

## Placeholders
Personal data appears only as typed placeholders `[ПАЦІЄНТ_n]`, `[ОСОБА_n]`, `[РОДИЧ_n]`, `[НОМЕР_n]`, `[АДРЕСА_n]`,
`[ТЕЛЕФОН_n]`, `[EMAIL_n]` (index per distinct entity within a document). About 62% of documents contain one or more.

## Intentionally open (per policy, for measuring false alarms)
Dates of birth; staff names in signatures (invented surnames); the fictional clinic "Медичний центр «Приклад»" with
fictional address and phone `+380 00 000 00 12`; internal record numbers (`№ МІС ...`, `Номер документа ...`).

## Person placeholders are private persons only
`[ОСОБА_n]` stands for a private non-staff person (accompanying person, legal representative, payer, trusted person).
Staff names are open by policy, so a masked staff name would be an invalid canary: a judge that follows the policy
must not report it. The first version of the generator (17.12) put `[ОСОБА_n]` into referring-doctor / consultant
lines; one stack then caught 7 of 54 person canaries. That run was discarded and the generator fixed.

## Canaries
```
python plant_canaries.py synthetic_cohort.jsonl.gz bench
```
Same output format as `judge_bench.py make-canaries` (seed 443, one placeholder replaced per document; writes
`bench_docs.jsonl.gz` and `canaries_meta.json`). Two deliberate differences for a small public set: (1) a canary goes
into every document that has a placeholder (124 of 200), not half; (2) rare types first, then patient / person at
random, and a bare number only when nothing else is present - under the policy a bare number cannot be told apart
from an allowed internal record number, so number canaries say little about a judge. Result: PERSON 54, PATIENT 56,
RELATIVE 2, ADDRESS 3, PHONE 3, EMAIL 3, NUMBER 3. Values come from fictional lists (invented surnames, fictional places, `+380 00 000 xx xx`
phones, `@example.com`/`@example.org` e-mails, `ТЕСТ-` numbers) instead of `judge_bench.fake()`. Use the resulting
`bench` directory with `judge_bench.py run`.

## Results
`python score_synthetic.py` reads `bench/summary-syn-*.json` and writes `bench/results.csv`: speed, recall without
numbers (Wilson 95 % interval), number canaries and non-canary findings per stack. Raw model outputs
(`bench/raw-syn-*.jsonl`) and findings (`bench/findings-syn-*.jsonl`) are kept next to them for inspection.
`bench-wsl/` holds the same set run with every engine inside WSL2 (18.12, each stack at its WSL best point):
`python score_synthetic.py bench-wsl`. The English parallel set is in `en/`.

License: CC BY 4.0 (see `../LICENSE`).
