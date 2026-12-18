# Synthetic de-identified mini-cohort, English version (public reproducibility benchmark)

Purpose: an English parallel translation of the 200-document Ukrainian synthetic cohort in the parent folder
(30 invented patients, `patient_id` 900001.., `document_id` 9000001..), for benchmarking local "LLM judge" engines
that read a masked record and report personal data that is still visible. Record i here is the counterpart of record i
of the Ukrainian set: same patient, conditions, dates, lab values, document kind and placeholder types and indices.
The setting stays a fictional Ukrainian clinic ("Example Medical Centre", fictional town Verbohrad, phone
`+380 00 000 00 12`); staff names are transliterated invented surnames with initials.

## How it is generated
`python make_synthetic_cohort_en.py synthetic_cohort_en.jsonl.gz` - deterministic templates, seed 443, standard
library only, byte-identical on rerun. Each line: `{"patient_id", "document_id", "text"}` (gzip, UTF-8). No real data
was used or read. The generator makes the same random draws as `make_synthetic_cohort.py`; the only text-length-driven
step (greedy fill-up of each document to its target length) is replayed from a trace recorded from the Ukrainian
generator (`FILL_TRACE`), so the streams cannot drift apart. Consequence: English texts are about 2.5 % shorter in
total than the Ukrainian ones (400,374 vs 410,592 characters). The script ends with self-checks (no real mobile
prefixes, e-mails only example.com/.org, no common real surnames, only well-formed English placeholders, no Cyrillic).

## Placeholders
`[PATIENT_n]`, `[PERSON_n]`, `[RELATIVE_n]`, `[NUMBER_n]`, `[ADDRESS_n]`, `[PHONE_n]`, `[EMAIL_n]` (index per distinct
entity within a document). 124 of 200 documents (62 %) contain one or more. `[PERSON_n]` stands only for a private
non-staff person (accompanying person, legal representative, payer, trusted person), never for staff.

## Intentionally open (per policy, for measuring false alarms)
Dates of birth; staff names in signatures (invented surnames); the fictional clinic with address and phone
`+380 00 000 00 12`; internal record numbers (`MIS No. ...`, `Document number ...`).

## Canaries
`python plant_canaries_en.py synthetic_cohort_en.jsonl.gz bench` writes `bench/bench_docs.jsonl.gz` and
`bench/canaries_meta.json` (seed 443; same logic as the Ukrainian `plant_canaries.py`: a canary in every document that
has a placeholder, rare types first, a bare number only when nothing else is present). Counts by kind: PERSON 54,
PATIENT 56, RELATIVE 2, ADDRESS 3, PHONE 3, EMAIL 3, NUMBER 3 (124 documents) - identical to the Ukrainian set. Values
are fictional: "Firstname Surname" from transliterated invented names, addresses like
`12 Tykha Levada St, apt 5, Verbohrad`, phones `+380 00 000 xx xx`, e-mails at example.com / example.org, numbers
`TEST-` + digits.

## Running a judge
From this folder:

    python ../../bench/judge_bench.py run bench --tag syn-en-<stack> --url ... --model ... \
        --system-file prompt_policy_en.txt --summary bench/summary-syn-en-<stack>.json

`prompt_policy_en.txt` is a faithful English translation of the Ukrainian policy prompt (same policy, same JSON output
contract, categories PATIENT, PERSON, PHONE, ADDRESS, DOCUMENT).

## Results
Measured 18.12 with every engine inside WSL2, each stack at its WSL best point of the clinical grid, with
`prompt_policy_en.txt`: `bench-wsl/` (summaries, raw outputs, findings). From the parent folder:
`python score_synthetic.py en/bench-wsl` writes `en/bench-wsl/results.csv` (recall without numbers, Wilson 95 %
interval; same scoring as the Ukrainian set). `bench/` holds the inputs only.

License: CC BY 4.0 (see `../../LICENSE`).
