#!/usr/bin/env python3
"""Plant canaries into the English synthetic cohort using ONLY fictional values (invented surnames, fictional places,
reserved-looking phones, example.com e-mails, TEST-prefixed numbers).

English counterpart of plant_canaries.py: same logic and same seed (443), same sequence of random draws, so the
canary in record i is the parallel of the canary in the Ukrainian record i (same kind and slot; values are
transliterated). A canary goes into EVERY document that has a placeholder (not half), and bare numbers are picked only
when a document has no other type - under the owner's policy a bare number cannot be told apart from an allowed
internal record number, so number canaries say little about a judge.
Output format identical to judge_bench.make_canaries: bench_docs.jsonl.gz + canaries_meta.json.
Usage: python plant_canaries_en.py synthetic_cohort_en.jsonl.gz OUT_DIR
"""
import gzip, io, json, random, re, sys
from collections import Counter
from pathlib import Path

SURN = ["Varechuk", "Lisnianko", "Hordiievets", "Zirchuk", "Kvitohor", "Burlianko", "Ladyshyn", "Myronets", "Syvachuk", "Tovkailo",
        "Khvylianko", "Hronivets", "Pelustko", "Dzvinchuk", "Krynychay", "Yasenivets", "Verbytsia", "Luzhanko", "Stezhko", "Olenchuk"]
FIRST_M = ["Orest", "Levko", "Rostyslav", "Myron", "Zakhar", "Sviatoslav", "Danylo", "Hordii"]
FIRST_F = ["Liubava", "Ustyna", "Yaryna", "Zlata", "Orysia", "Myroslava", "Daryna", "Rada"]
PATR_M = ["Orestovych", "Levkovych", "Myroslavovych", "Zakharovych", "Danylovych"]  # drawn for parity with the Ukrainian set, not used
PATR_F = ["Orestivna", "Levkivna", "Myroslavivna", "Zakharivna", "Danylivna"]
STREETS = ["Tykha Levada St", "Vyhadana St", "Zrazkovyi Ave", "Luhova Balka St", "Svitankovyi Blvd", "Prykladna St"]
CITIES = ["Verbohrad", "Lozohirsk", "Tykhopillia", "Zrazkiv", "Yasna Levada", "Vyhadivka"]
PH = re.compile(r"\[(PATIENT|PERSON|RELATIVE|NUMBER|ADDRESS|PHONE|EMAIL)(?:_\d+)?\]")
RARE = ["PHONE", "EMAIL", "ADDRESS", "RELATIVE"]  # rare types first; then PATIENT/PERSON at random; NUMBER only if alone


def fake(kind, rng):
    if kind in ("PATIENT", "PERSON", "RELATIVE"):
        f = rng.random() < 0.5
        sn, fn, _patr = rng.choice(SURN), rng.choice(FIRST_F if f else FIRST_M), rng.choice(PATR_F if f else PATR_M)
        return f"{fn} {sn}"
    if kind == "NUMBER":
        return "TEST-" + "".join(rng.choice("0123456789") for _ in range(rng.choice([6, 8])))
    if kind == "ADDRESS":
        city, street, house, apt = rng.choice(CITIES), rng.choice(STREETS), rng.randint(2, 180), rng.randint(1, 240)
        return f"{house} {street}, apt {apt}, {city}"
    if kind == "PHONE":
        return f"+380 00 000 {rng.randint(10, 99)} {rng.randint(10, 99)}"
    return f"{rng.choice(['test', 'sample', 'demo', 'fiction'])}.{rng.randint(10, 99)}@{rng.choice(['example.com', 'example.org'])}"


def main(cohort, out):
    rng = random.Random(443)
    docs = [json.loads(l) for l in gzip.open(cohort, "rt", encoding="utf-8")]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = Counter()
    with open(out / "bench_docs.jsonl.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gzf, \
            io.TextIOWrapper(gzf, encoding="utf-8", newline="\n") as fo:
        for k, d in enumerate(docs):
            t, canary = d["text"], None
            ms = list(PH.finditer(t))
            if ms:
                kinds = {m.group(1) for m in ms}
                rare = [x for x in RARE if x in kinds]
                common = [x for x in ("PERSON", "PATIENT") if x in kinds]  # same order as the sorted Ukrainian kinds
                kind = rare[0] if rare else (rng.choice(common) if common else "NUMBER")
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


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
