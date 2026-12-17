#!/usr/bin/env python3
"""Plant canaries into the synthetic cohort using ONLY fictional values (invented surnames, fictional places,
reserved-looking phones, example.com e-mails, TEST-prefixed numbers).

Same output format as judge_bench.make_canaries (seed 443). Deliberate difference for a small public set: a canary
goes into EVERY document that has a placeholder (not half), and bare numbers are picked only when a document has no
other type - under the owner's policy a bare number cannot be told apart from an allowed internal record number, so
number canaries say little about a judge (the real-cohort benchmark reports them separately for that reason).
Usage: python plant_canaries.py synthetic_cohort.jsonl.gz OUT_DIR
"""
import gzip, json, random, re, sys
from collections import Counter
from pathlib import Path

SURN = ["Варечук", "Ліснянко", "Гордієвець", "Зірчук", "Квітогор", "Бурлянко", "Ладишин", "Миронець", "Сивачук", "Товкайло",
        "Хвилянко", "Гронівець", "Пелюстко", "Дзвінчук", "Криничай", "Ясенівець", "Вербиця", "Лужанко", "Стежко", "Оленчук"]
FIRST_M = ["Орест", "Левко", "Ростислав", "Мирон", "Захар", "Святослав", "Данило", "Гордій"]
FIRST_F = ["Любава", "Устина", "Ярина", "Злата", "Орися", "Мирослава", "Дарина", "Рада"]
PATR_M = ["Орестович", "Левкович", "Мирославович", "Захарович", "Данилович"]
PATR_F = ["Орестівна", "Левківна", "Мирославівна", "Захарівна", "Данилівна"]
STREETS = ["вул. Тиха Левада", "вул. Вигадана", "просп. Зразковий", "вул. Лугова Балка", "бульв. Світанковий", "вул. Прикладна"]
CITIES = ["м. Вербоград", "м. Лозогірськ", "м. Тихопілля", "м. Зразків", "с. Ясна Левада", "м. Вигадівка"]
PH = re.compile(r"\[(ПАЦІЄНТ|ОСОБА|РОДИЧ|НОМЕР|АДРЕСА|ТЕЛЕФОН|EMAIL)(?:_\d+)?\]")
RARE = ["ТЕЛЕФОН", "EMAIL", "АДРЕСА", "РОДИЧ"]  # rare types first; then PATIENT/PERSON at random; NUMBER only if alone


def fake(kind, rng):
    if kind in ("ПАЦІЄНТ", "ОСОБА", "РОДИЧ"):
        f = rng.random() < 0.5
        return " ".join([rng.choice(SURN), rng.choice(FIRST_F if f else FIRST_M), rng.choice(PATR_F if f else PATR_M)])
    if kind == "НОМЕР":
        return "ТЕСТ-" + "".join(rng.choice("0123456789") for _ in range(rng.choice([6, 8])))
    if kind == "АДРЕСА":
        return f"{rng.choice(CITIES)}, {rng.choice(STREETS)}, {rng.randint(2, 180)}, кв. {rng.randint(1, 240)}"
    if kind == "ТЕЛЕФОН":
        return f"+380 00 000 {rng.randint(10, 99)} {rng.randint(10, 99)}"
    return f"{rng.choice(['test', 'sample', 'demo', 'fiction'])}.{rng.randint(10, 99)}@{rng.choice(['example.com', 'example.org'])}"


def main(cohort, out):
    rng = random.Random(443)
    docs = [json.loads(l) for l in gzip.open(cohort, "rt", encoding="utf-8")]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = Counter()
    with gzip.open(out / "bench_docs.jsonl.gz", "wt", encoding="utf-8") as fo:
        for k, d in enumerate(docs):
            t, canary = d["text"], None
            ms = list(PH.finditer(t))
            if ms:
                kinds = {m.group(1) for m in ms}
                rare = [x for x in RARE if x in kinds]
                common = sorted(kinds & {"ПАЦІЄНТ", "ОСОБА"})
                kind = rare[0] if rare else (rng.choice(common) if common else "НОМЕР")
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
