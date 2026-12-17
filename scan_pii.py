"""Fail-closed PII scan of the proof pack before anyone looks at publishing it.

  python scan_pii.py            -> exit 1 on any finding (prints file:row:column and rule, never the value itself)

data/ (exported from real runs) must contain:
  - no Cyrillic at all (kinds are exported in English),
  - no '@', no phone-like or address-like strings,
  - no integer of >= 6 digits outside columns that are known measurements (token totals, seconds, ...),
  - only 12-hex handles in the doc / finding columns.
synthetic/ (invented data, published on purpose) must contain:
  - phones only in the reserved +380 00 form, emails only @example.com / @example.org.
Markdown / code files are left to manual review (they are written by hand, not exported).
"""
from __future__ import annotations

import csv, gzip, io, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CYR = re.compile(r"[Ѐ-ӿ]")
LONGINT = re.compile(r"(?<![\d.])\d{6,}(?![\d.])")
PHONE = re.compile(r"\+?\d[\d\s()\-]{8,}\d")
ADDR = re.compile(r"\b(street|str\.|avenue|apt\.?)\b", re.I)
HANDLE_COLS = {"doc", "finding"}
NUMERIC_OK = {"prompt_tokens", "completion_tokens", "wall_sec", "t_sec", "docs", "requests", "items_total",
              "findings_unique", "findings_non_canary", "docs_per_hour", "chars_from", "chars_to", "gpu_mem_mib"}
fails: list[str] = []


def check_value(where: str, col: str, v: str) -> None:
    if not v:
        return
    if CYR.search(v):
        fails.append(f"{where}:{col}: Cyrillic text")
    if "@" in v:
        fails.append(f"{where}:{col}: '@'")
    if ADDR.search(v):
        fails.append(f"{where}:{col}: address word")
    if col in HANDLE_COLS:
        if not re.fullmatch(r"[0-9a-f]{12}", v):
            fails.append(f"{where}:{col}: not a 12-hex handle")
        return
    if col not in NUMERIC_OK:
        if LONGINT.search(v):
            fails.append(f"{where}:{col}: integer with >= 6 digits")
        if PHONE.search(v) and not re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", v):
            fails.append(f"{where}:{col}: phone-like")


def scan_csv(path: Path, text: str) -> None:
    for i, row in enumerate(csv.DictReader(io.StringIO(text)), 2):
        for col, v in row.items():
            check_value(f"{path.name}:{i}", col or "?", v or "")


def walk_json(path: Path, o, key: str = "") -> None:
    if isinstance(o, dict):
        for k, v in o.items():
            check_value(path.name, "key", str(k))
            walk_json(path, v, str(k))
    elif isinstance(o, list):
        for v in o:
            walk_json(path, v, key)
    elif o is not None:
        check_value(path.name, key, str(o))


def main() -> int:
    for p in sorted((HERE / "data").rglob("*")):
        if p.is_dir():
            continue
        text = gzip.open(p, "rt", encoding="utf-8").read() if p.suffix == ".gz" else p.read_text(encoding="utf-8")
        if p.name.endswith((".csv", ".csv.gz")):
            scan_csv(p, text)
        elif p.suffix == ".json":
            walk_json(p, json.loads(text))
        else:
            fails.append(f"{p.name}: unexpected file type in data/")
    syn = HERE / "synthetic"
    for p in sorted(syn.rglob("*")) if syn.exists() else []:
        if p.is_dir() or p.suffix not in (".gz", ".jsonl", ".json"):
            continue
        text = gzip.open(p, "rt", encoding="utf-8").read() if p.suffix == ".gz" else p.read_text(encoding="utf-8")
        for m in re.finditer(r"(?<![\d.])\+?380[\s\-()]*(\d{2})", text):  # boundary: not digits inside floats like 1.3807
            if m.group(1) != "00":
                fails.append(f"synthetic/{p.name}: phone outside reserved +380 00 range at {m.start()}")
        for m in re.finditer(r"[\w.+-]+@([\w-]+\.[\w.]+)", text):
            if m.group(1).lower() not in ("example.com", "example.org"):
                fails.append(f"synthetic/{p.name}: email domain not example.* at {m.start()}")
    for f in fails[:200]:
        print("FAIL", f)
    print(f"{len(fails)} finding(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
