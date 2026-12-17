"""Write proofs/MANIFEST.json: SHA-256 and size of every file of the proof pack plus the software versions used.

  python make_manifest.py

Run last, after export_proofs.py, scan_pii.py, final_stats.py and synthetic/score_synthetic.py. Anyone who receives
the pack can verify it with the same script (it rewrites MANIFEST.json; compare with the shipped copy).
"""
from __future__ import annotations

import hashlib, json, platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = {"MANIFEST.json", "__pycache__"}
VERSIONS = {  # as measured 16-17.12.2026 (inference stacks run outside this pack)
    "basalt": "0.7.3 (windows-x64), Qwen4-35B-A3B NVFP4",
    "ollama": "0.40.22, qwen4:35b-a3b Q4_K_M, gpt-oss:20b MXFP4",
    "llama.cpp": "b13392 llama-server, CUDA 13 build; same GGUF files as Ollama; gpt-oss with the official harmony chat template",
    "vllm": "0.34.0 in WSL2 Ubuntu, Python 3.12, TRITON_ATTN, fp8 KV cache; gpt-oss-20b original MXFP4 weights",
    "gpu": "RTX 5080 Laptop 16 GB, Windows 11",
    "judge_bench": "temperature 0, JSON output, chunks 6000 chars / 300 overlap, 8-bit KV cache, gpt-oss reasoning low",
}


def main() -> None:
    files = {}
    for f in sorted(HERE.rglob("*")):
        if f.is_file() and not (SKIP & set(f.relative_to(HERE).parts)):
            b = f.read_bytes()
            files[f.relative_to(HERE).as_posix()] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    m = {"generated_with_python": platform.python_version(), "stacks": VERSIONS, "files": files}
    (HERE / "MANIFEST.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"MANIFEST.json: {len(files)} files")


if __name__ == "__main__":
    main()
