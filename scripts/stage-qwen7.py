"""Fetch only the locked Qwen2.5-Coder-7B-Instruct data, with explicit opt-in."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(os.environ.get("SYNAPSE_HOME", ROOT / ".synapse")) / "qwen7"
LOCK = json.loads((ROOT / "configs/qwen7-source.json").read_text())


def verify(path, meta):
    if path.stat().st_size != meta["bytes"]:
        raise ValueError(f"Unexpected size for {path}")
    if "blob" in meta:
        body = path.read_bytes()
        if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != meta["blob"]:
            raise ValueError(f"Invalid Git object for {path}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if meta.get("sha256", digest) != digest:
        raise ValueError(f"SHA256 mismatch for {path}")
    print(path.name, digest, flush=True)
    return digest


def stage(name, download):
    if Path(name).name != name or name.endswith((".bin", ".py", ".pt")):
        raise ValueError(name)
    final = FOLDER / name
    meta = LOCK["files"][name]
    if final.exists() or not download:
        return verify(final, meta)
    url = f'https://huggingface.co/{LOCK["model"]}/resolve/{LOCK["revision"]}/{name}'
    part = FOLDER / (name + ".part")
    if not part.exists() or part.stat().st_size < meta["bytes"]:
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "4", "--connect-timeout",
                        "20", "--max-time", "1800", "-C", "-", "-o", str(part), url], check=True)
    digest = verify(part, meta)
    part.replace(final)
    return digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if LOCK["model"] != "Qwen/Qwen2.5-Coder-7B-Instruct" or LOCK["license"] != "apache-2.0":
        raise ValueError("Unexpected model or license")
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.download:
        space = sum(f["bytes"] for name, f in LOCK["files"].items() if not (FOLDER / name).exists())
        if shutil.disk_usage(FOLDER).free < space + 7 * 2**30:
            raise OSError("Insufficient free disk space")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda name: stage(name, args.download),
                      sorted(LOCK["files"], key=lambda n: LOCK["files"][n]["bytes"])))


if __name__ == "__main__":
    main()
