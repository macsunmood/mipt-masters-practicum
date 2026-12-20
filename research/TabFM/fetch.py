"""Загрузка оригинальных файлов Google в приватный кэш. Данные заявок не используются."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TABFM_CACHE", ROOT.parent / "tabfm_cache")).resolve()
COMMIT = "e546c6c5305ca589091d3836947e2a8508b4b0ee"
REVISION = "d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a"
SOURCE = CACHE / ("tabfm-" + COMMIT)
WEIGHTS = {
    "classification": "c34b2acf1274b2e7e2ccaf60b191e625a35da5416f1548dcd5b732f2aad1e717",
}
TERMS = "https://huggingface.co/google/tabfm-1.1.0-pytorch/blob/main/LICENSE"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def retrieve(kind):
    if kind == "source":
        if (SOURCE / "tabfm" / "__init__.py").is_file():
            return
        resp = requests.get(
            f"https://codeload.github.com/google-research/tabfm/zip/{COMMIT}", timeout=90
        )
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            if archive.comment.decode() != COMMIT:
                raise ValueError("Unexpected revision")
            for item in archive.namelist():
                if not (CACHE / item).resolve().is_relative_to(SOURCE):
                    raise ValueError("Invalid archive member")
                if item.startswith(SOURCE.name + "/tabfm/") or item.endswith("/LICENSE"):
                    archive.extract(item, CACHE)
        print("Source ready", COMMIT, flush=True)
        return
    folder = CACHE / kind
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("config.json", "model.safetensors"):
        dst = folder / name
        if dst.exists() and (name == "config.json" or digest(dst) == WEIGHTS[kind]):
            continue
        url = f"https://huggingface.co/google/tabfm-1.1.0-pytorch/resolve/{REVISION}/{kind}/{name}"
        part = folder / (name + ".part")
        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=(20, 180)) as r:
                    r.raise_for_status()
                    with open(part, "wb") as w:
                        for b in r.iter_content(2**20):
                            w.write(b)
                if name.endswith("safetensors") and digest(part) != WEIGHTS[kind]:
                    raise ValueError("Unexpected file digest")
                part.replace(dst)
                print(kind, name, dst.stat().st_size, flush=True)
                break
            except Exception as e:
                print(kind, name, type(e).__name__, str(e).split("?")[0][:160], flush=True)
                if attempt == 2:
                    raise RuntimeError(f"Could not retrieve {kind}/{name}") from None
                time.sleep(2 + attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research", action="store_true", help="Загрузить для некоммерческого исследования"
    )
    args = parser.parse_args()
    if not args.research:
        parser.error(
            "Ознакомьтесь с условиями " + TERMS + " и запустите с --research для учебной проверки."
        )
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(retrieve, ["source", *WEIGHTS]))
