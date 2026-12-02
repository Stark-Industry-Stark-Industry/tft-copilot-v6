"""Fetch the pinned, allowlisted TFT_GOAT source into a local data cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
from pathlib import Path
from urllib.request import Request, urlopen

from .goat_bridge import GOAT_COMMIT


REPOSITORY = "MielPopsssssss/TFT_GOAT"
API = f"https://api.github.com/repos/{REPOSITORY}"
SOURCE = f"https://raw.githubusercontent.com/{REPOSITORY}/{GOAT_COMMIT}"
ROOT = "src/tft_goat/"
EXPLICIT = {"LICENSE", ROOT + "__init__.py", ROOT + "config.py",
            ROOT + "surrogate/__init__.py", ROOT + "surrogate/net.py"}
PACKAGES = tuple(ROOT + name + "/" for name in ("data", "engine", "env"))


def _allowed(path: str) -> bool:
    return path in EXPLICIT or (path.startswith(PACKAGES) and path.endswith(".py") and "/riot/" not in path)


def _get(url: str, *, raw: bool = False) -> bytes:
    accept = "application/vnd.github.raw+json" if raw else "application/vnd.github+json"
    with urlopen(Request(url, headers={"Accept": accept, "User-Agent": "tft-copilot-v6"}), timeout=14) as response:
        return response.read()


def _git_blob(data: bytes) -> str:
    return sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _verified_source(path: str, expected: str) -> bytes:
    for url in (f"{SOURCE}/{path}", f"{API}/git/blobs/{expected}", f"{SOURCE}/{path}"):
        try:
            data = _get(url, raw=True)
        except OSError:
            continue
        if _git_blob(data) == expected:
            return data
    raise OSError(f"unable to download and verify pinned TFT_GOAT blob {path}")


def fetch_goat_source(dest: Path) -> int:
    tree = json.loads(_get(f"{API}/git/trees/{GOAT_COMMIT}?recursive=1"))
    if tree.get("truncated") or not isinstance(tree.get("tree"), list):
        raise ValueError("incomplete TFT_GOAT source tree")
    blobs = {entry["path"]: entry["sha"] for entry in tree["tree"]
             if entry["type"] == "blob" and _allowed(entry["path"])}
    if not EXPLICIT <= blobs.keys():
        raise ValueError("pinned TFT_GOAT source tree is missing required files")

    def copy(path: str) -> None:
        local = dest / path
        expected = blobs[path]
        if local.is_file() and _git_blob(local.read_bytes()) == expected:
            return
        data = _verified_source(path, expected)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)

    with ThreadPoolExecutor(max_workers=12) as download:
        for _ in download.map(copy, blobs):
            pass
    manifest = {"commit": GOAT_COMMIT, "blobs": blobs}
    (dest / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return len(blobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("runs/step2-goat-source"))
    args = parser.parse_args()
    print(f"goat_commit={GOAT_COMMIT} verified_blobs={fetch_goat_source(args.dest)}")


if __name__ == "__main__":
    main()
