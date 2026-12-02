"""Build a pinned CommunityDragon bilingual package and verify the active set export."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from .cdragon_catalog import build_catalog, item_category, legacy_image_url, recipe_matrix
from .tooltip import resolve_tooltip


CDRAGON = "https://raw.communitydragon.org"
DATA_DRAGON = "https://ddragon.leagueoflegends.com/cdn"
LOCALES = {"zh_cn": "zh_CN", "en_us": "en_US"}
GROUPS = {"champions": "tft-champion", "items": "tft-item", "traits": "tft-trait", "augments": "tft-augments"}
VERSION = re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?")
IDENTIFIER = re.compile(r"[A-Za-z0-9_.+\-]+")
SUPPORT_NAMES = {"DA_ChaliceOfPower", "DA_RanduinsOmen", "DA_ZekesHerald", "DA_ZZRotPortal"}


def download(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "TFT-Copilot-V6/0.1"}), timeout=16) as response:
                return response.read()
        except HTTPError as exc:
            if attempt == 2 or (exc.code != 429 and exc.code < 500):
                raise
            retry = exc.headers.get("Retry-After", "")
            time.sleep(min(5, int(retry)) if retry.isascii() and retry.isdigit() else attempt + 1)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("retry loop should return or raise")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _pin_latest(root: str) -> str:
    metadata = json.loads(download(f"{root}/latest/content-metadata.json"))
    match = re.match(r"(\d+\.\d+)\.", metadata["version"])
    if match is None:
        raise ValueError(f"cannot pin CommunityDragon latest: {metadata['version']}")
    return match.group(1)


def _current_item_category(api_name: str, reference: dict) -> str:
    result = reference.get("category") or item_category({"apiName": api_name})
    if result:
        return result
    if api_name in SUPPORT_NAMES:
        return "SUPPORT"
    if any(word in api_name.casefold() for word in (
        "questitem", "scroll", "encore", "heavenlyprayer", "dangerousitem", "salvager",
    )):
        return "CONSUMABLE"
    if api_name.endswith("_UniqueItem"):
        return "ARTIFACT"
    raise ValueError(f"active item {api_name} lacks a verified category")


def _official_image_urls(root: str, row: dict) -> list[str]:
    image = row.get("image", {})
    group = image.get("group", "")
    if not isinstance(group, str) or not IDENTIFIER.fullmatch(group):
        return []
    names = dict.fromkeys(value for value in (image.get("icon"), image.get("full")) if value)
    return [f"{root}/img/{group}/{quote(name)}" for name in names
            if isinstance(name, str) and PurePosixPath(name).name == name and "\\" not in name]


def build_current_catalog(raw: dict, reference: dict, active_set: int, image_root: str) -> dict:
    for locale in LOCALES:
        modes = raw[locale, "stage_rounds"]["data"]
        if f"Standard{active_set}" not in modes:
            raise ValueError(f"{locale} has no Standard{active_set} game mode")
    result: dict = {"set_number": active_set, "audit": {"unpaired": {}}}
    for group in GROUPS:
        first, second = (raw[locale, group]["data"] for locale in LOCALES)
        if first.keys() != second.keys():
            raise ValueError(f"bilingual {group} differs: {sorted(first.keys() ^ second.keys())}")
        paired = {}
        for key in sorted(first):
            if not IDENTIFIER.fullmatch(key) or any(locale[key]["id"] != key for locale in (first, second)):
                raise ValueError(f"inconsistent exported identifier {key}")
            row = {"apiName": key, "icon_urls": _official_image_urls(image_root, second[key])}
            for locale, dataset in zip(LOCALES, (first, second), strict=True):
                entry = dataset[key]
                description = entry.get("description") or entry.get("desc")
                expanded, missing = resolve_tooltip(description or "", entry.get("effects") or {})
                row[locale] = {"name": entry["name"], "description": expanded if description is not None else None,
                               "raw_description": description, "unresolved": list(missing)}
            if group == "champions":
                cost, tier = second[key]["cost"], second[key]["tier"]
                if (cost, tier) != (first[key]["cost"], first[key]["tier"]) or not (
                    1 <= tier <= 5 and (cost == tier or (tier == 5 and cost > tier))
                ):
                    raise ValueError(f"unexpected shop champion tier/cost {key}: {tier}/{cost}")
                row.update(cost=cost, tier=tier)
            elif group == "items":
                old = reference["items"].get(key, {})
                row.update(category=_current_item_category(key, old), composition=old.get("composition") or [])
            paired[key] = row
        result[group] = paired
    axes, cells = recipe_matrix(result["items"])
    result["recipe_matrix"] = {
        "components": axes, "items": cells,
        "composition_source": "CommunityDragon reference cross-checked by active item identifiers",
        "reference_set": reference["set_number"],
    }
    result["stage_rounds"] = raw["en_us", "stage_rounds"]["data"][f"Standard{active_set}"]
    return result


def normalize_png(data: bytes, *, size: int = 96, margin: int = 4) -> tuple[bytes, list[int]]:
    if margin < 0 or size <= 2 * margin:
        raise ValueError("invalid image dimensions or margin")
    with Image.open(BytesIO(data)) as original:
        if original.format != "PNG":
            raise ValueError("asset did not decode as PNG")
        original_size = list(original.size)
        image = original.convert("RGBA")
    bbox = image.getbbox(alpha_only=True)
    if bbox is None:
        raise ValueError("asset has no nontransparent pixels")
    tight = image.crop(bbox)
    inside = size - 2 * margin
    fitting = ImageOps.contain(tight, (inside, inside), Image.Resampling.LANCZOS)
    result = Image.new("RGBA", (size, size))
    result.paste(fitting, ((size - fitting.width) // 2, (size - fitting.height) // 2))
    encoded = BytesIO()
    result.save(encoded, format="PNG", optimize=True)
    return encoded.getvalue(), original_size


def _save_icon(directory: Path, group: str, name: str, urls: list[str]) -> tuple[str, str, dict]:
    if not IDENTIFIER.fullmatch(name) or name in {".", ".."}:
        raise ValueError(f"unsafe icon identifier {name!r}")
    errors = []
    for url in urls:
        try:
            raw = download(url)
            icon, original_size = normalize_png(raw)
        except (OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
            continue
        relative = f"icons/{group}/{name}.png"
        (directory / relative).write_bytes(icon)
        return group, name, {"path": relative, "source": url, "source_size": original_size,
                             "source_sha256": hashlib.sha256(raw).hexdigest(),
                             "sha256": hashlib.sha256(icon).hexdigest()}
    return group, name, {"error": errors or ["no icon reference published"]}


def sync(output: Path, *, legacy_patch: str, legacy_set: int, official_export: str | None,
         active_set: int | None, workers: int = 12, icons: bool = True) -> dict:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if workers < 1 or workers > 32:
        raise ValueError("workers must be between 1 and 32")
    if legacy_patch == "latest":
        legacy_patch = _pin_latest(CDRAGON)
    if not VERSION.fullmatch(legacy_patch) or (official_export is not None and not VERSION.fullmatch(official_export)):
        raise ValueError("invalid patch version")
    if (official_export is None) != (active_set is None):
        raise ValueError("official-export and active-set must be supplied together")
    reference_root = f"{CDRAGON}/{legacy_patch}"
    urls = {f"communitydragon/{locale}.json": f"{reference_root}/cdragon/tft/{locale}.json" for locale in LOCALES}
    if official_export is not None:
        official_root = f"{DATA_DRAGON}/{official_export}"
        kinds = {**GROUPS, "stage_rounds": "tft-stage-round-data"}
        urls.update({f"official/{locale}/{kind}.json": f"{official_root}/data/{lang}/{filename}.json"
                     for locale, lang in LOCALES.items() for kind, filename in kinds.items()})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        blobs = dict(zip(urls, pool.map(download, urls.values()), strict=True))
    parsed = {name: json.loads(blob) for name, blob in blobs.items()}
    reference = build_catalog(*(parsed[f"communitydragon/{locale}.json"] for locale in LOCALES), legacy_set)
    if official_export is None:
        catalog = reference
        for group in GROUPS:
            for row in catalog[group].values():
                row["icon_urls"] = [legacy_image_url(reference_root, value) for value in row["icon_paths"]]
    else:
        active = {(locale, kind): parsed[f"official/{locale}/{kind}.json"] for locale in LOCALES for kind in kinds}
        catalog = build_current_catalog(active, reference, active_set, official_root)
    catalog["sources"] = {"communitydragon_patch": legacy_patch, "communitydragon_set": legacy_set,
                          "official_export": official_export, "active_set": catalog["set_number"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".cdragon-") as scratch:
        staged = Path(scratch) / "cache"
        staged.mkdir()
        source_files = {}
        for key, blob in blobs.items():
            relative = f"sources/{key}"
            path = staged / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            source_files[key] = {"url": urls[key], "path": relative, "sha256": hashlib.sha256(blob).hexdigest()}
        if official_export is not None:
            write_json(staged / "communitydragon-reference.json", reference)
        missing = {}
        saved = {}
        if icons:
            for group in GROUPS:
                (staged / "icons" / group).mkdir(parents=True)
                saved[group] = 0
            jobs = [(group, key, row["icon_urls"]) for group in GROUPS for key, row in catalog[group].items()]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = (pool.submit(_save_icon, staged, *job) for job in jobs)
                for future in list(futures):
                    group, name, asset = future.result()
                    catalog[group][name]["asset"] = asset
                    if "path" in asset:
                        saved[group] += 1
                    else:
                        missing[f"{group}/{name}"] = asset["error"]
        write_json(staged / "catalog.json", catalog)
        manifest = {
            **catalog["sources"], "sources": source_files,
            "counts": {group: len(catalog[group]) for group in GROUPS},
            "communitydragon_counts": {group: len(reference[group]) for group in GROUPS},
            "icons_saved": saved, "missing_icons": missing,
            "catalog_sha256": hashlib.sha256((staged / "catalog.json").read_bytes()).hexdigest(),
        }
        write_json(staged / "manifest.json", manifest)
        staged.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-patch", default="latest")
    parser.add_argument("--legacy-set", type=int, required=True)
    parser.add_argument("--official-export")
    parser.add_argument("--active-set", type=int)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    try:
        report = sync(args.output, legacy_patch=args.legacy_patch, legacy_set=args.legacy_set,
                      official_export=args.official_export, active_set=args.active_set,
                      workers=args.workers, icons=not args.metadata_only)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"sync failed: {exc}\n")
    print(json.dumps({key: report[key] for key in ("counts", "icons_saved", "active_set")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
