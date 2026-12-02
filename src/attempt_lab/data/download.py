"""Download and extract the latest OpenPowerlifting bulk CSV snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

from attempt_lab.config import MANIFEST_PATH, OPENPOWERLIFTING_URL, RAW_DIR, ZIP_FILENAME


def _find_csv_member(zf: zipfile.ZipFile) -> str:
    """Locate the main openpowerlifting CSV inside the downloaded archive."""
    candidates = [
        name
        for name in zf.namelist()
        if Path(name).name.startswith("openpowerlifting-") and name.endswith(".csv")
    ]
    if not candidates:
        candidates = [name for name in zf.namelist() if name.endswith(".csv")]
    if not candidates:
        raise FileNotFoundError("No CSV file found inside openpowerlifting-latest.zip")
    # Pick the largest CSV if multiple exist.
    return max(candidates, key=lambda n: zf.getinfo(n).file_size)


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest using bounded chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_snapshot(
    url: str = OPENPOWERLIFTING_URL,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> Path:
    """Download openpowerlifting-latest.zip, extract its CSV, and write manifest.json."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ZIP_FILENAME
    manifest_path = raw_dir / MANIFEST_PATH.name

    etag: str | None = None
    last_modified: str | None = None

    if zip_path.exists() and not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        csv_path = raw_dir / manifest["csv_filename"]
        if csv_path.exists():
            print(f"Snapshot already present at {csv_path}; use --force to re-download.")
            return csv_path

    if force or not zip_path.exists():
        print(f"Downloading {url} -> {zip_path} ...")
        req = Request(url, headers={"User-Agent": "attempt-lab/0.1"})
        tmp_zip = zip_path.with_suffix(".zip.part")
        with urlopen(req, timeout=120) as resp, tmp_zip.open("wb") as out:
            etag = resp.headers.get("ETag")
            last_modified = resp.headers.get("Last-Modified")
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp_zip.replace(zip_path)
    elif manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        etag = prev.get("etag")
        last_modified = prev.get("last_modified")

    with zipfile.ZipFile(zip_path, "r") as zf:
        member = _find_csv_member(zf)
        csv_filename = Path(member).name
        csv_path = raw_dir / csv_filename
        tmp_csv = csv_path.with_suffix(".csv.part")
        print(f"Extracting {member} -> {csv_path} ...")
        with zf.open(member) as src, tmp_csv.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        tmp_csv.replace(csv_path)

    manifest = {
        "url": url,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "etag": etag,
        "last_modified": last_modified,
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": _sha256_file(zip_path),
        "csv_filename": csv_filename,
        "csv_bytes": csv_path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download snapshot even if cached")
    args = parser.parse_args()
    download_snapshot(force=args.force)


if __name__ == "__main__":
    main()
