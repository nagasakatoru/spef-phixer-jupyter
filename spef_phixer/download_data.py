#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SpeF-Phixer :: public spatial-transcriptomics dataset downloader
================================================================

Fetch public benchmark datasets (Xenium / Visium HD / DeepSpaceDB / ...) into a
target folder, ready for the SpeF-Phixer spatial-data adapter.

Examples
--------
    # list every dataset in the manifest and its download status
    python scripts/download_data.py --list

    # download one dataset into ./data/public/<dataset_id>/
    python scripts/download_data.py --dataset xenium_10x_crc --out ./data/public

    # download everything that has resolvable URLs
    python scripts/download_data.py --dataset all --out ./data/public

    # show what would happen without touching the network
    python scripts/download_data.py --dataset xenium_10x_crc --out ./data/public --dry-run

Design notes
------------
* Manifest-driven: URLs live in scripts/datasets.yaml (override with --manifest).
* A file with `url: null` is skipped with an actionable message (many portals
  require accepting terms before a direct link is exposed). Fill the url in the
  manifest once you have verified it.
* Robust transfer: streaming download, HTTP-Range resume of partial (.part)
  files, retries with backoff, optional sha256 / size verification, atomic
  rename, and automatic .zip/.tar/.tar.gz extraction.
* Stdlib-only for the transport (urllib); pyyaml is used for the manifest
  (already a SpeF-Phixer dependency). tqdm is used for progress if installed.

Layout produced
---------------
    <out>/<dataset_id>/
        raw/                 # downloaded originals + extracted contents
        dataset_meta.json    # platform + provenance, consumed by the adapter
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import ssl
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import yaml
except Exception as exc:  # pragma: no cover
    sys.stderr.write(
        "ERROR: PyYAML is required (pip install pyyaml).\n  underlying: %r\n" % (exc,)
    )
    raise

try:
    from tqdm import tqdm  # type: ignore
    _HAVE_TQDM = True
except Exception:
    _HAVE_TQDM = False


DEFAULT_MANIFEST = Path(__file__).resolve().parent / "datasets.yaml"
_USER_AGENT = "SpeF-Phixer-downloader/1.0 (+https://github.com/nagasakatoru/spef-phixer-jupyter)"
_CHUNK = 1 << 20  # 1 MiB


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def _human(nbytes: Optional[int]) -> str:
    if nbytes is None:
        return "?"
    n = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return ("%.0f %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%.1f TB" % n


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError("Manifest not found: %s" % manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    datasets = data.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Manifest has no 'datasets:' mapping: %s" % manifest_path)
    return datasets


def _dest_for(file_entry: Dict[str, Any], raw_dir: Path) -> Path:
    dest = file_entry.get("dest")
    url = file_entry.get("url")
    if not dest:
        if not url:
            raise ValueError("file entry needs either 'dest' or 'url'")
        dest = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1] or "download.bin"
    # a trailing slash means "directory placeholder" (manual multi-file drop)
    return raw_dir / dest


# --------------------------------------------------------------------------- #
# core download with resume + retries
# --------------------------------------------------------------------------- #
def _open_ranged(url: str, start: int, timeout: float):
    headers = {"User-Agent": _USER_AGENT}
    if start > 0:
        headers["Range"] = "bytes=%d-" % start
    req = Request(url, headers=headers)
    return urlopen(req, timeout=timeout)


def _download_one(
    url: str,
    dest: Path,
    timeout: float,
    retries: int,
) -> None:
    """Stream `url` to `dest` with resume and retry. Raises on final failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    attempt = 0
    while True:
        attempt += 1
        start = part.stat().st_size if part.exists() else 0
        try:
            resp = _open_ranged(url, start, timeout)
        except HTTPError as e:
            # 416 = range not satisfiable -> local .part already complete-ish; restart clean
            if e.code == 416 and part.exists():
                part.unlink()
                start = 0
                if attempt <= retries:
                    continue
            _fail_or_retry(e, attempt, retries, url)
            continue
        except (URLError, ssl.SSLError, http.client.HTTPException, OSError) as e:
            # URLError often wraps the real ssl/socket error; OSError covers
            # ConnectionError/TimeoutError. All are transient -> retry (resumes).
            _fail_or_retry(e, attempt, retries, url)
            continue

        # figure out total size (Content-Length is remaining bytes when ranged)
        try:
            remaining = int(resp.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            remaining = 0
        server_supports_range = resp.status == 206
        if start > 0 and not server_supports_range:
            # server ignored our Range -> restart from scratch
            start = 0
            part.unlink(missing_ok=True)  # type: ignore[call-arg]
        total = (start + remaining) if remaining else None

        mode = "ab" if start > 0 else "wb"
        bar = None
        if _HAVE_TQDM:
            bar = tqdm(
                total=total, initial=start, unit="B", unit_scale=True,
                unit_divisor=1024, desc=dest.name, leave=False,
            )
        try:
            with open(part, mode) as out:
                while True:
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    if bar is not None:
                        bar.update(len(chunk))
                    elif total:
                        done = out.tell()
                        pct = 100.0 * done / total
                        sys.stderr.write("\r  %s  %5.1f%%  (%s / %s)"
                                         % (dest.name, pct, _human(done), _human(total)))
                        sys.stderr.flush()
        except (HTTPError, URLError, ssl.SSLError,
                http.client.HTTPException, OSError) as e:
            # bad-record-mac / incomplete read / dropped socket mid-transfer.
            # OSError covers TimeoutError and ConnectionError. Retry resumes
            # from the bytes already written to the .part file.
            if bar is not None:
                bar.close()
            _fail_or_retry(e, attempt, retries, url)
            continue
        finally:
            if bar is not None:
                bar.close()
            try:
                resp.close()
            except Exception:
                pass
        if not _HAVE_TQDM and total:
            sys.stderr.write("\n")

        # success -> atomic rename
        os.replace(part, dest)
        return


def _fail_or_retry(exc: Exception, attempt: int, retries: int, url: str) -> None:
    if attempt > retries:
        raise RuntimeError("download failed after %d attempts: %s\n  url: %s"
                           % (attempt, exc, url))
    backoff = min(2.0 ** attempt, 30.0)
    _log("  ! transfer error (%s); retry %d/%d in %.0fs" % (exc, attempt, retries, backoff))
    time.sleep(backoff)


# --------------------------------------------------------------------------- #
# verification + extraction
# --------------------------------------------------------------------------- #
def _verify(dest: Path, entry: Dict[str, Any]) -> None:
    want_sha = entry.get("sha256")
    want_size = entry.get("size")
    if want_sha:
        got = _sha256(dest)
        if got.lower() != str(want_sha).lower():
            raise RuntimeError("sha256 mismatch for %s\n  expected %s\n  got      %s"
                               % (dest.name, want_sha, got))
        _log("  sha256 OK (%s)" % dest.name)
    elif want_size:
        got = dest.stat().st_size
        if int(got) != int(want_size):
            raise RuntimeError("size mismatch for %s: expected %s, got %s"
                               % (dest.name, want_size, got))
        _log("  size OK (%s)" % dest.name)


def _extract(archive: Path, keep_archive: bool) -> None:
    out_dir = archive.parent
    if zipfile.is_zipfile(archive):
        _log("  extracting zip -> %s" % out_dir)
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
    elif tarfile.is_tarfile(archive):
        _log("  extracting tar -> %s" % out_dir)
        with tarfile.open(archive) as t:
            _safe_tar_extract(t, out_dir)
    else:
        _log("  (not an archive, skipping extraction: %s)" % archive.name)
        return
    if not keep_archive:
        archive.unlink(missing_ok=True)  # type: ignore[call-arg]
        _log("  removed archive %s" % archive.name)


def _safe_tar_extract(tar: tarfile.TarFile, out_dir: Path) -> None:
    base = out_dir.resolve()
    for member in tar.getmembers():
        target = (out_dir / member.name).resolve()
        if not str(target).startswith(str(base)):
            raise RuntimeError("unsafe path in tar (path traversal): %s" % member.name)
    tar.extractall(out_dir)


# --------------------------------------------------------------------------- #
# per-dataset driver
# --------------------------------------------------------------------------- #
def _process_dataset(
    ds_id: str,
    ds: Dict[str, Any],
    out_root: Path,
    *,
    force: bool,
    dry_run: bool,
    no_extract: bool,
    timeout: float,
    retries: int,
) -> Tuple[int, int, int]:
    """Return (fetched, skipped_no_url, failed)."""
    raw_dir = out_root / ds_id / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    _log("\n=== %s ===" % ds_id)
    _log("  platform : %s" % ds.get("platform", "?"))
    if ds.get("description"):
        _log("  %s" % ds["description"])
    _log("  source   : %s" % ds.get("source_page", "?"))

    files: List[Dict[str, Any]] = ds.get("files") or []
    fetched = skipped = failed = 0

    for entry in files:
        url = entry.get("url")
        try:
            dest = _dest_for(entry, raw_dir)
        except ValueError as e:
            _log("  ! bad file entry: %s" % e)
            failed += 1
            continue

        if not url:
            skipped += 1
            _log("  - NEEDS URL -> %s" % dest.name)
            note = entry.get("note")
            if note:
                _log("      %s" % " ".join(str(note).split()))
            continue

        # directory placeholder cannot be a download target
        if str(entry.get("dest", "")).endswith("/"):
            _log("  ! 'dest' is a directory but a url was given; set a filename. (%s)" % dest)
            failed += 1
            continue

        already = dest.exists()
        if already and not force:
            try:
                _verify(dest, entry)
                _log("  = exists, OK -> %s (%s)" % (dest.name, _human(dest.stat().st_size)))
                # still (re)extract if requested and not obviously extracted
                if entry.get("extract") and not no_extract:
                    _extract(dest, bool(entry.get("keep_archive", True)))
                fetched += 1
                continue
            except RuntimeError as e:
                _log("  ! existing file failed verification, re-downloading: %s" % e)

        if dry_run:
            _log("  ~ would download %s -> %s" % (url, dest))
            fetched += 1
            continue

        try:
            _log("  > %s" % url)
            _download_one(url, dest, timeout=timeout, retries=retries)
            _verify(dest, entry)
            _log("  ok -> %s (%s)" % (dest, _human(dest.stat().st_size)))
            if entry.get("extract") and not no_extract:
                _extract(dest, bool(entry.get("keep_archive", True)))
            fetched += 1
        except Exception as e:  # noqa: BLE001 - report and continue with next file
            failed += 1
            _log("  ! FAILED %s\n      %s" % (dest.name, e))
            if ds.get("source_page"):
                _log("      get the file manually from: %s" % ds["source_page"])

    if not dry_run:
        _write_meta(out_root / ds_id, ds_id, ds)
    return fetched, skipped, failed


def _write_meta(ds_dir: Path, ds_id: str, ds: Dict[str, Any]) -> None:
    meta = {
        "dataset_id": ds_id,
        "platform": ds.get("platform"),
        "organ": ds.get("organ"),
        "condition": ds.get("condition"),
        "license": ds.get("license"),
        "source_page": ds.get("source_page"),
        "description": ds.get("description"),
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_dir": "raw",
    }
    ds_dir.mkdir(parents=True, exist_ok=True)
    with open(ds_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# listing
# --------------------------------------------------------------------------- #
def _cmd_list(datasets: Dict[str, Any]) -> None:
    _log("Available datasets (%d):\n" % len(datasets))
    for ds_id, ds in datasets.items():
        files = ds.get("files") or []
        have = sum(1 for e in files if e.get("url"))
        need = len(files) - have
        status = "ready" if (files and need == 0) else ("partial" if have else "needs URLs")
        _log("  %-24s [%s]  platform=%-11s files=%d (url set: %d, missing: %d)"
             % (ds_id, status, ds.get("platform", "?"), len(files), have, need))
        _log("      %s" % ds.get("source_page", ""))
    _log("\nFill missing URLs in the manifest, then run with --dataset <id> --out <dir>.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="download_data.py",
        description="Download public spatial-transcriptomics datasets for SpeF-Phixer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", "-d", default=None,
                   help="dataset id from the manifest, or 'all'")
    p.add_argument("--out", "-o", default="./data/public",
                   help="output root directory (default: ./data/public)")
    p.add_argument("--manifest", "-m", default=str(DEFAULT_MANIFEST),
                   help="path to datasets.yaml (default: alongside this script)")
    p.add_argument("--list", "-l", action="store_true",
                   help="list datasets in the manifest and exit")
    p.add_argument("--force", "-f", action="store_true",
                   help="re-download even if the target already exists")
    p.add_argument("--no-extract", action="store_true",
                   help="do not auto-extract downloaded archives")
    p.add_argument("--dry-run", action="store_true",
                   help="report actions without downloading")
    p.add_argument("--timeout", type=float, default=60.0,
                   help="socket timeout in seconds (default: 60)")
    p.add_argument("--retries", type=int, default=6,
                   help="retry attempts per file (default: 6)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest_path = Path(args.manifest).expanduser().resolve()

    try:
        datasets = _load_manifest(manifest_path)
    except Exception as e:  # noqa: BLE001
        _log("ERROR loading manifest: %s" % e)
        return 2

    if args.list:
        _cmd_list(datasets)
        return 0

    if not args.dataset:
        _log("Nothing to do. Use --list, or --dataset <id>|all --out <dir>.")
        return 1

    if args.dataset == "all":
        selected = list(datasets.items())
    else:
        if args.dataset not in datasets:
            _log("Unknown dataset '%s'. Known: %s"
                 % (args.dataset, ", ".join(datasets)))
            return 2
        selected = [(args.dataset, datasets[args.dataset])]

    out_root = Path(args.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    _log("Manifest : %s" % manifest_path)
    _log("Output   : %s" % out_root)

    tot_fetch = tot_skip = tot_fail = 0
    for ds_id, ds in selected:
        f, s, x = _process_dataset(
            ds_id, ds, out_root,
            force=args.force, dry_run=args.dry_run,
            no_extract=args.no_extract, timeout=args.timeout, retries=args.retries,
        )
        tot_fetch += f
        tot_skip += s
        tot_fail += x

    _log("\n--------------------------------------------------")
    _log("Summary: %d fetched/ok, %d need URLs, %d failed" % (tot_fetch, tot_skip, tot_fail))
    if tot_skip:
        _log("  -> fill the missing URLs in %s and re-run." % manifest_path.name)
    return 0 if tot_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
