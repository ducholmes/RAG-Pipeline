"""Streaming corpus downloads with explicit, verifiable local artifacts."""

from datetime import datetime, timezone
import gzip
from hashlib import sha256
from http.client import HTTPException
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
import zlib

from .._artifacts import CHUNK_SIZE, file_sha256, write_json, write_json_atomic
from .corpus import _corpus_format, _iter_corpus


DEFAULT_CORPUS_URL = (
    "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"
)


class DownloadError(RuntimeError):
    """The download failed or did not contain a usable corpus."""


def _check_content(path: Path, filename: str) -> None:
    # Exhaust gzip to verify its trailer/CRC without writing an uncompressed copy.
    # Record-level validation of the entire corpus is a separate explicit step.
    if filename.lower().endswith(".gz"):
        with gzip.open(path, "rb") as stream:
            while stream.read(CHUNK_SIZE):
                pass
    records = _iter_corpus(path, limit=1, format_name=filename)
    try:
        if next(records, None) is None:
            raise DownloadError("downloaded corpus contains no passages")
    finally:
        records.close()


def _cached_corpus(target: Path, manifest: Path, url: str) -> Path:
    try:
        with manifest.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        matches = (
            isinstance(metadata, dict)
            and metadata.get("kind") == "corpus_download"
            and metadata.get("requested_url") == url
            and metadata.get("filename") == target.name
            and metadata.get("size_bytes") == target.stat().st_size
            and metadata.get("sha256") == file_sha256(target)
        )
    except (OSError, ValueError):
        matches = False
    if not matches:
        raise FileExistsError(
            f"{target}: existing corpus/manifest is missing, incompatible, or changed; "
            "use another output directory or explicitly remove the old artifact"
        )
    return target


def download_corpus(
    output_dir: str | Path,
    url: str = DEFAULT_CORPUS_URL,
    *,
    filename: str | None = None,
    timeout: float = 30.0,
    retries: int = 2,
    resume: bool = False,
) -> Path:
    """Download a corpus over HTTP(S), returning its local path.

    A completed artifact is reused only when URL, filename, size and SHA-256
    match its manifest. With resume=True, HTTP ranges reuse partial bytes only
    when the server provides a strong ETag or Last-Modified validator. Otherwise
    downloads restart from byte zero. At most retries + 1 attempts
    are made, with bounded exponential backoff. No network access occurs for
    a verified cached artifact.

    Downloads check gzip integrity and the first record. Use validate_corpus
    afterward to check every record and ID uniqueness.
    """

    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("corpus URL must be an absolute HTTP(S) URL")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a non-negative integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a positive finite number")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    if filename is None:
        filename = unquote(PurePosixPath(parsed.path).name)
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or any(character in filename for character in '/\\:\x00')
    ):
        raise ValueError("filename must be a plain corpus filename, without a path")
    _corpus_format(Path(filename))

    directory = Path(output_dir)
    target = directory / filename
    manifest = directory / "manifest.json"
    if resume and target.exists() and not manifest.exists():
        staged_manifest = manifest.with_name(manifest.name + ".part")
        if staged_manifest.exists():
            _cached_corpus(target, staged_manifest, url)
            staged_manifest.replace(manifest)
            target.with_name(target.name + ".download.json").unlink(missing_ok=True)
    if target.exists() or manifest.exists():
        return _cached_corpus(target, manifest, url)
    directory.mkdir(parents=True, exist_ok=True)
    if resume:
        return _download_resumable(target, manifest, url, timeout=timeout, retries=retries)
    return _download_from_start(target, manifest, url, timeout=timeout, retries=retries)


def _download_from_start(target, manifest, url, *, timeout, retries):
    staged = target.with_name(target.name + ".part")
    staged_manifest = manifest.with_name(manifest.name + ".part")
    last_error = None
    for attempt in range(retries + 1):
        try:
            digest = sha256()
            size = 0
            request = Request(
                url,
                headers={"User-Agent": "rag-pipeline/0.1", "Accept-Encoding": "identity"},
            )
            with urlopen(request, timeout=timeout) as response:
                # No range request was sent, so an unsolicited partial response
                # cannot be treated as a complete corpus.
                if response.status != 200:
                    raise DownloadError(f"expected HTTP 200, received {response.status}")
                content_encoding = response.headers.get("Content-Encoding", "identity")
                if content_encoding.lower() not in {"", "identity"}:
                    raise DownloadError(f"unexpected HTTP Content-Encoding: {content_encoding}")
                length_header = response.headers.get("Content-Length")
                expected_size = int(length_header) if length_header is not None else None
                if expected_size is not None and expected_size < 0:
                    raise DownloadError("negative HTTP Content-Length")
                resolved_url = response.geturl()
                with staged.open("wb") as output:
                    while chunk := response.read(CHUNK_SIZE):
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            if expected_size is not None and size != expected_size:
                raise DownloadError(
                    f"incomplete download: expected {expected_size} bytes, received {size}"
                )
            _check_content(staged, target.name)
            downloaded_at = datetime.now(timezone.utc).isoformat()
            metadata = _download_manifest(
                target.name, url, resolved_url, downloaded_at, size, digest.hexdigest(),
            )
            write_json(staged_manifest, metadata, sync=False)
            staged.replace(target)
            staged_manifest.replace(manifest)
            return target
        except HTTPError as error:
            last_error = error
            error.close()
            if error.code not in {408, 429, 500, 502, 503, 504}:
                break
        except (OSError, EOFError, HTTPException, URLError, ValueError, DownloadError, zlib.error) as error:
            last_error = error
        finally:
            staged.unlink(missing_ok=True)
            staged_manifest.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(min(0.25 * 2**attempt, 2.0))
    raise DownloadError(f"could not download {url}: {last_error}") from last_error


def _source_validator(headers):
    etag = headers.get("ETag")
    if etag and not etag.startswith("W/"):
        return {"header": "ETag", "value": etag}
    modified = headers.get("Last-Modified")
    return {"header": "Last-Modified", "value": modified} if modified else None


def _download_resumable(target, manifest, url, *, timeout, retries):
    partial = target.with_name(target.name + ".part")
    checkpoint = target.with_name(target.name + ".download.json")
    state = None
    if checkpoint.exists():
        try:
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            if state["url"] != url or state["filename"] != target.name:
                raise ValueError("download checkpoint belongs to another source")
            if state.get("validator") is None:
                state = None
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid download checkpoint") from error
    if state is None:
        partial.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
    last_error = None
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if state and partial.exists() else 0
        headers = {"User-Agent": "rag-pipeline/0.1", "Accept-Encoding": "identity"}
        if offset:
            headers.update({"Range": f"bytes={offset}-", "If-Range": state["validator"]["value"]})
        try:
            try:
                response = urlopen(Request(url, headers=headers), timeout=timeout)
            except HTTPError as error:
                # A crash can leave all bytes on disk before final publication.
                if error.code == 416 and offset:
                    total = re.fullmatch(r"bytes \*/(\d+)", error.headers.get("Content-Range", ""))
                    same = _source_validator(error.headers) == state["validator"]
                    error.close()
                    if total and int(total[1]) == offset and same:
                        _validate_partial_corpus(partial, target.name, checkpoint)
                        return _publish_resumed_download(target, manifest, partial, checkpoint, state, url)
                    # The remote object changed, or cannot prove its identity.
                    partial.unlink(missing_ok=True)
                    checkpoint.unlink(missing_ok=True)
                    state = None
                    raise DownloadError("range no longer matches the source; retry from byte zero")
                raise
            with response:
                encoding = response.headers.get("Content-Encoding", "identity")
                if encoding.lower() not in {"", "identity"}:
                    raise DownloadError(f"unexpected HTTP Content-Encoding: {encoding}")
                validator = _source_validator(response.headers)
                if response.status == 206 and offset:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or validator != state["validator"]:
                        # Never append a range from an unverified remote version.
                        partial.unlink(missing_ok=True)
                        checkpoint.unlink(missing_ok=True)
                        state = None
                        raise DownloadError("invalid or changed HTTP range response")
                    end, total = int(match[2]), int(match[3])
                    if end < offset or end >= total:
                        raise DownloadError("invalid HTTP Content-Range bounds")
                    expected_body = end - offset + 1
                    mode = "ab"
                elif response.status == 200:
                    # If-Range failed or Range was ignored: replace, never append.
                    offset, mode = 0, "wb"
                    length = response.headers.get("Content-Length")
                    total = expected_body = int(length) if length is not None else None
                else:
                    raise DownloadError(f"unexpected HTTP {response.status}")
                if expected_body is not None and expected_body < 0:
                    raise DownloadError("negative Content-Length")
                state = {"url": url, "filename": target.name, "validator": validator,
                         "resolved_url": response.geturl(), "total_bytes": total}
                # Truncate an old version before recording the new validator.
                with partial.open(mode) as output:
                    if mode == "wb":
                        output.flush()
                        os.fsync(output.fileno())
                    write_json_atomic(checkpoint, state)
                    received = 0
                    try:
                        while chunk := response.read(CHUNK_SIZE):
                            output.write(chunk)
                            received += len(chunk)
                    finally:
                        output.flush()
                        os.fsync(output.fileno())
                if expected_body is not None and received != expected_body:
                    raise DownloadError(f"incomplete download: expected {expected_body}, received {received}")
                if total is not None and partial.stat().st_size != total:
                    raise DownloadError("remote range did not complete the corpus")
            _validate_partial_corpus(partial, target.name, checkpoint)
            return _publish_resumed_download(target, manifest, partial, checkpoint, state, url)
        except HTTPError as error:
            last_error = error
            error.close()
            if error.code not in {408, 429, 500, 502, 503, 504}:
                break
        except (OSError, EOFError, HTTPException, URLError, ValueError, DownloadError, zlib.error) as error:
            last_error = error
        finally:
            if not state or not state.get("validator"):
                partial.unlink(missing_ok=True)
                checkpoint.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(min(0.25 * 2**attempt, 2.0))
    raise DownloadError(f"could not download {url}: {last_error}") from last_error


def _validate_partial_corpus(partial, filename, checkpoint):
    try:
        _check_content(partial, filename)
    except (OSError, EOFError, ValueError, DownloadError, zlib.error):
        partial.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
        raise


def _publish_resumed_download(target, manifest, partial, checkpoint, state, url):
    downloaded_at = datetime.now(timezone.utc).isoformat()
    metadata = _download_manifest(
        target.name, url, state["resolved_url"], downloaded_at,
        partial.stat().st_size, file_sha256(partial),
    )
    # Stage both; a failure after the corpus rename remains explicitly incomplete.
    staged_manifest = manifest.with_name(manifest.name + ".part")
    write_json_atomic(staged_manifest, metadata)
    partial.replace(target)
    staged_manifest.replace(manifest)
    checkpoint.unlink(missing_ok=True)
    return target


def _download_manifest(filename, url, resolved_url, downloaded_at, size, digest):
    return {
        "kind": "corpus_download",
        "requested_url": url,
        "resolved_url": resolved_url,
        "downloaded_at_utc": downloaded_at,
        "filename": filename,
        "size_bytes": size,
        "sha256": digest,
        "content_checks": ["first_record"] + (["gzip_integrity"] if filename.lower().endswith(".gz") else []),
    }
