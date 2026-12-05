"""HTTP range checkpoints; a server validator is required to reuse bytes."""

from datetime import datetime, timezone
from http.client import HTTPException
import json
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib

from ._io import CHUNK_SIZE, file_sha256
from .download import DownloadError, _check_content
from .store import _atomic_json


def _validator(headers):
    etag = headers.get("ETag")
    if etag and not etag.startswith("W/"):
        return {"header": "ETag", "value": etag}
    modified = headers.get("Last-Modified")
    return {"header": "Last-Modified", "value": modified} if modified else None


def download_resumable(target, manifest, url, *, timeout, retries):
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
                    same = _validator(error.headers) == state["validator"]
                    error.close()
                    if total and int(total[1]) == offset and same:
                        _validate_content(partial, target.name, checkpoint)
                        return _publish(target, manifest, partial, checkpoint, state, url)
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
                validator = _validator(response.headers)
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
                    _atomic_json(checkpoint, state)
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
            _validate_content(partial, target.name, checkpoint)
            return _publish(target, manifest, partial, checkpoint, state, url)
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


def _validate_content(partial, filename, checkpoint):
    try:
        _check_content(partial, filename)
    except (OSError, EOFError, ValueError, DownloadError, zlib.error):
        partial.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
        raise


def _publish(target, manifest, partial, checkpoint, state, url):
    metadata = {"kind": "corpus_download", "requested_url": url,
                "resolved_url": state["resolved_url"], "filename": target.name,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "size_bytes": partial.stat().st_size, "sha256": file_sha256(partial),
                "content_checks": ["first_record"] + (["gzip_integrity"] if target.name.lower().endswith(".gz") else [])}
    # Stage both; a failure after the corpus rename remains explicitly incomplete.
    staged_manifest = manifest.with_name(manifest.name + ".part")
    _atomic_json(staged_manifest, metadata)
    partial.replace(target)
    staged_manifest.replace(manifest)
    checkpoint.unlink(missing_ok=True)
    return target
