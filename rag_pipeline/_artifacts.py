"""Hash, verify, and publish files produced by the pipeline."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform


CHUNK_SIZE = 1024 * 1024


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path):
    path = Path(path)
    digest = file_sha256(path)
    return {"size_bytes": path.stat().st_size, "sha256": digest}


def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("rag-pipeline", "datasets", "huggingface-hub", "numpy", "torch", "transformers", "faiss-cpu", "faiss-gpu", "faiss-gpu-cu12"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def write_json(path, payload, *, sync=True):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        if sync:
            stream.flush()
            os.fsync(stream.fileno())


def write_json_atomic(path, payload):
    path = Path(path)
    staged = path.with_name(path.name + ".part")
    try:
        write_json(staged, payload)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def new_directory(path):
    directory = Path(path)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"{directory}: output directory must be new or empty")
    return directory


@contextmanager
def staged_files(paths):
    """Yield owned staged paths; promote in order, with the manifest last.

    One writer per output is supported. Handled failures roll back only files
    created by this call. A hard process interruption can leave orphan files.
    """
    paths = [Path(path) for path in paths]
    stages = {path: path.with_name(path.name + ".part") for path in paths}
    if len({str(path.resolve()) for path in [*paths, *stages.values()]}) != 2 * len(paths):
        raise ValueError("artifact paths must be distinct")
    for path in [*paths, *stages.values()]:
        if path.exists():
            raise FileExistsError(f"{path}: output and .part paths must be new")
    owned, promoted = [], []
    try:
        for stage in stages.values():
            stage.parent.mkdir(parents=True, exist_ok=True)
            with stage.open("xb"):
                pass
            owned.append(stage)
        yield stages
        for path, stage in stages.items():
            stage.replace(path)
            promoted.append(path)
    except BaseException:
        for path in reversed(promoted):
            path.unlink(missing_ok=True)
        raise
    finally:
        for stage in owned:
            stage.unlink(missing_ok=True)


def input_metadata(path):
    """Read verified sidecar/experiment provenance if available, else None."""
    path = Path(path)
    sidecar = path.with_name(path.name + ".manifest.json")
    if not sidecar.exists():
        candidate = path.parent / "manifest.json"
        if not candidate.exists():
            return None
        with candidate.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        if not isinstance(metadata, dict) or metadata.get("kind") not in {"rag_experiment", "qa_evaluation"}:
            return None
        expected = metadata.get("files", {}).get(path.name)
        sidecar = candidate
    else:
        with sidecar.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        expected = metadata.get("output") if isinstance(metadata, dict) else None
    if not isinstance(metadata, dict) or metadata.get("complete") is not True or not isinstance(expected, dict):
        raise ValueError(f"{sidecar}: missing completed input provenance")
    actual = file_info(path)
    if any(expected.get(key) != value for key, value in actual.items()):
        raise ValueError(f"{sidecar}: input size/SHA-256 mismatch")
    return metadata
