"""Download and stream corpus passages without model dependencies."""

from .download import DEFAULT_CORPUS_URL, DownloadError, download_corpus
from .corpus import CorpusError, iter_corpus, load_passages, sample_corpus, validate_corpus
from .qa import import_qa, iter_qa, prepare_qa, validate_qa
from .passage_store import SQLitePassageStore, build_passage_store, verify_passage_store

__all__ = [
    "DEFAULT_CORPUS_URL",
    "CorpusError",
    "DownloadError",
    "download_corpus",
    "iter_corpus",
    "load_passages",
    "sample_corpus",
    "validate_corpus",
    "prepare_qa",
    "import_qa",
    "iter_qa",
    "validate_qa",
    "SQLitePassageStore",
    "build_passage_store",
    "verify_passage_store",
]
