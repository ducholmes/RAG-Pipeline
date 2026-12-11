# RAG-Pipeline

A small Python library for RAG experiments in other paper repositories. Import
individual components and keep the paper's method and experiment script in its
own repository.

**Implemented now: corpus preparation, dense encoding, resumable embedding storage,
CPU/CUDA FAISS Flat indexes and float32 shards, SQLite passage storage,
question-to-passage retrieval, and a Transformers
QA reader, HF QA preparation, EM/F1 evaluation, and cached/live experiment runners.**
Corpus/local QA preparation and evaluation use the Python standard library;
dense encoding, indexing, the reader and HF benchmark loading are optional extras.
Python 3.10+ is required. Both encoding and indexing support CPU and optional CUDA.

For a complete corpus without loading all passage text or vectors into RAM, see
[the full-corpus workflow](#full-corpus-sqlite-persisted-float32-shards-cached-experiments).
The earlier subset/Flat examples remain useful for small development runs.

## Roadmap and responsibilities

```text
data → retrieval → method from the paper → reader → evaluation
```

1. **Corpus (implemented):** download, stream, validate, and create development subsets.
2. **Retrieval (implemented):**
   Contriever-MSMARCO encoding, resumable pickle files, CPU inner-product indexes
   and optional single-GPU execution; batched question-to-Document retrieval and
   EXIT-style `ctxs` JSONL export.
3. **Reader (implemented):** single-question Transformers generation, EXIT/custom
   QA prompts, explicit CPU/CUDA float32/float16, token counts and reading latency.
   Optional 4-bit loading and batched generation are deferred.
4. **QA data and evaluation (implemented):** pinned HF NQ-Open, TriviaQA,
   HotpotQA and xanhho/2WikiMultihopQA; EXIT-style EM/F1 and token/latency summaries.
5. **Baseline and integration (implemented):** cached/live runner, warm-up/repeats,
   importable pipeline and a callable context-compression interface.

`data/` prepares source passages. `retrieval/` consumes its iterator to encode
passages. Corpus preparation never chunks passages, creates embeddings, or
builds an index. Later stages will be added separately;
their modules are not empty placeholders in this version.

## Install

From the cloned repository:

```bash
python -m pip install -e .
```

For development, optionally create a virtual environment first:

```bash
python -m venv .venv
# Linux / Colab:
source .venv/bin/activate
# Windows PowerShell (instead):
# .venv\Scripts\Activate.ps1
python -m pip install -e .
```

In a Colab notebook, install into its current Python environment with
`%pip install -e /content/RAG-Pipeline` after cloning there. Corpus preparation
does not need a GPU runtime.

For full-Wikipedia preparation on a Colab GPU runtime, open
[`notebooks/prepare_colab.ipynb`](notebooks/prepare_colab.ipynb). It mounts Google
Drive, installs `.[retrieval,index-gpu]`, checks real FAISS GPU execution, then
downloads the corpus, builds a SQLite passage store, generates embeddings,
builds resumable float32 index shards on GPU, and saves a Top-5 search check.
All artifacts/checkpoints go directly to `MyDrive/RAG/artifacts/`; code and model
cache stay in `/content`. Change the output directory in the first code cell.
The notebook records the first installed repository commit and dependency
versions on Drive and reuses them after a runtime replacement. Start with a
fresh GPU runtime; the GPU wheel needs a compatible Linux/Python/CUDA 12/GPU
combination, not simply a CUDA-enabled PyTorch installation.

Then open [`notebooks/run_rag_colab.ipynb`](notebooks/run_rag_colab.ipynb) in a
fresh L4/A100 GPU runtime to run retrieval and the Llama-3.1-8B-Instruct reader
against those artifacts. Set `MODE="cached"` to retrieve batches once and reuse
saved contexts, or `MODE="live"` to retrieve for each question. Defaults are NQ
dev, 100 questions (`LIMIT=None` for the full split), Top-20 and a float16 reader.
Select `nq`, `triviaqa`, `hotpotqa` or `2wiki` in the config cell. Grant the
notebook access to a Colab `HF_TOKEN` secret whose account has Llama model access.
QA, contexts, resumable predictions and EM/F1/token/timing summaries are saved on
Drive; each mode has its own run directory. Change `RUN_NAME` when changing
experiment settings. This notebook reuses prepare's commit/constraints and
records its reader revision/environment separately, without changing prepare's
artifacts. Live full-index retrieval from Drive can be slow because it scans the
shards for each question.

In another paper repository, install this project using its local path, or pin
the Git commit when installing from its remote. Normal imports work regardless
of the current directory; there is no need to modify `sys.path` or copy files.

## Prepare the Wikipedia corpus

The default download is `psgs_w100.tsv.gz`, the DPR Wikipedia passage artifact
referenced by the official [Contriever retrieval instructions](https://github.com/facebookresearch/contriever#question-answering-retrieval).
This is the initial retrieval reference, not a claim that it identifies EXIT's
exact unpublished retrieval artifact. QA benchmark preparation is a separate
step described below; it does not replace or rebuild the passage corpus.

```bash
python prepare_data.py download --output-dir artifacts/corpora/dpr-wikipedia
python prepare_data.py validate --input artifacts/corpora/dpr-wikipedia/psgs_w100.tsv.gz
python prepare_data.py sample --input artifacts/corpora/dpr-wikipedia/psgs_w100.tsv.gz --output artifacts/corpora/wiki-small.jsonl --limit 1000
```

After installation, the same commands are available as `rag-prepare-data` or
`python -m rag_pipeline.data.cli` from any working directory. Paths are interpreted
relative to the caller, never relative to this package.

To use a different HTTP(S) source:

```bash
rag-prepare-data download --url https://example.org/passages.jsonl.gz --output-dir artifacts/corpora/custom
```

Use `--filename corpus.jsonl.gz` when the URL does not end in a supported filename.
For a corpus already on disk, simply call `validate`, `sample`, or `iter_corpus`;
no download manifest is required to read a user-supplied corpus.

### Download behavior

- Streams bytes to a `.part` file, then promotes the completed artifact and its
  manifest. The compressed file is retained; no second uncompressed copy is needed.
- Checks the HTTP byte count when available, the first corpus record, and gzip
  integrity including its CRC/trailer. **Full record validation and duplicate-ID
  checking are a separate `validate` command.**
- Uses a 30-second network timeout and two retries by default. `--timeout` and
  `--retries` override these. Transient HTTP errors and interrupted transfers are
  retried. Add `--resume` to retain validated HTTP Range checkpoints; without it,
  each attempt starts at byte zero.
- Reuses a completed download offline only if its requested URL, filename, byte
  count, and SHA-256 match `manifest.json`. A same-size content change is detected.
  This verification reads the cached file once.
- Refuses to overwrite an existing corpus with an absent, changed, or incompatible
  manifest. Choose a new output directory or explicitly remove the old artifact.
  Use one output directory per downloaded corpus.

The download manifest records requested/resolved URLs, UTC timestamp, filename,
byte count, SHA-256, and content checks. The locally computed hash identifies the
artifact; it is not an upstream-published checksum. Raw artifacts are not edited
or deleted after preparing a subset. See the source's terms for corpus use.

## Corpus formats and API

Supported formats are UTF-8 `.tsv`, `.tsv.gz`, `.jsonl`, and `.jsonl.gz`.

- **TSV:** a header containing `id`, `text`, and `title` in any order. Quoted tabs,
  newlines, and quotes follow standard CSV parsing rules.
- **JSONL:** one object per nonblank line with `id` and `text`; `title` is optional.
  Extra fields/columns are ignored.
- IDs must be nonempty strings or integers; integers become strings. String IDs
  such as `"001"` are preserved. Text must be a nonblank string. Missing/null JSONL
  titles become `""`; other title values must be strings.
- Title/text whitespace, Unicode, passage boundaries, and source order are
  preserved. No lowercasing, trimming, splitting, deduplication, or renumbering.
- Bad records raise `CorpusError` with the source path and record line when
  available. Duplicate IDs remain visible in a normal read and fail validation.

```python
from rag_pipeline import Document
from rag_pipeline.data import (
    download_corpus,
    iter_corpus,
    sample_corpus,
    validate_corpus,
)

path = download_corpus(output_dir="/content/artifacts/corpora/wiki")

for document in iter_corpus(path, limit=1000):
    # Document(id: str, title: str, text: str, score: float | None = None)
    print(document.id, document.title)

report = validate_corpus(path)
subset = sample_corpus(path, "/content/artifacts/corpora/wiki-small.jsonl", limit=1000)
```

`iter_corpus` is an iterator, not a list. It streams one record at a time and
does not read the entire corpus into memory. A limited read only validates the
selected records. If stopping before the iterator is exhausted, close it (for
example with `contextlib.closing`) to release the file promptly.

`validate_corpus` scans every record and exhausts gzip streams, rejects empty
corpora, and checks ID uniqueness using a temporary disk-backed SQLite database.
Its return value contains `path`, `format`, `documents`, and `valid`. The temporary
database is removed after validation, including on failure. Its disk space grows
with the number of IDs; corpus text is not stored there.

`sample_corpus` writes the first N passages as uncompressed JSONL. A shorter
source produces all available passages. It preserves IDs and refuses existing
output/manifest paths or an output referring to the source. It writes
`<output-stem>.manifest.json` containing source path/hash, output hash/size,
requested limit, actual count, UTC timestamp, and the `first_n` selection rule.
Hashing scans the complete source file, but only the selected records are parsed;
sampling is not full validation. Subsets are for development, not full-Wikipedia
benchmark results.

## Layout

```text
rag_pipeline/
  types.py                 Document, independent of models
  data/
    download.py            HTTP downloads and cache verification
    download_resume.py     HTTP Range / If-Range checkpoints
    store.py               Immutable SQLite passages and resumable import
    loaders.py             Streaming, full validation, subsets
    cli.py                 Thin wrapper around the public API
    _io.py                 Internal hashing/manifest helpers
  retrieval/
    contriever.py          Contriever and load_retriever
    encoder.py             DenseEncoderModel, finite and streaming APIs
    embeddings.py          Bounded pickle files, manifest, verified reader, resume
    index.py               EXIT-style CPU/CUDA Indexer and build_index helper
    shards.py              Persisted float32 Flat shards and bounded loading
    workspace.py           Disk-backed shard-first benchmark retrieval
    normalize_text.py      Reference text normalization (MIT)
    NOTICE.md              Third-party attribution and modifications
  experiment_resume.py     Question and output-byte checkpoints for the runner
prepare_data.py            CLI entry point from the checkout
generate_passage_embeddings.py  CLI for persistent embedding generation
build_index.py             Build a Flat index without model dependencies
examples/inspect_corpus.py Import/use example; accepts a local corpus
examples/encode_corpus.py  Encode corpus/query batches, without saving embeddings
examples/gpu_index_smoke.py  Real-GPU correctness check for FP32/FP16 and disk I/O
tests/fixtures/            Small committed corpora
artifacts/                 Ignored local/downloaded/generated artifacts
```

Recommended artifact directories are `artifacts/corpora/`, `datasets/`,
`embeddings/`, `indexes/`, `retrieved/`, and `results/` (all under `artifacts/`).
Create these as needed; large data does not belong in Git.

## Dense encoding: API shared with EXIT

Install the optional dependencies into the same environment as your experiment:

```bash
python -m pip install -e ".[retrieval]"
```

The extra adds NumPy, PyTorch 2.6+ and Transformers 4.x. FAISS is not needed at this
stage. Importing `rag_pipeline` or `rag_pipeline.data` still works without this
extra, and importing retrieval APIs does not download a checkpoint. Only an
explicit `load_retriever` call loads the model/tokenizer.

```python
from rag_pipeline.data import iter_corpus
from rag_pipeline.retrieval import DenseEncoderModel, load_retriever

model, tokenizer, model_name = load_retriever(
    "facebook/contriever-msmarco",
    device="cuda",             # Use "cpu" for CPU; None selects CUDA if available.
    dtype="float32",           # CUDA also supports explicit "float16".
    revision=None,             # Set a Hub commit for a pinned experiment.
    cache_dir=None,
)
encoder = DenseEncoderModel(model, tokenizer=tokenizer, max_length=512)

for document_ids, embeddings in encoder.iter_encode_corpus(
    iter_corpus("artifacts/corpora/wiki-small.jsonl"), batch_size=32
):
    # IDs and rows are aligned; shape is (batch_count, model_hidden_size).
    print(document_ids, embeddings.shape)

queries = encoder.encode_queries(["How do solid-state drives store data?"], batch_size=32)
print(encoder.metadata)
```

The default loader supports BERT checkpoints from the Hub or a local Hugging Face
`save_pretrained` folder. It returns `(model, tokenizer, model_name)` as in the
reference. Model and tokenizer use the same requested revision, pinned to the
resolved config commit when available. `local_files_only=True` prevents Hub
downloads. CPU uses float32; CUDA supports float32 and float16. The default is
float32 on both devices. There is no quantization in this encoder.

### Reference behavior and deliberate changes

The implementation follows `Contriever` / `load_retriever` from EXIT's
`compressors/baselines/recomp_extr/contriever.py` and `DenseEncoderModel` from
`utils/src/beir_utils.py`, also found in upstream
[Contriever](https://github.com/facebookresearch/contriever). Names and inference
logic are retained where applicable:

| API / behavior | This package |
| --- | --- |
| `Contriever.forward(..., normalize=False)` | Masked mean pooling by default; reference CLS pooling also available |
| `load_retriever(...)` | Returns model, tokenizer, model name; adds revision/cache/device/dtype options |
| `DenseEncoderModel(...)` | Keeps query/doc encoder, tokenizer, max_length and preprocessing/normalization arguments |
| `encode_queries(queries, batch_size=32)` | Finite sequence of strings to a NumPy array |
| `encode_corpus(corpus, batch_size=32)` | Finite collection of dictionaries or Documents to a NumPy array; IDs optional |
| `iter_encode_corpus(corpus, batch_size=32)` | Added streaming API yielding `(IDs, array)`; IDs required |
| `normalize(text)` | Retained verbatim from the reference module, with its MIT notice |

Passages are formatted as `title + " " + text` when the title is nonempty.
Missing/null titles become empty. Queries are used directly with no prefix.
Optional preprocessing first applies reference text normalization and then
lowercasing, matching `DenseEncoderModel`. All flags (`norm_query`, `norm_doc`,
`lower_case`, `normalize_text`) default to false. The underlying checkpoint's
tokenizer may still apply its own normalization.

`max_length=512` includes special tokens, which are added by default. The tokenizer
pads/truncates on the right; truncation changes only the encoder input, not the
source documents. Limits exceeding either model or tokenizer capacity are
rejected. This does not split long passages into new chunks.

Changes from the reference are limited to standalone imports, device handling,
float32 pooling/output, validation, streaming, metadata, and using the query model
as the document model when no separate document model is supplied. Encoding runs
in eval/inference mode. There are no fixed `.cuda()` calls, BEIR dependencies,
distributed gathering, training checkpoint conversion, random initialization,
or XLM support in this version.

Pooling accumulates in float32 even when the model computes in float16. All
returned arrays are contiguous CPU NumPy float32. These are deliberate numeric
differences from pooling/output directly in float16; do not expect bit-identical
results across precision modes or devices.

Finite APIs accumulate their results in memory. The streaming API consumes only
one batch at a time, preserves passage order and IDs (including duplicate IDs),
and flushes the final partial batch. Use corpus validation to check uniqueness.
Empty finite inputs return `(0, hidden_size)` arrays; an empty stream yields no
batches. The wrapper requires query/document encoders to have equal dimensions
and follow Contriever's pooled-output / `normalize` keyword contract.

`encoder.metadata` is a JSON-serializable description of each encoder's identity,
requested/resolved revision when available, dimension, pooling, actual device and
dtype, tokenizer identity, and encoding options. Batch size is a per-call argument;
record it with the experiment config. The persistence API below records it with
the embedding files and manifest.

Smoke-test a small corpus on Colab (after cloning and installing the extra):

```bash
python examples/encode_corpus.py artifacts/corpora/wiki-small.jsonl --device cuda --batch-size 32 --limit 1000
# Explicit float16 on CUDA:
python examples/encode_corpus.py artifacts/corpora/wiki-small.jsonl --device cuda --dtype float16 --limit 100
```

For CPU, use `--device cpu`; for a saved local tiny model, also pass `--model PATH`,
`--local-files-only` and a matching `--max-length`. The example checks embedding
shape/finiteness, prints metadata and verifies repeated query encoding. It does
not write embeddings, build an index, or retrieve passages yet.

Attribution, modification notes and source licenses are included in
[retrieval/NOTICE.md](rag_pipeline/retrieval/NOTICE.md) and the bundled files.

## Save passage embeddings and resume on Colab

Use the same retrieval extra as the encoder; no new dependencies or FAISS are
needed. The command uses familiar Contriever argument names:

```bash
python generate_passage_embeddings.py \
  --passages artifacts/corpora/wiki-small.jsonl \
  --output_dir artifacts/embeddings/wiki-small-contriever \
  --model_name_or_path facebook/contriever-msmarco \
  --per_gpu_batch_size 32 \
  --passage_maxlength 512 \
  --passages_per_file 100000 \
  --device cuda \
  --dtype float32
```

If the notebook stops, rerun **the same command with `--resume` added**. Put
artifacts on persistent storage if the Colab runtime may be replaced; a path on a
mounted Drive can be passed directly. Use `--device cpu` for CPU or explicitly
select `--dtype float16` on CUDA. A small first run can use `--limit 1000` and its
own output directory. `--limit` defaults to the full corpus.

Other options are `--prefix` (default `passages`), `--revision`, `--cache_dir`,
`--local_files_only`, `--lowercase`, `--normalize_text`, and `--norm_doc`.
`--per_gpu_batch_size` controls inference on either CPU or CUDA; despite its
reference name it is not restricted to GPUs. No distributed launch is required.
Progress is logged to stderr every 100 inference batches and on each saved file;
the final manifest path is printed to stdout.

### Artifact format and memory

```text
artifacts/embeddings/wiki-small-contriever/
  manifest.json
  passages_00000.pkl
  passages_00001.pkl
  ...
```

Each pickle holds exactly `(document_ids, embeddings)`, matching the reference
Contriever payload: a list of string IDs and a NumPy float32 array with shape
`(passages_in_file, dimension)`. It can also be read using the reference
`ids, embeddings = pickle.load(stream)` flow. The format uses pickle protocol 5,
supported by this package's Python 3.10+ requirement. Only load pickle artifacts
you created or obtained from a trusted source; a checksum is an integrity check.

Batch size and file size are independent. The writer preallocates a buffer for
at most `--passages_per_file` vectors and splits incoming batches at exact file
boundaries. It preserves ID/order, including repeated IDs, and flushes a smaller
last file. It never collects all corpus embeddings. At 768 dimensions, the
default 100,000-vector buffer is about 307 MB, plus the inference batch, IDs and
model memory. Reduce `--passages_per_file` to use a smaller buffer. The reader
loads one whole file at a time. Duplicate-ID checking remains a corpus
validation step; persistence does not deduplicate or renumber IDs.

The versioned manifest records corpus path, byte count and SHA-256, selected
limit, encoder metadata, batch/file settings, ordered filenames, per-file
hashes/counts/sizes, total passages, completion state, UTC timestamps, library
versions and Git SHA when available. The full compressed or uncompressed source
file is hashed, even when `--limit` selects only a prefix. A local checkpoint
should remain unchanged during a run/resume; model revisions are recorded when
the loader can resolve them.

### Python API from another paper repository

```python
from rag_pipeline.retrieval import (
    DenseEncoderModel, embed_passages, iter_embeddings, load_retriever,
)

model, tokenizer, _ = load_retriever(device="cuda")
encoder = DenseEncoderModel(model, tokenizer=tokenizer)
manifest_path = embed_passages(
    encoder,
    "artifacts/corpora/wiki-small.jsonl",
    "artifacts/embeddings/wiki-small-contriever",
    batch_size=32,
    passages_per_file=100000,
    resume=False,  # True only when continuing an existing run.
)

for ids, embeddings in iter_embeddings(manifest_path.parent):
    # Or use build_index below to build directly from this artifact directory.
    print(len(ids), embeddings.shape)
```

Generation takes an existing encoder; it does not create one internally.
`iter_embeddings` needs only NumPy and the installed base package; it never
imports Torch, Transformers or loads an encoder. All public paths are relative
to the caller, so both APIs can be imported from another project. Library
progress uses standard Python logging, which the caller can configure.

### Commit and resume behavior

- A payload is written to `.pkl.part`, flushed and renamed to `.pkl`. An atomic
  manifest replacement then confirms that file. Only confirmed files are read.
- An output directory must be new or empty for a fresh run. `--resume` requires
  an existing manifest and verifies corpus hash/size/limit, encoder metadata,
  batch/file settings and package/NumPy/Torch/Transformers versions. Corpus paths
  may change if the file contents are identical. Git SHA is recorded, not used
  as a compatibility check.
- Resume verifies all committed files before encoding. It skips their passage
  count in the source iterator without rerunning inference for those passages.
  Raw gzip skipping still reads from the beginning, and source hashing scans the
  full file. For raw files, batch size, precision, file size, preprocessing and
  limit cannot change within one run. SQLite resume seeks directly to the next
  row; it allows batch size and device changes with unchanged dtype, semantic
  encoder configuration, file size, limit and library versions. Sessions record
  the actual execution configuration. Expanding a limited run needs a new directory.
- A file interrupted before manifest confirmation is not consumed and is
  rewritten at the next deterministic filename. Previously committed files are
  never overwritten. One writer per output directory is supported.
- A completed and verified run returns its manifest without further encoding.
  The CLI still initializes its encoder to compare resolved configuration.
- Missing/corrupt committed files or mismatched configuration raise an error.
  Empty/broken corpora are not marked complete. A source change detected during
  generation leaves the run incomplete.
- Readers reject incomplete runs by default. `iter_embeddings(path,
  allow_incomplete=True)` reads only committed files for progress inspection.
  Unlisted files and `.part` files are ignored; completed file names and the
  manifest order are checked before use.

On each read, hashes, tuple structure, ID count, vector dimension, float32 dtype,
and finite values are checked. The index builder below consumes this iterator;
embedding generation itself does not build an index or retrieve passages.

## Build and search a FAISS index

For CPU, install the independent `index` extra to work with saved embeddings. It needs
NumPy and `faiss-cpu`, without Torch, Transformers, a GPU, or model downloads:

```bash
python -m pip install -e ".[index]"
# To encode questions and search in the same environment:
python -m pip install -e ".[retrieval,index]"
```

Build from a **completed** embedding directory:

```bash
python build_index.py \
  --embeddings_dir artifacts/embeddings/wiki-small-contriever \
  --output_dir artifacts/indexes/wiki-small-flat \
  --indexing_batch_size 100000
```

Dimension comes from the embedding manifest; it is not hardcoded to 768. The
builder reads files in manifest order, verifies them with `iter_embeddings`, and
adds slices of at most `--indexing_batch_size` vectors to FAISS. It does not
concatenate all embedding files. It verifies the final vector/ID counts against
the embedding manifest. Logs go to stderr and the final manifest path to stdout.

**Memory:** reading embeddings is incremental, but the complete `IndexFlatIP`
and its external ID mapping stay in RAM. Vectors alone take `4 * N * dimension`
bytes (about 3.1 GB per million 768-dimensional vectors). File splitting does not
turn this into an on-disk index. This version targets small-corpus validation;
full-Wikipedia memory optimization, PQ, multi-GPU and index sharding are later
steps. The command logs a vector-memory estimate before loading the payloads.

### Indexer API, matching the EXIT names

Use the programmatic builder instead of the CLI, with a new/empty output
directory. The independent three-dimensional example below uses its own path.

```python
import numpy as np
from rag_pipeline.retrieval import Indexer, build_index

# Build from saved embedding files, serialize, and get an immediately usable index:
index = build_index(
    "artifacts/embeddings/wiki-small-contriever",
    "artifacts/indexes/wiki-small-flat",
    indexing_batch_size=100000,
)

# Or construct/add vectors directly:
small = Indexer(vector_sz=3)
small.index_data(["001", "002"], np.array([[1, 0, 0], [0, 2, 0]], dtype=np.float32))
results = small.search_knn(np.array([[1, 0.5, 0]], dtype=np.float32), top_docs=5)
ids, scores = results[0]  # One (list[str], float32 NumPy array) pair per query.

small.serialize("artifacts/indexes/example-flat")
loaded = Indexer(vector_sz=3)
loaded.deserialize_from("artifacts/indexes/example-flat")
assert loaded.search_knn(np.array([[1, 0.5, 0]]), 5)[0][0] == ids
```

The class retains `index` and `index_id_to_db_id` from EXIT's Indexer. Its
constructor accepts `vector_sz`, plus keyword-only `device="cpu"` and
`use_float16=False`; the reference PQ arguments are not exposed yet.
`index_data` validates before adding, converts real numeric arrays to
contiguous float32, and updates the ID mapping only after FAISS succeeds.
Integer IDs become strings; existing strings such as `"001"`, source order and
duplicate IDs are preserved. Invalid shapes, mismatched counts, bool/string/object
vectors and non-finite float32 values are rejected. An empty valid add batch is a
no-op. If vectors are appended after serialization/loading, previous `metadata`
is cleared because that saved manifest no longer describes the modified index.

Search uses **exact, unnormalized inner product**; larger scores rank first.
For ordinary Contriever defaults this is not cosine similarity. `search_knn`
accepts an array `(Q, vector_sz)`, a positive `top_docs`, and an optional
`index_batch_size=2048`. It returns scores as NumPy float32 arrays, as in the
reference code. Ties retain FAISS's native order; no extra tie-breaking is added.
If Top-k exceeds the index size, it returns all available vectors, without
mapping padded `-1` positions to the last document. An empty query array returns
`[]`; an empty index returns empty IDs/scores for each query. No vector
normalization or model inference is performed by this module.

### Saved index and integrity

```text
artifacts/indexes/wiki-small-flat/
  index.faiss          FAISS binary, readable by faiss.read_index
  index_meta.faiss     Pickle list of external IDs, matching the EXIT payload
  manifest.json        Completion record, metadata, hashes and provenance
```

The manifest records its format version, index type, metric, dimension, vector
count, hashes/sizes of both payloads, UTC timestamp and NumPy/FAISS/package
versions. `build_index` also stores the embedding manifest path, SHA-256 and a
snapshot of that manifest, preserving corpus identity and encoder settings.
`serialize(path, source_metadata=...)` accepts optional JSON-serializable source
metadata for manually constructed indexes. When re-saving an unchanged loaded
index it preserves its source metadata by default; a newly constructed index
without source metadata records `null`.

Payloads are staged through `.part` files and the manifest is committed last.
Fresh build/serialize requires a new or empty directory. There is **no index-build
resume** in this version: after interruption, rebuild in another new/empty
directory using the saved embeddings; no corpus re-encoding is needed.

Loading requires the manifest and verifies both file hashes, native FAISS type,
inner-product metric, expected dimension, vector count and ID count. A failed
load leaves the existing Indexer state unchanged. `loaded.metadata` exposes the
verified manifest. As with embedding pickles, load only index artifacts you
created or obtained from a trusted source. Older EXIT payloads have compatible
binary/mapping layouts, but directories lacking this package's manifest are not
accepted by this verified loader.

Tests use FAISS CPU and small deterministic vectors, compare scores/rankings
with NumPy dot products, cover invalid/empty/oversized-Top-k cases, verify
save/load and interrupted writes, and exercise the CLI from another working
directory with model imports blocked. Base/data imports still need no extras.
The next stage will encode questions, search this index, and fetch title/text by
ID to return Documents; Indexer itself returns only IDs and scores.

## Optional single-GPU FAISS execution

GPU execution needs a **GPU-enabled FAISS build**, not merely a CUDA-enabled
PyTorch install. It uses only FAISS and NumPy; no Torch imports are added to
index operations. CPU remains the default, even in an environment with a GPU.

Choose exactly one extra: `index` installs `faiss-cpu`, while `index-gpu`
installs the CUDA 12 community wheel `faiss-gpu-cu12`. CPU and GPU distributions
expose the same `faiss` module; do not install both extras in one environment.
If replacing a distribution after importing FAISS in a notebook, restart the
kernel before checking GPU support. Installing an extra does not change the
default execution device: select `device="cuda:0"` explicitly for GPU work.

### Environment setup

On Linux, the [official FAISS installation instructions](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)
provide a supported Conda route, for example in a compatible environment:

```bash
conda install -c pytorch -c nvidia -c conda-forge faiss-gpu
python -m pip install -e . numpy
# If the encoder is also needed, install only its extra:
python -m pip install -e ".[retrieval]"
```

For a fresh Colab GPU runtime, a CUDA-12-compatible example is:

```python
# In the cloned project directory, in notebook cells:
%pip uninstall -y faiss-cpu
%pip install -e ".[index-gpu]"
# Include the encoder when preparing passages or encoding queries:
%pip install -e ".[retrieval,index-gpu]"
```

`faiss-gpu-cu12` is a **community wheel**, not an official Meta/PyTorch release.
Check the [publisher's supported Python/CUDA/GPU combinations](https://pypi.org/project/faiss-gpu-cu12/)
against the runtime. This example is not a promise that the wheel fits every
Colab runtime; use a compatible wheel or the official installation/build route.
Do not then install `.[index]` or `.[retrieval,index]`, which would add the CPU
distribution. No code in this package automatically installs/replaces FAISS.

Check the installed build before using a GPU index:

```python
import faiss
print(faiss.__version__)
print("GPU APIs:", hasattr(faiss, "StandardGpuResources"))
print("GPUs:", faiss.get_num_gpus())
```

The package validates GPU resources/cloning APIs and the selected device using
FAISS itself. Missing support, unavailable devices and CUDA errors fail clearly;
it never silently falls back to CPU or changes precision.

### GPU API and CLI

```python
from rag_pipeline.retrieval import Indexer, build_index

# Add/search on the selected GPU, with float32 storage by default:
gpu = Indexer(768, device="cuda:0")

# Or use float16 storage to reduce vector VRAM:
gpu_half = Indexer(768, device="cuda:0", use_float16=True)
gpu_half.deserialize_from("artifacts/indexes/wiki-small-flat")
ids, scores = gpu_half.search_knn(query_embeddings, top_docs=20)[0]

# Build directly on GPU from existing embedding files:
index = build_index(
    "artifacts/embeddings/wiki-small-contriever",
    "artifacts/indexes/wiki-small-gpu",
    device="cuda:0",
    use_float16=True,
)
```

Choose the programmatic builder or the CLI with a new/empty output directory:

```bash
python build_index.py \
  --embeddings_dir artifacts/embeddings/wiki-small-contriever \
  --output_dir artifacts/indexes/wiki-small-gpu \
  --device cuda:0 \
  --use_float16
```

`device="cuda"` means `cuda:0`; `cuda:N` selects another device. Only one GPU is
used. `use_float16=True` on CPU is rejected. This flag controls index storage,
independently of the encoder's `dtype`. Inputs and returned scores remain
CPU NumPy float32 arrays. Transfers are handled by FAISS, so performance depends
on corpus size, query batch size, Top-k and transfer costs.

GPU search uses the classic FAISS backend, with an effective Top-k limit of
2048. The requested Top-k is first clamped to the vector count; an effective
value above 2048 raises an error rather than changing backends. Empty queries
still return `[]`. The GPU resources object remains alive with the Indexer.
These restrictions follow the [FAISS GPU API](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU).

### Precision, disk compatibility, and memory

Float32 is the GPU baseline closest to CPU. Float16 storage rounds vectors and
can change scores/rankings; CPU/GPU kernels can also differ numerically. Input
and snapshot values outside finite float16 range are rejected before half
conversion; non-finite output scores are rejected as well.

GPU indexes are converted to a temporary CPU snapshot before writing
`index.faiss`, as required by [FAISS I/O](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning).
The active GPU index/resources are retained. The on-disk native format remains
CPU `IndexFlatIP` with float32 values, and a saved index can be loaded onto CPU
or GPU. All previous file hashes/type/count checks remain in place; GPU clone
failure leaves the old Indexer state unchanged.

The manifest version remains 1, with additive `execution` (`device`,
`use_float16`) and `float16_quantized` fields. Old CPU manifests missing these
fields remain valid. `metadata` describes the saved artifact; the read-only
`device` and `use_float16` attributes describe the current runtime. The
`float16_quantized` property tracks whether vectors have passed through half
storage, including a GPU-half conversion performed while loading a CPU artifact.

**Returning to CPU/float32 does not restore rounded vector values.** The disk
snapshot contains half-rounded values expanded to float32. The precision-history
flag survives later save/load and adding more vectors, even if later storage
is float32. Rebuild from the original float32 embedding files to restore full
input precision.

GPU vector storage takes about `N * dimension * (2 or 4)` bytes, plus FAISS GPU
scratch space and the active input batch. IDs remain on CPU. Saving additionally
needs a full float32 CPU snapshot in RAM; loading over an existing live index
can temporarily need both old and new indexes. GPU speed does not make an index
of arbitrary size fit in VRAM. This section describes the legacy single Flat
index. The full-corpus shard workflow below bounds active vector memory and
always uses float32. There is no multi-GPU or automatic batch/precision adjustment.

### Real-GPU smoke test

```bash
python examples/gpu_index_smoke.py --device cuda:0
```

This standalone NumPy/FAISS check uses deterministic, separated-score vectors to
compare GPU float32 with CPU and GPU float16 with a half-rounded reference. It
also verifies GPU-to-CPU disk snapshots, GPU reload, CPU-to-GPU loading, IDs,
vector counts and precision history. It prints the FAISS version, device, GPU
count and error measurements. It is a correctness test, not a benchmark; it
fails when GPU capability is absent instead of reporting a successful GPU test.

## Retrieve passages for questions

`DenseRetriever` connects the existing query encoder, FAISS index and corpus
lookup. Install both `.[retrieval,index]` for CPU use. For FAISS GPU installations,
follow the GPU setup above and install `.[retrieval]` without the CPU FAISS extra.

### Import from a paper repository

```python
from rag_pipeline.data import load_passages
from rag_pipeline.retrieval import DenseEncoderModel, DenseRetriever, Indexer, load_retriever

model, tokenizer, _ = load_retriever("facebook/contriever-msmarco", device="cpu")
encoder = DenseEncoderModel(model, tokenizer=tokenizer)
index = Indexer(encoder.dimension)  # optional: device="cuda:0", use_float16=True
index.deserialize_from("artifacts/indexes/wiki-small-contriever")
passages = load_passages("artifacts/corpora/wiki-small.jsonl")
retriever = DenseRetriever(encoder, index, passages)

results = retriever.retrieve(
    ["Who wrote Pride and Prejudice?", "Where was Jane Austen born?"],
    top_k=20,
    batch_size=32,
)
for document in results[0]:
    print(document.id, document.title, document.text, document.score)
```

Supply the same checkpoint/revision and preprocessing settings used for passage
embeddings. The example assumes the default encoder settings and an unlimited
embedding run. If embedding used `limit=N`, use `load_passages(..., limit=N)`.
The API checks dimensions but leaves model/corpus provenance to the caller;
the CLI below reads and checks that provenance automatically.

`load_passages(path, limit=None)` accepts the same TSV/JSONL/gzip formats as
`iter_corpus`, returns `{str_id: Document}`, preserves source text/title, and
rejects duplicate selected IDs. **This legacy helper holds all selected passage
text in RAM**, in addition to the index and model. Use `SQLitePassageStore` and
the full-corpus workflow below for bounded passage lookup. Corpus files remain
unchanged.

`retrieve(questions, top_k=20, batch_size=32)` returns `list[list[Document]]`,
one list per question in input order. It encodes/searches at most `batch_size`
questions at a time and preserves FAISS order and inner-product scores without
normalization or reranking. It creates new scored Documents, keeping the source
mapping unchanged. An empty question sequence returns `[]`; an empty index
returns an empty list per question. Nonblank strings are required; pass a list,
not a single question string. Top-k is clamped to vector count and the existing
GPU effective Top-k limit still applies. A missing passage ID raises an error.

### Export EXIT-style contexts

Create a JSONL input, for example `questions.jsonl`:

```jsonl
{"id":"q1","question":"Who wrote Pride and Prejudice?","answers":["Jane Austen"]}
{"id":"q2","question":"Where was Jane Austen born?"}
```

Run from the cloned pipeline repository (or use an absolute script path):

```bash
python retrieve.py \
  --passages artifacts/corpora/wiki-small.jsonl \
  --index_dir artifacts/indexes/wiki-small-contriever \
  --questions questions.jsonl \
  --output artifacts/retrieval/wiki-small-questions.jsonl \
  --top_k 20 \
  --batch_size 32
```

Each output line retains the input fields and adds/replaces `ctxs`:

```json
{"id":"q1","question":"Who wrote Pride and Prejudice?","answers":["Jane Austen"],"ctxs":[{"id":"42","title":"Jane Austen","text":"...","score":12.34}]}
```

The score above is illustrative. `ctxs` has the title/text/score fields consumed
by EXIT's `get_documents`; the library's Document class also carries `id`.
Keep evaluation Top-k at or below the number of exported contexts: EXIT requires
at least that many. This script retrieves passages only; it does not generate
answers or compute QA metrics. `answers`, when present, is a string or a list of
strings; extra input fields are retained. Blank lines are skipped and an empty
questions file produces an empty output file.

The CLI uses the embedding manifest snapshot stored inside the index. Original
embedding files and their original manifest path need not exist. It verifies
the supplied corpus's size/SHA-256, applies the original embedding limit, and
checks passage count and indexed IDs. A byte-identical corpus can be relocated.
Indexes saved manually without the required provenance must be rebuilt with
`build_index` for CLI use; they can still be supplied directly to `DenseRetriever`.

The query checkpoint, pinned Hub revision when available, pooling, maximum
length, special tokens, text preprocessing and normalization flags come from
the saved encoder metadata. This CLI supports a query model and tokenizer from
the same checkpoint/revision. Local checkpoints must remain at the recorded
path; use an absolute checkpoint path when generating embeddings if other
working directories will be used. Local checkpoint contents must remain
unchanged: model weights are not hashed by the current encoder metadata.

Runtime defaults are CPU/float32 for both query encoding and indexing. Select
them independently, for example:

```bash
python retrieve.py \
  --passages artifacts/corpora/wiki-small.jsonl \
  --index_dir artifacts/indexes/wiki-small-contriever \
  --questions questions.jsonl \
  --output artifacts/retrieval/wiki-small-gpu.jsonl \
  --encoder_device cuda:0 --encoder_dtype float16 \
  --index_device cuda:0 --use_float16
```

Encoder float16 and FAISS half storage each require CUDA and an explicit flag.
Runtime device/dtype can differ from embedding generation; this may change
scores numerically. `--cache_dir` and `--local_files_only` are forwarded to the
model loader. No checkpoint, preprocessing or corpus override is guessed.

Questions and output are processed by batch. The CLI writes a `.part` output
and promotes it only after successful completion; failed runs remove their own
partial output. Existing output or `.part` files are refused. There is no
retrieval resume for this legacy Flat path. For shards, use the resumable disk
workspace described below.

Retrieval also writes `<output>.manifest.json`, recording the input hash, verified
QA provenance when a sidecar exists, and retriever/index/corpus settings. Output
and manifest commit together with the manifest last. This lets downstream runs
retain the original HF dataset revision after retrieval. Existing manifests and
their `.part` paths are also refused. The original JSONL schema is unchanged.

To load the same verified retriever in paper code, use:

```python
retriever = DenseRetriever.from_index(
    "artifacts/indexes/wiki-small-contriever",
    "artifacts/corpora/wiki-small.jsonl",
    encoder_device="cpu", encoder_dtype="float32",
    index_device="cpu", use_float16=False,
    local_files_only=True,
)
```

This reads the saved query encoder configuration, applies the embedding corpus
limit, and performs the same corpus/hash checks as `retrieve.py`. `metadata`
reports encoder/index/corpus provenance and current index precision/device.

## Generate answers with the reader

Install the reader separately, or alongside retrieval/index dependencies:

```bash
python -m pip install -e ".[reader]"
# CPU retrieval + reader in one environment:
python -m pip install -e ".[retrieval,index,reader]"
```

The reader uses Transformers `AutoModelForCausalLM` and `AutoTokenizer`, with
no FAISS dependency. Imports of `format_context` and `build_qa_prompt` work with
only the Python standard library; importing the class does not load weights.
Model/tokenizer loading happens in the constructor. No default model is selected.

### Import in another paper repository

```python
from rag_pipeline.reader import TransformersReader, format_context

reader = TransformersReader(
    model_name_or_path="meta-llama/Llama-3.1-8B-Instruct",
    device="cuda:0",
    dtype="float16",
    max_new_tokens=100,
)
context = format_context(documents)  # Document objects from DenseRetriever
result = reader.generate_answer("Who wrote Pride and Prejudice?", context)
print(result["answer"], result["context_tokens"], result["reading_time"])
```

`generate_answer(question, context)` takes two strings, so paper code can supply
its own compressed context directly. Nonblank questions are preserved as given;
an empty context is allowed. This version generates one answer at a time, with
`do_sample=False`, `num_beams=1` and `max_new_tokens=100` by default. Checkpoint
sampling defaults are replaced by the reader's greedy settings. Generated text
contains only the new answer, decoded with special tokens removed and stripped.

Device defaults to CPU and dtype to float32. Float32 works on CPU/CUDA;
float16 requires an explicit `dtype="float16"` and a CUDA device. There is no
automatic device selection, mixed precision, device map, quantization or OOM
fallback. The full model must fit on the selected device. `revision`,
`cache_dir`, and `local_files_only` are supported. Hub tokenizer/weight reads
are pinned to the resolved config commit when available. Models must be
decoder-only causal LMs with a tokenizer chat template and a finite model or
tokenizer context-length limit.

### Context and question formatting

`format_context(documents)` accepts a sequence of `Document` objects or mappings
with title/text. Passages remain in input order:

```python
passage = title + "\n" + text if title else text
context = "\n\n".join(passages)
```

Missing/null titles become empty strings; text must be a nonblank string. No ID,
score, numbering or extra labels are inserted. Text, title and question are not
normalized or truncated. An empty passage sequence returns an empty context.
For example:

```text
Pride and Prejudice
Pride and Prejudice is a novel by Jane Austen.

Jane Austen
Jane Austen was an English novelist.
```

The default QA template matches the EXIT reader's Table 7 prompt content:

```text
Context information is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the query. Do not provide any explanation.
Query: {question}
Answer:
```

This content is sent as a single `user` message through the tokenizer's chat
template with `add_generation_prompt=True`; the reader adds no `system`
message. Chat-rendered special tokens are tokenized with
`add_special_tokens=False` to avoid adding BOS/EOS again. The model's EOS/EOT
list is retained for stopping, rather than replacing it with a single tokenizer
EOS token. If no pad ID exists, the first EOS ID supplies it.

Set `prompt_template` on the constructor to change the QA instructions. Both
plain `{question}` and `{context}` placeholders are required; other placeholders,
format specifications and conversions are rejected. Escape literal braces as
`{{` and `}}`. This replaces the user-message body, not the model's chat template.

### Token and latency definitions

`generate_answer` returns a dictionary with:

| Field | Definition |
| --- | --- |
| `answer` | Decoded answer text, without the input prompt |
| `context_tokens` | Reader tokenizer count for context alone, without special tokens |
| `prompt_tokens` | Actual model input length, including question, instructions and chat special tokens |
| `output_tokens` | Newly generated IDs, including any generated EOS/EOT token |
| `reading_time` | Wall-clock seconds for QA/chat rendering, tokenization, transfer, generation and decoding |

Timing uses `time.perf_counter()` and synchronizes the selected CUDA device
before starting and after generation. CPU has no CUDA synchronization. Model
loading, retrieval, context-only token counting and file I/O are excluded.
Context tokens are counted after the reading timer has stopped. Each call is
measured once, with no automatic warm-up; first-call initialization can therefore
affect latency. Repeated measurement, warm-up and aggregate QA evaluation are
left for the evaluation stage. Transformers timings are backend-specific.

`prompt_tokens + max_new_tokens` must fit the minimum valid model/tokenizer
limit, even if generation might stop early. An overflow raises an error before
generation and keeps the complete context unchanged. No usable finite limit
also raises an error. Token counts use the reader tokenizer, so they can differ
from retriever token counts or the word tokens used by a later F1 metric.

### Run on retrieval JSONL

Input is the `question`/optional `id`/optional `answers`/`ctxs` JSONL exported
above. `answers` may be a string or a list of strings and is never fed to the
reader. The CLI selects `ctxs[:top_k]`, requires at least that many contexts,
and preserves the rest of the input fields, including the original `ctxs`.

```bash
python generate_answers.py \
  --input artifacts/retrieval/wiki-small-questions.jsonl \
  --output artifacts/answers/baseline.jsonl \
  --model_name_or_path meta-llama/Llama-3.1-8B-Instruct \
  --top_k 20 \
  --device cuda:0 \
  --dtype float16 \
  --max_new_tokens 100
```

For a local offline checkpoint, pass its folder as `--model_name_or_path`, add
`--local_files_only`, and select `--device cpu --dtype float32` if needed.
`--top_k` defaults to 20. Use a smaller explicit value for small corpus smoke
tests. A custom UTF-8 template is loaded with `--prompt_template_file prompt.txt`.

Each output line keeps the input fields and adds/replaces `context`,
`prediction`, `context_tokens`, `prompt_tokens`, `output_tokens`, and
`reading_time`. `prediction` contains the reader's `answer`, keeping ground truth
in `answers` separate. The context string records the exact selected baseline
context; a custom compression method should pass and record its own context
from paper code. Blank lines are skipped; empty input produces empty JSONL.
No answers are scored in this stage.

The sidecar `baseline.jsonl.manifest.json` records input/output SHA-256 and size,
record count, model/tokenizer identities and resolved revision, actual device
and dtype, QA/chat templates, effective generation settings, Top-k, context
format, measurement definitions and library versions. Local model weights are
not hashed; retain the unchanged checkpoint when reproducing an experiment.

Output and manifest are staged in `.part` files and committed with the manifest
last. Existing final/staged paths are refused. A handled failure removes the
run's staged files and rolls back its output if manifest commit fails. A hard
process interruption can leave staged/orphan files; only a completed manifest
marks a finished run. There is no resume; use a new output path or remove
unwanted artifacts before retrying. Only one writer per output path is supported.

## Prepare Hugging Face QA benchmarks

Install the optional benchmark loader:

```bash
python -m pip install -e ".[qa]"
```

The default evaluation split is **dev** for all four profiles:

| Pipeline name | HF dataset | Config / file | HF source split |
| --- | --- | --- | --- |
| `nq` | [google-research-datasets/nq_open](https://huggingface.co/datasets/google-research-datasets/nq_open) | `nq_open` | `validation` |
| `triviaqa` | [mandarjoshi/trivia_qa](https://huggingface.co/datasets/mandarjoshi/trivia_qa) | `unfiltered.nocontext` | `validation` |
| `hotpotqa` | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | `fullwiki` | `validation` |
| `2wiki` | [xanhho/2WikiMultihopQA](https://huggingface.co/datasets/xanhho/2WikiMultihopQA) | `dev.parquet` | `dev` |

`dev` and `validation` are aliases in the preparation API. The manifest records
normalized `split="dev"` and the actual `source_split` separately. Train/test
requests must exist in the chosen source and contain answer labels; unlabeled
splits fail rather than switching to another split or filtering rows silently.

```bash
python prepare_qa.py download \
  --dataset 2wiki --split dev \
  --output artifacts/qa/2wiki-dev.jsonl \
  --cache_dir artifacts/hf-cache \
  --limit 100
```

`--dataset` can be any name in the table. `--revision` defaults to `main`; it is
resolved to an immutable commit SHA before loading. NQ/TriviaQA/HotpotQA load
their configured HF dataset at that SHA. 2Wiki downloads the selected
`train.parquet`, `dev.parquet` or `test.parquet` directly from **xanhho's repo at
that SHA**, then uses the generic Parquet loader. It does not execute the repo's
legacy dataset script or follow the script's external download URLs.

HF caches are reused. `--limit` selects the first N rows after loading and does
not promise an N-row-only network download. `--cache_dir` controls dataset cache
placement and the explicit 2Wiki Hub download; set `HF_HOME` as well to relocate
the underlying Hub library cache. After preparation, retrieval/experiments use
the exported local file and need no HF dataset connection.

Every JSONL record has:

```json
{"id":"nq:dev:0","question":"Who wrote Pride and Prejudice?","answers":["Jane Austen"]}
```

NQ keeps its `answer` list; HotpotQA and 2Wiki wrap the answer string in a list.
TriviaQA takes the primary `answer.value` followed by `answer.aliases`, removes
exact duplicates in order and ignores blank candidates. For example, a value
`United States` and aliases `["USA", "United States", "U.S."]` become
`["United States", "USA", "U.S."]`. These are alternative accepted answers,
not concatenated answer text. Question/answer contents are not normalized here.

Source IDs are kept (`question_id` for TriviaQA, `id` for HotpotQA, `_id` for
2Wiki). NQ gets deterministic `nq:<split>:<source-row-index>` IDs. Limits do not
renumber IDs or shuffle rows. Duplicate IDs and missing benchmark labels fail.
Only ID/question/answers are exported from HF; original context, supporting
facts, evidence and search snippets are not treated as retrieved passages.

The `<output>.manifest.json` sidecar records the dataset/config or Parquet file,
requested/resolved revision, source split, limit, row counts, adapter/library
versions, output hash, and the downloaded Parquet hash for 2Wiki. These are HF
benchmark profiles; reproducing a paper's numbers also requires matching its
particular subset, corpus/retrieval artifacts, reader and inference settings.

Public API (importable from `rag_pipeline.data`):

```python
prepare_qa("nq", "artifacts/qa/nq-dev.jsonl", split="dev", revision="main", limit=100)
import_qa("paper.json.gz", "artifacts/qa/paper.jsonl", dataset="hotpotqa", split="dev")
for example in iter_qa("artifacts/qa/nq-dev.jsonl"):
    print(example["id"], example["question"], example["answers"])
validate_qa("retrieved.jsonl", require_ctxs=True, top_k=20)
```

The equivalent local import/validation CLI needs no HF/model dependencies:

```bash
python prepare_qa.py import --dataset hotpotqa --split dev --input paper.json.gz --output artifacts/qa/paper.jsonl
python prepare_qa.py validate --input artifacts/qa/paper.jsonl --require_ctxs --top_k 20
```

Local import accepts JSON arrays, `{"data": [...]}`, JSONL and gzip variants.
It normalizes `query`/`question`, `answer`/`answers` and `_id`/`id`, preserves
other fields and retrieved passage order/content, converts numeric string scores
to finite floats, and gives missing context IDs question-local IDs. Such IDs do
not identify corpus passages. Missing answers become `[]`, missing/null titles
become empty strings and missing scores become null. No passage splitting is
performed. Outputs/manifests and their `.part` paths must be new.

## Evaluate saved predictions

```bash
python evaluate.py \
  --input artifacts/answers/baseline.jsonl \
  --output_dir artifacts/evaluation/baseline
```

This standard-library-only command creates `predictions.jsonl`, `summary.json`
and a last-committed `manifest.json` in a new/empty directory. Predictions retain
the input data and add `exact_match` and `f1`. Summary is also printed as JSON.
Input provenance is checked and retained when a completed sidecar exists.

The `exit_squad` metric profile matches the adjacent EXIT reproduction code:
lowercase, remove ASCII `string.punctuation`, remove English articles `a/an/the`,
collapse whitespace; compute EM or whitespace-token multiset F1. Each metric
takes its maximum across the supplied answer strings. Per-example scores are
0–1; summary metrics are percentages over labeled questions only. `[]`/missing
answers give null scores; an all-unlabeled or empty evaluation gives null mean
QA scores. No answer extraction or model-based judging is applied. This profile
does not implement dataset-specific official yes/no rules, 2Wiki entity-alias
lookup, supporting-fact or joint metrics.

The importable API includes `normalize_answer`, `exact_match`, `token_f1`,
`score_answer`, `ResultSummary`, and `evaluate_predictions` under
`rag_pipeline.evaluation`. `evaluate_predictions` returns the summary dict.

Token summaries report count/sum/mean for `original_tokens`, `context_tokens`,
`prompt_tokens`, and `output_tokens`; missing fields stay null. Retention is
`sum(context_tokens) / sum(original_tokens)` on paired records only; reduction
is `1 - retention`. A zero denominator is null, and expansion beyond the
original token count is not clipped. Existing reader output works even though
it lacks `original_tokens`; no model is loaded to invent missing measurements.

Latency summaries report count/mean/population-standard-deviation. One sample
has std=0; no samples give null mean/std. Negative/nonfinite timings and invalid
token counts fail. With `runs`, the first run supplies prediction/tokens and all
runs supply latency; the top-level copy of the first run is never counted again.
Original row IDs/questions/answers and additional fields are retained.

## Run baseline and paper experiments

CPU setup for all components:

```bash
python -m pip install -e ".[retrieval,index,reader,qa]"
```

For a GPU FAISS environment follow the earlier GPU installation instructions and
omit `index` from this pip extra list. Already-prepared cached experiments need
only the reader extra, not FAISS, the encoder or the HF QA loader.

After preparing questions, retrieve once using `retrieve.py`. Then compare
methods on the same saved `ctxs` file:

```bash
python run_rag.py \
  --mode cached \
  --input artifacts/retrieval/2wiki-dev.jsonl \
  --output_dir runs/2wiki/baseline \
  --reader_model meta-llama/Llama-3.1-8B-Instruct \
  --reader_device cuda:0 --reader_dtype float16 \
  --top_k 20 --warmup_runs 1 --latency_repeats 3
```

For live retrieval, use a question/answers file and add index/corpus arguments:

```bash
python run_rag.py \
  --mode live --input artifacts/qa/2wiki-dev.jsonl \
  --output_dir runs/2wiki/live-baseline \
  --reader_model meta-llama/Llama-3.1-8B-Instruct \
  --reader_device cuda:0 --reader_dtype float16 \
  --index_dir artifacts/indexes/wiki-small-contriever \
  --passages artifacts/corpora/wiki-small.jsonl \
  --encoder_device cuda:0 --index_device cuda:0 \
  --top_k 20
```

Live uses newly retrieved passages even if the input also has `ctxs`. Cached
requires them and never silently falls back to retrieval. Both require enough
passages for Top-k; select a smaller explicit Top-k for a small smoke corpus.
Device/precision defaults are CPU/float32 for reader, encoder and index. Encoder
half precision uses `--encoder_dtype float16`; FAISS half storage uses
`--use_float16`; both need CUDA. Reader options include `--max_new_tokens`,
`--reader_revision`, `--prompt_template_file`, `--cache_dir`, and
`--local_files_only`. `--limit` selects the first N questions.

Each new/empty run directory contains scored `predictions.jsonl`, `summary.json`
and `manifest.json`. Each question has the first result at top level and all
measured results in `runs`, including the selected passages, original context,
actual reader context, prediction, tokens and timings. Quality/tokens summarize
the first run per question; latency summarizes N×R runs. Defaults are zero
warm-up runs and one measured run. Warm-up uses the first selected question and
is excluded from outputs and aggregate measurements. Each repeat reruns the
complete mode, including retrieval in live mode and the method when supplied.

| Timing field | Scope |
| --- | --- |
| `retrieval_time` | Query encoding, FAISS search and passage lookup; null in cached mode |
| `compression_time` | Method callback; exactly 0 for baseline |
| `reading_time` | Existing reader timer: QA/chat rendering, tokenize, transfer, generate, decode |
| `total_time` | Compression + reading; excludes retrieval, matching EXIT's boundary |
| `retrieval_inclusive_time` | Sum of all three stages in live mode; null in cached mode |

Retrieval/method timing synchronizes all visible CUDA devices before/after the
call, as in EXIT; the reader retains its own device synchronization. Model/index/
corpus load, context token counting, baseline context assembly and file I/O are
excluded. Stage sums are not whole-process wall-clock measurements. Manifests
record timing definitions, hardware/library versions, prompts, reader/retriever
provenance, method configuration and the verified HF/input metadata chain.

### Import in a paper repository

```python
from rag_pipeline.pipeline import RAGPipeline, run_experiment

def compress(question, documents):
    # Adapt the paper's own API here; return its actual reader context string.
    return paper_method(question, documents)

pipeline = RAGPipeline(
    reader=reader,
    compressor=compress,
    method_name="paper_method",
    method_config={"budget": 512},
)
summary = run_experiment(
    pipeline, "retrieved.jsonl", "runs/paper_method",
    mode="cached", top_k=20, warmup_runs=1, latency_repeats=3,
)
```

The callback receives `(question, list[Document])`, without gold answers. It
returns a string, including an empty string when appropriate. No subclass or
plugin registration is needed. Pass `compressor=None` for baseline, or supply
`retriever=...` and use live mode. For individual calls:

```python
result = pipeline.run(question, documents=documents, top_k=20)  # cached
result = pipeline.run(question, top_k=20)                       # live
```

All original/used context token counts use the reader tokenizer. Baseline
original/used counts are identical. The library does not infer a paper's method
settings/checkpoint identity; include them in `method_config`. The runnable
`examples/run_method_experiment.py` demonstrates the interface by keeping only
the first passage; replace that demo callback with the paper algorithm.

The completed manifest is the commit marker. By default, handled failures roll
back this run's artifacts and retry requires a new/empty directory. Pass
`resume=True` / `--resume` from the first invocation to keep a checkpoint after
each complete question, including all its latency repeats. See the workflow below.

## Full corpus: SQLite, persisted float32 shards, cached experiments

Use this route for Wikipedia rather than the small in-memory examples above.
No `sample` command or `--limit` is used. Passage boundaries, IDs, title/text,
encoder input formatting, inner-product scoring and reader prompts are unchanged.
The source DPR artifact already contains passages; SQLite does not split them.

```text
HTTP corpus (.tsv.gz)
  -> immutable passages.sqlite (row_idx, id, title, text)
  -> bounded (IDs, float32 vectors) pickle files
  -> native shard_00000.faiss, shard_00001.faiss, ...
  -> query/candidate SQLite workspace -> retrieved JSONL
  -> paper compressor -> reader -> EM/F1, tokens, latency
```

From the repository directory, install `.[retrieval,index,reader,qa]`, then:

```bash
python prepare_data.py download --output-dir artifacts/corpus --resume
python prepare_data.py build-store --input artifacts/corpus/psgs_w100.tsv.gz --output artifacts/passages.sqlite --resume

python generate_passage_embeddings.py --passages artifacts/passages.sqlite --output_dir artifacts/embeddings --model_name_or_path facebook/contriever-msmarco --device cuda:0 --dtype float32 --per_gpu_batch_size 32 --passages_per_file 100000

python build_index.py --embeddings_dir artifacts/embeddings --output_dir artifacts/index --layout sharded --passages artifacts/passages.sqlite --shard_size 100000 --device cpu --resume

python prepare_qa.py download --dataset nq --split dev --output artifacts/qa/nq-dev.jsonl
python retrieve.py --passages artifacts/passages.sqlite --index_dir artifacts/index --questions artifacts/qa/nq-dev.jsonl --output artifacts/retrieved/nq-dev.jsonl --encoder_device cuda:0 --encoder_dtype float32 --index_device cpu --batch_size 32 --top_k 20 --resume

python run_rag.py --mode cached --input artifacts/retrieved/nq-dev.jsonl --output_dir artifacts/runs/baseline-nq --reader_model YOUR_READER_CHECKPOINT --reader_device cuda:0 --reader_dtype float16 --top_k 20 --warmup_runs 1 --latency_repeats 3 --resume
```

The encoding command is a fresh run; add `--resume` when rerunning it after an
interruption. Encoding resume requires its manifest to already exist. The other
commands shown with `--resume` can start or continue their own jobs. Change the
explicit CUDA settings to CPU/float32 for a CPU-only run. FAISS CUDA needs a
GPU-enabled FAISS installation; the `index` extra installs CPU FAISS. Use
`--device cuda:0` when building shards or `--index_device cuda:0` during retrieval
to execute those phases on GPU. Shard snapshots on disk remain float32 CPU
`IndexFlatIP` and can be loaded on either device. `--use_float16` is rejected by
the sharded route; there is no shard precision selector.

Run the QA/retrieve/read commands separately for `triviaqa`, `hotpotqa` and
`2wiki`. Their existing HF adapters and revision metadata are retained, including
`xanhho/2WikiMultihopQA` for 2Wiki. Share the same completed store, embeddings,
index and retrieved contexts between paper methods. Pin a model revision with
`--revision` during encoding when available. QA manifests resolve HF revisions
to commits. These commands establish a complete execution path; using this
Wikipedia snapshot alone does not establish reproduction of a paper's exact
corpus/retrieval setup.

### Memory, disk and throughput

- The store builder streams and inserts batches, checks unique IDs in SQLite,
  and commits rows plus progress together. `row_idx` is contiguous, zero-based
  and stable. The original string ID, including leading zeroes, is preserved.
- The store is read-only after completion. Opening checks its identity, size and
  modification time rather than hashing the whole DB each query. Run
  `python prepare_data.py verify-store --input artifacts/passages.sqlite` for
  a full checksum, row-order and SQLite integrity check. After a byte-identical
  copy whose mtime changed, add `--refresh`. Do not modify a completed DB.
- Embedding generation holds one output buffer plus an inference batch. A
  default 100,000 x 768 float32 buffer is about 293 MiB. Pickle files keep the
  existing `(list[str], numpy.float32[N, dimension])` format for compatibility.
- Shard build loads one embedding file and one growing FAISS shard. GPU
  serialization additionally holds a CPU snapshot of that shard. No corpus-wide
  Python ID list is built: local FAISS labels map through the shard's global row
  offset into SQLite. The default shard vector payload is also about 293 MiB.
- File retrieval encodes queries once into a disk workspace. It loads one native
  shard, searches all query batches, merges global Top-k on disk, then releases
  that shard before loading the next. At export it fetches only the current
  batch's Top-k passage text. It never rebuilds native indexes during retrieval.
- `--memory_budget_mb` on encoding/build/retrieve checks an estimate of working
  vector/query buffers. Reduce `--passages_per_file`, `--shard_size` or query
  `--batch_size` as appropriate. This is not an OS memory cap: models, Python
  objects, SQLite caches (64 MiB per store/workspace connection), GPU scratch and
  allocator overhead require additional headroom. Known remaining vector bytes
  are checked against free disk before embedding/index work.
- Keep disk space for the compressed corpus, SQLite DB and ID index, embeddings,
  native index shards, query/candidate workspace, and predictions. Float32 vector
  payload alone is `4 * N * dimension` bytes **per copy**: embeddings and native
  indexes each take that amount. Filesystem/ID metadata and SQLite rollback
  journals need extra space; estimates are lower bounds, not total disk sizing.
- This remains exact Flat search: work is proportional to corpus size times
  query count. Sharding solves active index memory, not the total search cost.
  Cached retrieval is the intended route for repeated compression experiments.
  Equal-score passages can have a different tie order from a monolithic FAISS
  search; CPU/GPU floating-point execution can also differ slightly.
  Finite `retriever.retrieve([...])` is supported with shards but returns a list
  and may scan shards repeatedly across query batches; use `retrieve_to_file`
  for a full benchmark. Live reader runs are valid but substantially less efficient.

### Checkpoints and measurement

One writer per artifact/workspace is supported. All stages validate source and
configuration identity before resuming; finished manifests are the commit markers.

| Stage | Committed progress reused on resume |
| --- | --- |
| Download | `.part` bytes plus strong ETag or Last-Modified, using Range/If-Range; an ignored range or changed object restarts from zero |
| Store | Completed insert batches in `passages.sqlite.part`; source gzip must replay to the row checkpoint |
| Encoding | Completed pickle files; SQLite starts at the next row without replay; batch/device may change with dtype/settings held fixed |
| Index | Completed, checksum-verified native shards; uncommitted shard work is rebuilt; CPU/GPU may change |
| Retrieval | Encoded query batches and whole-shard candidate transactions in `<output>.work/workspace.sqlite` |
| Reader | Complete questions in `predictions.jsonl.part` plus durable byte offset and prefix hash in `checkpoint.json` |

Retrieval resume requires the same input/index/encoder/runtime, query batch size,
Top-k, device and output path. An interrupted shard's candidate updates roll back
together. A crash during final export can re-export from the workspace without
searching shards again. Keep the workspace until completion; afterward remove
it explicitly when no longer needed. Corrupt committed files are rejected, not
silently recomputed. Download servers without validators restart from zero.

Reader resume validates the input, reader/retriever/method metadata, settings and
runtime; warm-up runs on the first remaining question in each resumed session
and is excluded from latency. A partially completed question, its repeats and
any trailing uncommitted JSONL bytes are redone. Committed questions are skipped;
the summary is reconstructed from them. Final predictions, summary and manifest
retain the existing schema. Keep a paper checkpoint/version in `method_config`
because Python callback code is not automatically fingerprinted.

File retrieval reports **job phase wall time** for query encoding, shard loading/
search/merging, and final materialization. Model loading and final checkpoint
commits are excluded; query-encoding timing excludes workspace inserts. It does
not label an amortized number as query latency. Cached reader runs keep
`retrieval_time=null` and measure compression
and reading as before. Token counts still use the reader tokenizer, quality uses
the first measured repeat, and latency uses all measured repeats.

Importing from another paper repository stays simple:

```python
from rag_pipeline.pipeline import RAGPipeline, run_experiment

summary = run_experiment(
    RAGPipeline(reader, compressor=paper_compress,
                method_name="paper", method_config={"checkpoint": "...", "budget": 512}),
    "shared/retrieved/nq-dev.jsonl", "runs/paper-nq",
    top_k=20, warmup_runs=1, latency_repeats=3, resume=True,
)
```

Implementation lives in `data/store.py`, `data/download_resume.py`,
`retrieval/shards.py`, `retrieval/workspace.py` and `experiment_resume.py`.
The small legacy Flat APIs and existing scripts remain available.

## Tests

Install the package first, then run:

```bash
python -m unittest discover -s tests -v
```

Tests use small fixtures, temporary directories, and a local HTTP server. They
cover format handling, gzip corruption, ID preservation/duplicates, streaming
limits, failed downloads/retries, cache changes, subset manifests, the CLI, and
imports from an unrelated working directory. Pytest is not required.

Without the extra, encoder tests are skipped and the corpus/isolation tests run.
With the extra, the same command also exercises a real tiny BERT and a tokenizer
created in a temporary directory, plus fixed pooling tensors. It verifies masked
pooling, precision, batching, padding invariance, streaming order, preprocessing,
local checkpoint round-trips, revisions and model limits. No tests download
Wikipedia or pretrained model weights. CUDA and the full MSMARCO checkpoint need
the separate Colab smoke test described above. Embedding storage tests also use
deterministic NumPy encoders, interrupt payload/manifest writes at different
points, verify resume and corruption checks, and run the generation CLI with a
tiny local checkpoint from another working directory.

With `.[index]` alone, the corpus, NumPy embedding persistence and FAISS tests
run without the model stack; model-dependent tests are skipped. Install both
extras to run the CPU suite. GPU control-flow tests use explicitly simulated
GPU objects with real CPU FAISS, covering cloning options, resource lifetime,
FP16 rounding/history, failures and CPU disk compatibility. They do not validate
CUDA kernels or GPU performance. The separate real-GPU test is skipped unless
a GPU-enabled FAISS build and device are available; run the smoke script above
on Colab to validate the actual GPU environment. No pretrained model is needed
for any index test.

Retrieval tests compare IDs/scores/content with NumPy, test corpus provenance,
embedding limits, batching, error cleanup and JSONL output, and run the complete
encode/build/reload/retrieve CLI with a local tiny BERT. When the neighboring
EXIT-RAG checkout exists, its actual `get_documents` function also reads the
exported output without loading EXIT's model dependencies.

Reader tests compare formatting with the actual neighboring EXIT prompt, check
custom templates, input validation and optional imports, then use a local tiny
GPT-2/chat tokenizer to verify greedy generation, EOS/EOT stopping, token counts,
single special-token insertion, context limits and timing boundaries. CLI tests
cover Top-k, ground-truth separation, manifests, interrupted commits and running
from another project directory. CUDA routing tests are simulated; actual reader
CUDA generation is a separate conditional test and is skipped without CUDA.
No reader test downloads model weights or requires a large LLM.

Evaluation tests compare against EXIT's actual pure scoring functions. QA tests
mock the Hub and use real local Parquet files, check all four adapters, pinned
revision and direct xanhho 2Wiki routing. Pipeline tests cover cached/live,
method callbacks, warm-up/repeats, statistics, provenance, failed commits and
real tiny encoder/index/reader CLIs launched from another directory. These tests
need no benchmark/model network downloads; external HF download smoke checks
are separate from the offline unit suite.

Full-corpus tests cover SQLite batch recovery and immutable identity, encoding
seek/resume, native shard checkpoints, exact global Top-k, shard-first workspace
transactions, HTTP Range/If-Range, reader byte-offset checkpoints, and a real tiny
encoder/sharded-index/reader CLI round trip. Sharded CUDA control flow is tested
with a mock backend; actual CUDA performance still requires a GPU environment.
For an additional native/Python RSS regression, install `psutil`: the suite then
runs isolated 10,000- and 200,000-passage model-free probes with fixed buffer/shard
sizes. Run one manually with `python -m tests.memory_probe --count 200000`.
Synthetic scaling and tiny models do not validate a full Wikipedia download,
full-model throughput or paper-level metric reproduction.
