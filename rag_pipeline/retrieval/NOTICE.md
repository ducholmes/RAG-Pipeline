# Third-party sources

`contriever.py`, `encoder.py`, and `index.py` are adapted from Facebook Research Contriever,
as also included in the adjacent EXIT-RAG checkout:

- https://github.com/facebookresearch/contriever/blob/main/src/contriever.py
- https://github.com/facebookresearch/contriever/blob/main/src/beir_utils.py
- https://github.com/facebookresearch/contriever/blob/main/src/index.py
- EXIT-RAG/compressors/baselines/recomp_extr/contriever.py
- EXIT-RAG/utils/src/beir_utils.py
- EXIT-RAG/utils/src/index.py

Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
The source is licensed under Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0). See the bundled `LICENSE-contriever.txt` or
https://creativecommons.org/licenses/by-nc/4.0/legalcode . It is provided without
warranties under the terms of that license.

Modifications retain the inference algorithm and main API names, replace
fixed CUDA/distributed/BEIR dependencies with standalone CPU/CUDA execution,
accumulate pooling in float32, add streaming and Document inputs, validate
configuration, and expose metadata. Training checkpoints and XLM are omitted.
The Indexer retains Flat inner-product search and the mapping pickle format;
PQ is omitted. Added checks cover input/state consistency, Top-k overflow,
staged artifact commits, hashes/provenance, and verification before loading.
Single-GPU support adds explicit device/half-storage selection, retained FAISS
GPU resources, CPU snapshots for disk serialization, and persistent precision
history. It does not add PQ, multi-GPU support, or a CPU fallback for GPU errors.

`normalize_text.py` is retained verbatim from EXIT-RAG/utils/src/normalize_text.py,
also present in Contriever. It is adapted from ChemDataExtractor,
https://github.com/mcs07/ChemDataExtractor, copyright 2016 Matt Swain, under MIT.
Its complete MIT copyright and permission notice is retained in that file.
