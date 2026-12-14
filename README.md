# RAG-Pipeline

```mermaid
flowchart TD
    subgraph PREPARE["Phase 1: Prepare"]
        DOWNLOAD["Download corpus"] --> CORPUS["Corpus"]
        CORPUS --> STORE["Ghi passage vào SQLite"]
        STORE --> SQLITE[("SQLite passage store")]
        SQLITE --> EMBED["Chạy embedding cho passage"]
        EMBED --> VECTORS["Passage embeddings"]
        VECTORS --> BUILD["Dựng FAISS GPU index theo shard"]
        BUILD --> INDEX["FAISS index"]
    end

    subgraph FULL["Phase 2: Full Pipeline"]
        BENCHMARK["Chuẩn bị benchmark QA"] --> DATA["Câu hỏi + đáp án chuẩn"]
        DATA -->|Câu hỏi| MODE{"Chế độ chạy"}
        MODE -->|cached| RETRIEVAL["Retrieval theo batch: encode câu hỏi, tìm Top-k passage"]
        RETRIEVAL --> CONTEXT["Lưu contexts vào JSONL, nhả retriever"]
        CONTEXT --> QA["Load reader và thực hiện QA"]
        MODE -->|live| LIVE["Load reader; mỗi câu hỏi: retrieval Top-k rồi QA"]
        QA --> EVAL["Đánh giá EM / F1"]
        LIVE --> EVAL
        DATA -->|Đáp án chuẩn| EVAL
        EVAL --> RESULTS["Lưu predictions, summary, manifest và checkpoint"]
    end

    INDEX --> RETRIEVAL
    SQLITE -->|Lấy nội dung passage| RETRIEVAL
    INDEX --> LIVE
    SQLITE -->|Lấy nội dung passage| LIVE
```

## Phase 1: Prepare

Chạy từ thư mục `RAG-Pipeline` trong môi trường Colab/Linux có CUDA. Ví dụ lưu vào `artifacts/`; trên Colab có thể thay bằng đường dẫn artifacts trên Drive như notebook.

```bash
python -m pip install -e ".[retrieval,index-gpu]"
```

### 1. Download corpus

Tải Wikipedia dạng nén, không cần giải nén. **Đầu ra:** `artifacts/corpus/psgs_w100.tsv.gz` và `artifacts/corpus/manifest.json`.

```bash
python prepare_data.py download --output-dir artifacts/corpus --resume
```

### 2. Ghi corpus vào SQLite

Lưu ID, title và text của từng passage. **Đầu ra:** `artifacts/passages.sqlite` và `artifacts/passages.sqlite.manifest.json`.

```bash
python prepare_data.py build-store --input artifacts/corpus/psgs_w100.tsv.gz --output artifacts/passages.sqlite --resume
```

Trong `notebooks/prepare_colab.ipynb`, mục 5 dùng lại store hoàn tất qua kiểm tra nhanh, không chạy lại build hoặc quét corpus. Sau khi mount Drive và cài môi trường, có thể chạy riêng mục embed, index hoặc tìm kiếm; mỗi cell tự đọc metadata cần thiết.

`SQLitePassageStore` mặc định kiểm tra trạng thái hoàn tất, dung lượng file và metadata bên trong SQLite. Mtime thay đổi khi mount lại Drive được chấp nhận, không tự sửa manifest hoặc kích hoạt quét toàn bộ. Kiểm tra nhanh không phát hiện mọi thay đổi nội dung cùng dung lượng. Có thể bật kiểm tra timestamp cũ bằng `strict_mtime=True`, hoặc chủ động kiểm tra đầy đủ bằng lệnh sau (cell kiểm tra toàn bộ trong notebook mặc định tắt):

```bash
python prepare_data.py verify-store --input artifacts/passages.sqlite --refresh
```

### 3. Chạy embedding

Encode toàn bộ passage bằng Contriever-MSMARCO; giữ dtype nạp của model và lưu vector FP32, tối đa 100.000 passage/file. **Đầu ra:** `artifacts/embeddings/passages_00000.pkl`, `passages_00001.pkl`, … và `artifacts/embeddings/manifest.json`.

Embedding dùng batch mặc định 128, thử cache trước rồi mới tải; không nhận dtype, revision hoặc cache directory riêng. Pooling dùng dtype đầu ra model; tokenizer giữ padding/truncation side đã nạp. Khi dùng API, bên gọi đặt `model.eval()`, truyền `doc_encoder=model` nếu dùng chung encoder và truyền `batch_size` khi encode. Dùng thư mục embeddings/index mới cho cấu hình này; không trộn với artifacts cũ.

```bash
python generate_passage_embeddings.py --passages artifacts/passages.sqlite --output_dir artifacts/embeddings --model_name_or_path facebook/contriever-msmarco --device cuda:0 --per_gpu_batch_size 128 --passage_maxlength 512 --passages_per_file 100000
```

Khi chạy tiếp sau gián đoạn, thêm `--resume` nếu đã có `artifacts/embeddings/manifest.json`.

Trên Linux/CUDA, dùng `torchrun` để chia embedding cho nhiều GPU. Ví dụ hai GPU, batch 128 mỗi rank:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=2 generate_passage_embeddings.py --passages artifacts/passages.sqlite --output_dir artifacts/embeddings-distributed --model_name_or_path facebook/contriever-msmarco --per_gpu_batch_size 128 --passage_maxlength 512 --passages_per_file 100000
```

Mỗi rank nạp một bản encoder lên GPU ứng với `LOCAL_RANK`; bỏ `--device` hoặc dùng `--device cuda`, không cố định mọi rank vào `cuda:0`. Rank 0 đọc từng nhóm tối đa `batch_size × world_size` passages, các rank chia/gather theo thứ tự đầu vào, và chỉ rank 0 ghi file/manifest. Nhóm cuối có thể không chia đều hoặc có rank rỗng. File vẫn chứa `(ids, embeddings)` FP32. Resume distributed yêu cầu cùng batch mỗi rank và số rank; các giá trị này được ghi trong manifest/session. CLI tự khởi tạo và hủy nhóm NCCL do nó sở hữu; chương trình dùng API có thể tự khởi tạo nhóm rồi gọi `embed_passages()` trên mọi rank với cùng cấu hình. Reader và CLI retrieval không được chuyển thành luồng distributed.

### 4. Dựng FAISS index

Dựng exact `IndexFlatIP` trên GPU, tối đa 100.000 vector/shard; lưu shard dạng CPU float32. **Đầu ra:** `artifacts/index/shard_00000.faiss`, `shard_00001.faiss`, … và `artifacts/index/manifest.json`.

```bash
python build_index.py --embeddings_dir artifacts/embeddings --output_dir artifacts/index --layout sharded --passages artifacts/passages.sqlite --device cuda:0 --shard_size 100000 --indexing_batch_size 100000 --resume
```

CLI mặc định dùng `--layout flat --device cpu --n_subquantizers 0`: một `IndexFlatIP`. Nhánh sharded và notebook vẫn giữ Flat IP như ví dụ trên.

Để dùng **PQ một khối**, chọn `--layout flat --n_subquantizers M --n_bits 8`; `M` phải chia hết số chiều embedding. Ví dụ API dưới đây dùng giá trị `M` do bạn chọn cho thí nghiệm:

```python
from rag_pipeline.retrieval import build_index

index = build_index(
    "artifacts/embeddings", "artifacts/index-pq",
    n_subquantizers=M, n_bits=8, device="cuda:0",  # hoặc device="cpu"
)
```

PQ train codebook trên CPU bằng batch không rỗng đầu tiên như helper EXIT; batch add mặc định vẫn 100.000 và có thể nhỏ hơn nếu kết thúc file embeddings. Không tự gom thêm batch để train. Batch đầu cần đủ dữ liệu (ít nhất `2**n_bits` vector; chất lượng codebook cần được đánh giá riêng). CPU dùng `IndexPQ`; GPU dùng `GpuIndexIVFPQ` một cụm có tâm bằng 0, giữ codebook và quét toàn bộ mã PQ. Đây là [cách mô phỏng PQ trên GPU](https://github.com/facebookresearch/faiss/wiki/Python-C---code-snippets#simulating-an-indexpq-on-gpu-with-a-1-centroid-ivfpq), không chia shard và không train IVF. GPU yêu cầu `n_bits=8`, FAISS GPU và cấu hình subquantizer/bộ nhớ được backend hỗ trợ; không tự fallback hay thay tham số.

Với PQ GPU, `--use_float16` dùng bảng tra cứu FP16, không phải lưu vector FP16; mặc định tắt, không tự bật khi thiếu shared memory. Với Flat GPU, ý nghĩa lưu vector FP16 giữ nguyên. PQ không hỗ trợ sharded hoặc build resume. Đầu ra PQ vẫn là `index.faiss` (`IndexPQ` CPU), `index_meta.faiss` và manifest; có thể nạp trên CPU/GPU mà không train lại hoặc truyền lại `M`. GPU save/load chuyển trực tiếp codebook/mã nén và giữ thứ tự ID, không giải nén rồi nén lại. Metadata ghi cấu hình PQ và backend/precision đã dùng; kết quả CPU/GPU có thể khác do sai số hoặc thứ tự đồng điểm.

PQ giảm dung lượng mã vector nhưng vẫn cần RAM/VRAM cho codebook, mapping, vùng làm việc và các bản tạm khi lưu/nạp. Nhánh một index hiện vẫn nạp nội dung passage vào RAM. Dùng thư mục index và contexts riêng để không trộn với kết quả retrieval cũ; các compressor trong cùng phép so sánh cần dùng chung contexts.

Notebook còn lưu `environment.json` và `constraints-colab.txt` ở thư mục artifacts để khôi phục môi trường khi resume. Các file đầu ra ở trên là file hoàn tất; khi đang chạy có thể có thêm file tạm/checkpoint.

## Phase 2: Full Pipeline

Dùng SQLite và index từ Phase 1. Ví dụ giống `notebooks/run_rag_colab.ipynb`: NQ dev 100 câu, Top-20, reader Llama-3.1-8B-Instruct float16 trên GPU. Reader cần quyền truy cập model và `HF_TOKEN` trong môi trường chạy; notebook lấy token từ Colab secret.

```bash
python -m pip install -e ".[retrieval,index-gpu,reader,qa]"
```

### 1. Chuẩn bị benchmark QA

Tải và chuẩn hóa câu hỏi, đáp án chuẩn. **Đầu ra:** `artifacts/qa/nq-dev-100.jsonl` và `artifacts/qa/nq-dev-100.jsonl.manifest.json`.

```bash
python prepare_qa.py download --dataset nq --split dev --limit 100 --output artifacts/qa/nq-dev-100.jsonl
```

Có thể đổi dataset thành `triviaqa`, `hotpotqa`, `2wiki`; bỏ `--limit 100` để lấy toàn bộ split và đổi tên output tương ứng. Nếu QA đã có, kiểm tra thay vì tải lại:

```bash
python prepare_qa.py validate --input artifacts/qa/nq-dev-100.jsonl
```

### 2. Retrieval — chế độ cached

Encode câu hỏi, tìm Top-20 passage và lưu contexts theo batch. **Đầu ra:** `artifacts/retrieved/nq-dev-100-top20.jsonl` (câu hỏi, đáp án chuẩn, `ctxs`) và file `.jsonl.manifest.json` cùng tên. Workspace resume: `artifacts/retrieved/nq-dev-100-top20.jsonl.work/workspace.sqlite`.

```bash
python retrieve.py --passages artifacts/passages.sqlite --index_dir artifacts/index --questions artifacts/qa/nq-dev-100.jsonl --output artifacts/retrieved/nq-dev-100-top20.jsonl --top_k 20 --batch_size 128 --encoder_device cuda:0 --index_device cuda:0 --resume
```

### 3. Thực hiện QA và đánh giá

Reader dùng cách nạp và sinh của EXIT: bỏ `--reader_device` để dùng `device_map="auto"`, hoặc chỉ định `cpu`/`cuda:0`. GPU/auto dùng FP16; CPU không ghi đè dtype khi nạp model. Không còn đối số `dtype`/`--reader_dtype` cho reader. Cấu hình sinh của model được giữ, với `do_sample=False`, `max_new_tokens` và EOS/PAD từ tokenizer được truyền vào mỗi lần sinh. Dùng thư mục kết quả mới cho các thí nghiệm đã chạy bằng cấu hình reader cũ.

Reader sinh câu trả lời; runner tự tính EM/F1, số token và thời gian. Với **cached**, đọc contexts từ bước 2:

```bash
python run_rag.py --mode cached --input artifacts/retrieved/nq-dev-100-top20.jsonl --output_dir artifacts/runs/nq-dev-100/llama31-8b/cached --reader_model meta-llama/Llama-3.1-8B-Instruct --reader_device cuda:0 --max_new_tokens 100 --top_k 20 --warmup_runs 0 --latency_repeats 1 --resume
```

Hoặc chọn **live**: sau bước 1, chạy lệnh dưới để retrieval rồi QA cho từng câu hỏi. Full index được quét lại cho từng câu; không tạo file contexts riêng.

```bash
python run_rag.py --mode live --input artifacts/qa/nq-dev-100.jsonl --output_dir artifacts/runs/nq-dev-100/llama31-8b/live --reader_model meta-llama/Llama-3.1-8B-Instruct --reader_device cuda:0 --max_new_tokens 100 --top_k 20 --warmup_runs 0 --latency_repeats 1 --index_dir artifacts/index --passages artifacts/passages.sqlite --encoder_device cuda:0 --index_device cuda:0 --resume
```

**Đầu ra** trong `artifacts/runs/nq-dev-100/llama31-8b/cached/` hoặc `live/`:

- `predictions.jsonl`: câu trả lời và số đo từng câu hỏi.
- `summary.json`: EM/F1, thống kê token và thời gian.
- `manifest.json`: metadata, cấu hình và nguồn dữ liệu của lần chạy.
- `checkpoint.json`: tiến độ để resume sau mỗi câu hỏi.

Giữ nguyên input, output và cấu hình khi resume; đổi thư mục kết quả nếu thay reader hoặc Top-k. Notebook còn lưu `environment.json` và `constraints.txt` trong `artifacts/runs/nq-dev-100/llama31-8b/`.

### 4. Cấu trúc các file đầu ra

Các file nằm trong thư mục `--output_dir`. Mô tả dưới đây áp dụng cho runner của RAG-Pipeline; `checkpoint.json` được tạo khi bật `--resume`.

#### `predictions.jsonl` — kết quả từng câu hỏi

Mỗi dòng là một object JSON cho một câu hỏi, gồm:

| Trường | Nội dung |
|---|---|
| `id`, `question`, `answers` | ID, câu hỏi và danh sách đáp án chuẩn từ benchmark. |
| `ctxs` | Danh sách Top-k passage; mỗi phần tử có `id`, `title`, `text`, `score`. |
| `original_context`, `context` | Context ghép từ Top-k passage và context sau compressor; hai chuỗi giống nhau khi không dùng compressor. |
| `prediction` | Câu trả lời reader sinh ra. |
| `exact_match`, `f1` | Điểm từng câu trong khoảng 0–1; `null` nếu không có đáp án chuẩn để chấm. |
| `original_tokens`, `context_tokens`, `prompt_tokens`, `output_tokens` | Số token của context gốc, context sau xử lý, prompt và câu trả lời, tính bằng tokenizer của reader. |
| `retrieval_time`, `compression_time`, `reading_time` | Thời gian từng bước, đơn vị giây; cached có `retrieval_time=null`, không dùng compressor có `compression_time=0`. |
| `total_time`, `retrieval_inclusive_time` | Tổng compression + reader; tổng có thêm retrieval trong live, `null` trong cached đối với `retrieval_inclusive_time`. |
| `runs` | Danh sách kết quả của các lượt đo cho câu hỏi đó, số phần tử bằng `latency_repeats`; mỗi lượt chứa context, prediction, token và thời gian. |

Các trường bổ sung từ input được giữ lại nếu không trùng trường do runner tạo. Khi đo lặp, prediction, token và điểm chất lượng lấy từ lượt đầu tiên.

#### `summary.json` — báo cáo tổng hợp

Một object JSON tổng hợp toàn bộ các câu hỏi đã chạy:

| Trường | Nội dung |
|---|---|
| `dataset`, `split`, `source`, `metric_profile` | Dataset, split, metadata nguồn và quy ước chấm điểm. |
| `examples`, `scored_examples`, `unscored_examples` | Số câu đã chạy, số câu có và không có đáp án chuẩn để chấm. |
| `metrics_percent` | Gồm `exact_match` và `f1`, tính theo phần trăm 0–100; `null` nếu không có câu được chấm. |
| `tokens` | Mỗi loại `original_tokens`, `context_tokens`, `prompt_tokens`, `output_tokens` có `count`, `sum`, `mean`. Có thêm `paired_examples`, `retained_fraction`, `reduction_fraction` để thống kê tỷ lệ giữ/giảm context token. |
| `latency_seconds` | Mỗi loại thời gian như `reading_time`, `total_time` có `count`, `mean`, `std`; tổng hợp mọi lượt đo, loại warm-up. |
| `method` | Tên phương pháp `name` và cấu hình `config`. |
| `config` | `mode`, `top_k`, `warmup_runs`, `latency_repeats`, `limit` của lần chạy. |

#### `manifest.json` — thông tin xác minh lần chạy

Một object JSON mô tả dữ liệu, pipeline và môi trường tạo ra kết quả:

| Trường | Nội dung |
|---|---|
| `kind`, `format_version`, `complete` | Loại artifact (`rag_experiment`), phiên bản định dạng và trạng thái hoàn tất. |
| `dataset`, `split`, `metric_profile`, `source` | Thông tin benchmark và quy ước đánh giá. |
| `input` | Đường dẫn `path`, dung lượng `size_bytes` và checksum `sha256` của file input. |
| `pipeline` | Metadata `reader`, `retriever` và `method`; retriever là `null` khi chạy cached. |
| `config`, `measurement` | Cấu hình thí nghiệm và quy tắc đo token/thời gian. |
| `files` | Metadata của `predictions.jsonl` và `summary.json`; mỗi file có `size_bytes`, `sha256` để kiểm tra tính toàn vẹn. |
| `runtime`, `hardware`, `created_at_utc` | Phiên bản Python/thư viện, CUDA/GPU và thời điểm tạo manifest. |
| `fingerprint`, `sessions` | Có khi bật resume: cấu hình dùng để xác minh tương thích và lịch sử các phiên chạy. |

#### `checkpoint.json` — tiến độ chạy tiếp

Một object JSON được cập nhật sau khi hoàn tất mỗi câu hỏi và toàn bộ các lượt đo của câu đó:

| Trường | Nội dung |
|---|---|
| `fingerprint` | Thông tin input, nguồn, pipeline, cấu hình và runtime để kiểm tra lần chạy lại có tương thích không. |
| `questions` | Số câu hỏi đã hoàn tất và commit. |
| `output_bytes` | Số byte đã commit trong file predictions. |
| `prefix_sha256` | Checksum phần predictions đã commit, dùng phát hiện dữ liệu thay đổi hoặc hỏng. |
| `complete` | `false` khi đang chạy; `true` khi hoàn tất. |
| `sessions` | Danh sách phiên chạy; mỗi phần tử có `started_at_utc` và `start_question` (số câu đã hoàn tất khi bắt đầu phiên). |

Khi đang chạy với resume, predictions được ghi vào `predictions.jsonl.part`; sau khi hoàn tất mới đổi thành `predictions.jsonl`. Khi chạy tiếp, runner giữ phần đã commit, bỏ phần ghi dở và xử lý các câu còn lại.

## Dùng pipeline từ repo khác

RAG-Pipeline được cài như thư viện Python. Repo đích giữ code phương pháp của mình và kết nối qua dữ liệu hoặc API. Hiện `run_rag.py` và `run_rag_colab.ipynb` chạy baseline với `compressor=None`; chúng chưa tự gọi phương pháp từ repo bên ngoài.

### 1. Luồng tích hợp hiện tại

```mermaid
flowchart TD
    PREPARE["RAG-Pipeline: corpus → SQLite → embeddings → index"]
    PREPARE --> RETRIEVE["Benchmark QA → retrieval cached"]
    RETRIEVE --> DATA["JSONL: question, answers, ctxs"]
    DATA --> EXISTING["Cách A: runner sẵn có của repo đích"]
    DATA --> ADAPTER["Cách B: adapter gọi phương pháp của repo đích"]
    ADAPTER --> CONTEXT["Context sau xử lý"]
    CONTEXT --> READER["Reader của RAG-Pipeline"]
    READER --> EVAL["Runner: đánh giá, đo thời gian, lưu checkpoint"]
```

Nếu giữ nguyên corpus và retriever, nhiều repo có thể dùng chung artifacts Phase 1 và file retrieval Phase 2. Chỉ chạy lại phần phương pháp, reader và đánh giá cho mỗi thí nghiệm. Đổi corpus hoặc cấu hình encoder thì cần tạo lại embeddings/index tương ứng.

File JSONL dùng để chuyển dữ liệu chứa mỗi câu hỏi trên một dòng:

```json
{"id":"q1","question":"Who wrote Pride and Prejudice?","answers":["Jane Austen"],"ctxs":[{"id":"42","title":"Pride and Prejudice","text":"Pride and Prejudice is a novel by Jane Austen.","score":12.3}]}
```

Ví dụ trên chỉ có một passage; khi chạy `top_k=20`, mỗi câu phải có ít nhất 20 phần tử trong `ctxs`. Đáp án chuẩn dùng để chấm điểm; callback compressor chỉ nhận câu hỏi và passages. Repo đích đọc file JSONL này; `workspace.sqlite` được retrieval dùng để resume.

### 2. Cách A — dùng runner có sẵn của repo đích

Dùng cách này khi repo đích đã có đầy đủ compression, reader và đánh giá. Với EXIT-RAG hiện tại, `reproduce.py` đọc trực tiếp JSONL có `ctxs` nên có thể nối bằng file.

Giả sử `EXIT-RAG/` và `RAG-Pipeline/` nằm cạnh nhau, đã cài dependencies và có quyền truy cập model. Chạy từ thư mục `EXIT-RAG`:

```bash
python reproduce.py --input ../RAG-Pipeline/artifacts/retrieved/nq-dev-100-top20.jsonl --output results/exit-nq-top20.jsonl --dataset nq --top-k 20 --device cuda:0
```

**Đầu ra:** `results/exit-nq-top20.jsonl` và `results/exit-nq-top20.summary.json`, theo định dạng của EXIT-RAG. Có thể thêm `--validate-only` để kiểm tra input trước khi chạy model. Cách này dùng cơ chế đo và lưu kết quả của runner đích.

### 3. Cách B — dùng runner của RAG-Pipeline

Dùng cách này để so sánh các phương pháp qua cùng reader, EM/F1, số token, cách đo thời gian và checkpoint. Repo đích cung cấp callback:

```python
def compress(question: str, documents: list[Document]) -> str:
    ...
```

`Document` của RAG-Pipeline có `id`, `title`, `text`, `score`. Adapter chuyển các passage này sang kiểu dữ liệu mà phương pháp cần, gọi phương pháp và trả về chuỗi context cho reader.

Ví dụ với EXIT-RAG: chạy từ thư mục `EXIT-RAG`, cài thêm thư viện dùng cho cached QA (dependencies của EXIT vẫn cần được cài):

```bash
python -m pip install -e "../RAG-Pipeline[reader]"
```

Tạo `extensions/rag_adapter/run_experiment.py` trong repo đích với nội dung sau:

```python
from pathlib import Path

from compressors import EXITCompressor, SearchResult
from rag_pipeline.pipeline import RAGPipeline, run_experiment
from rag_pipeline.reader import TransformersReader

shared = Path("../RAG-Pipeline/artifacts").resolve()
config = {
    "base_model": "google/gemma-2b-it",
    "checkpoint": "doubleyyh/exit-gemma-2b",
    "threshold": 0.5,
    "batch_size": 8,
    "load_in_4bit": True,
}
exit_compressor = EXITCompressor(**config, device="cuda:0")

def compress(question, documents):
    sources = [
        SearchResult(
            evi_id=i, docid=i, title=d.title, text=d.text, score=d.score,
        )
        for i, d in enumerate(documents)
    ]
    return exit_compressor.compress_with_details(question, sources).text

reader = TransformersReader(
    "meta-llama/Llama-3.1-8B-Instruct",
    device="cuda:0", max_new_tokens=100,
)
pipeline = RAGPipeline(
    reader, compressor=compress, method_name="exit",
    method_config={**config, "adapter_version": "v1"},
)
summary = run_experiment(
    pipeline, shared / "retrieved/nq-dev-100-top20.jsonl",
    "results/exit-rag-pipeline", mode="cached", top_k=20,
    warmup_runs=0, latency_repeats=1, resume=True,
)
print(summary["metrics_percent"])
```

Chạy từ gốc repo đích:

```bash
python -m extensions.rag_adapter.run_experiment
```

**Đầu ra:** `results/exit-rag-pipeline/` chứa `predictions.jsonl`, `summary.json`, `manifest.json`, `checkpoint.json`. Callback trên trả về context; các chi tiết riêng như điểm từng câu của EXIT chưa được runner tự lưu. Để chạy baseline so sánh, dùng `compressor=None`, tên method và thư mục kết quả riêng.

Với repo khác, thay import, khởi tạo model và thân hàm `compress`; giữ cách gọi `RAGPipeline`/`run_experiment`. Có thể xem thêm `examples/run_method_experiment.py`: đây là demo chỉ giữ passage đầu tiên để minh họa API.

### 4. Khi cần thay thành phần khác

| Thành phần | Cách kết nối với RAGPipeline |
|---|---|
| Compressor | Callback `(question, documents) -> str` như ví dụ trên. |
| Reader riêng | Object có `metadata`, `tokenizer.encode()` và `generate_answer(question, context)` trả dict gồm `answer`, `context_tokens`, `prompt_tokens`, `output_tokens`, `reading_time`. |
| Retriever riêng | Object có `metadata` và `retrieve(questions, top_k)` trả danh sách các danh sách `Document`; truyền qua `retriever=...`, dùng `mode="live"` và input QA. |
| Dữ liệu riêng | Chuẩn hóa về JSONL với `question`, `answers`; cached thêm `ctxs`. Có thể dùng `prepare_qa.py import` để tạo file và manifest. |

Để dùng live với index của pipeline, tạo `DenseRetriever.from_index(...)` như notebook, truyền vào `RAGPipeline` và dùng file `qa/*.jsonl` làm input. Cached cho phép tái sử dụng cùng contexts khi thay phương pháp.

Khi resume, giữ nguyên dữ liệu và cấu hình. Ghi revision/checkpoint của model phương pháp và phiên bản adapter trong `method_config`, đổi thư mục kết quả khi thay đổi: runner không tự fingerprint mã Python của callback. Thời gian cached gồm compression và reader; retrieval được đo riêng ở bước tạo contexts.
