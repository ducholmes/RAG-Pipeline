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

Encode toàn bộ passage bằng Contriever-MSMARCO, float32; tối đa 100.000 passage/file. **Đầu ra:** `artifacts/embeddings/passages_00000.pkl`, `passages_00001.pkl`, … và `artifacts/embeddings/manifest.json`.

```bash
python generate_passage_embeddings.py --passages artifacts/passages.sqlite --output_dir artifacts/embeddings --model_name_or_path facebook/contriever-msmarco --device cuda:0 --dtype float32 --per_gpu_batch_size 32 --passage_maxlength 512 --passages_per_file 100000
```

Khi chạy tiếp sau gián đoạn, thêm `--resume` nếu đã có `artifacts/embeddings/manifest.json`.

### 4. Dựng FAISS index

Dựng exact `IndexFlatIP` trên GPU, tối đa 100.000 vector/shard; lưu shard dạng CPU float32. **Đầu ra:** `artifacts/index/shard_00000.faiss`, `shard_00001.faiss`, … và `artifacts/index/manifest.json`.

```bash
python build_index.py --embeddings_dir artifacts/embeddings --output_dir artifacts/index --layout sharded --passages artifacts/passages.sqlite --device cuda:0 --shard_size 100000 --indexing_batch_size 100000 --resume
```

Notebook còn lưu `environment.json` và `constraints-colab.txt` ở thư mục artifacts để khôi phục môi trường khi resume. Các file đầu ra ở trên là file hoàn tất; khi đang chạy có thể có thêm file tạm/checkpoint.
