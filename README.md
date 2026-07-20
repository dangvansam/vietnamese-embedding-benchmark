# Vietnamese Embedding & Reranking Benchmark — VN-MTEB

Benchmark model embedding và reranking tiếng Việt trên tập **VN-MTEB (vie, v1)** cho pipeline
RAG Chatbot (retrieve → rerank → generate). Gồm 2 phần: **19 model embedding** trên task
**Retrieval**, và **6 model reranking** trên task **Reranking**.

## Phần 1 — Embedding (Retrieval)

### ⚠️ Lưu ý về methodology (KHÔNG phải kết quả MTEB chính thức)

Kết quả trong repo này **không thể so sánh trực tiếp** với public leaderboard của MTEB, vì:

1. **Chỉ chạy Retrieval (24/47 task)** — bỏ qua Classification, Clustering,
   PairClassification, Reranking, STS.
2. **Corpus bị subsample xuống tối đa 200,000 document** cho 8 dataset lớn nhất
   (ClimateFEVER, FEVER, DBPedia, NQ, HotpotQA, MSMARCO, Touche2020, Quora) để tiết kiệm
   thời gian chạy. Luôn giữ lại toàn bộ gold document (không ảnh hưởng tính đúng đắn tương đối
   giữa các model, nhưng điểm số tuyệt đối sẽ khác so với chạy full corpus).
3. `dangvantuan/vietnamese-document-embedding` được chạy qua **TEI (Text Embeddings Inference)
   với config đã patch thủ công** (`model_type: "Vietnamese"` → `"new"`) vì kiến trúc gốc giống
   hệt Alibaba GTE nhưng bị đặt tên tùy chỉnh khiến TEI không nhận diện được. Cấu trúc model
   không đổi, chỉ đổi nhãn kiến trúc để tương thích runtime.

→ Đây là benchmark **nội bộ, dùng để so sánh tương đối** giữa các model cho mục đích chọn
model embedding cho RAG Chatbot tiếng Việt, không phải submission chính thức lên MTEB.

### Kết quả (NDCG@10 trung bình, 24 task Retrieval)

| # | Model | NDCG@10 |
|---|-------|---------|
| 1 | Qwen/Qwen3-Embedding-4B | 52.70 |
| 2 | Snowflake/snowflake-arctic-embed-l-v2.0 | 48.80 |
| 3 | aisingapore/SEA-LION-E5-Embedding-600M | 48.40 |
| 4 | google/embeddinggemma-300m | 47.23 |
| 5 | Qwen/Qwen3-Embedding-0.6B | 45.87 |
| 6 | BAAI/bge-m3 | 45.53 |
| 7 | GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1 | 45.02 |
| 8 | mainguyen9/vietlegal-harrier-0.6b | 43.62 |
| 9 | Alibaba-NLP/gte-multilingual-base | 43.49 |
| 10 | GreenNode/GreenNode-Embedding-Large-VN-V1 | 42.75 |
| 11 | dangvantuan/vietnamese-document-embedding | 42.09 |
| 12 | AITeamVN/Vietnamese_Embedding_v2 | 40.68 |
| 13 | microsoft/harrier-oss-v1-0.6b | 40.25 |
| 14 | AITeamVN/Vietnamese_Embedding | 40.23 |
| 15 | intfloat/multilingual-e5-large-instruct | 35.86 |
| 16 | Snowflake/snowflake-arctic-embed-m-v2.0 | 33.48 |
| 17 | huyydangg/DEk21_hcmute_embedding | 28.32 |
| 18 | dangvantuan/vietnamese-embedding | 17.72 |
| 19 | keepitreal/vietnamese-sbert | 16.59 |

**Khuyến nghị cho RAG Chatbot tiếng Việt:**
- Ưu tiên chất lượng cao nhất: `Qwen/Qwen3-Embedding-4B`
- Cân bằng tốc độ/chi phí: `Snowflake/snowflake-arctic-embed-l-v2.0` hoặc
  `aisingapore/SEA-LION-E5-Embedding-600M` (chỉ 600M tham số, gần bằng model lớn hơn nhiều)

---

## Phần 2 — Reranking

Benchmark 6 model reranking (cross-encoder) tiếng Việt/đa ngôn ngữ trên 3 task **Reranking**
của VN-MTEB — thành phần thứ 2 trong pipeline RAG (retrieve → **rerank** → generate). Model
list lấy từ collection HuggingFace `dangvansam/vietnamese-embedding-and-reranking` + tìm kiếm
bổ sung trên HF Hub.

### ⚠️ Lưu ý về methodology

1. **Chỉ chạy 3/3 task Reranking** của VN-MTEB: `AskUbuntuDupQuestions-VN` (286 query, ≤36
   candidate/query), `SciDocsRR-VN` (995 query, ≤49 candidate/query),
   `StackOverflowDupQuestions-VN` (2130 query, ≤30 candidate/query). Không chạy Retrieval trực
   tiếp bằng reranker (corpus mỗi task đã nhỏ sẵn, không cần subsample).
2. `AITeamVN/Vietnamese_Reranker` và `Alibaba-NLP/gte-multilingual-reranker-base` được serve qua
   TEI từ **bản tải cục bộ đã patch** thay vì tải trực tiếp từ Hub trong container:
   - `AITeamVN/Vietnamese_Reranker`: repo gốc chỉ có `sentencepiece.bpe.model` (slow tokenizer),
     thiếu `tokenizer.json` mà TEI cần → tải các file gốc về, convert fast tokenizer bằng
     `AutoTokenizer(..., use_fast=True)`, lưu `tokenizer.json` rồi mount thư mục local vào
     container.
   - `Alibaba-NLP/gte-multilingual-reranker-base`: TEI tải `model.safetensors` bị lỗi mạng giữa
     chừng ("error decoding response body"), sau đó fallback sang `pytorch_model.bin` — file này
     không tồn tại trong repo nên 404. Fix bằng cách tải sẵn `model.safetensors` qua `curl` (ổn
     định hơn network layer của `huggingface_hub`/TEI trong môi trường này) rồi mount local.
3. `Qwen/Qwen3-Reranker-{0.6B,4B}` chạy qua vLLM với `--runner pooling` +
   `--hf-overrides '{"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}'`
   + `--chat-template templates/qwen3_reranker.jinja` (chat template gốc từ repo vLLM, bind-mount
   vào container thay vì tin vào path có sẵn trong image, tránh lệch version).
4. Model không có trong registry của `mteb` (`AITeamVN/Vietnamese_Reranker`,
   `Alibaba-NLP/gte-multilingual-reranker-base`, `Qwen/Qwen3-Reranker-{0.6B,4B}`) được resolve
   metadata qua `curl` tới HF REST API thay vì `ModelMeta.from_hub()` — gọi trực tiếp
   `huggingface_hub` để quét metadata safetensors bị treo (quan sát thực tế: treo hơn 40 phút)
   trong môi trường mạng của máy benchmark này.

→ Cũng là benchmark **nội bộ, dùng để so sánh tương đối**, không phải submission chính thức lên
MTEB.

### Kết quả (MAP trung bình, 3 task Reranking)

| # | Model | MAP avg | SciDocsRR-VN | AskUbuntuDupQuestions-VN | StackOverflowDupQuestions-VN |
|---|-------|---------|--------------|--------------------------|-------------------------------|
| 1 | Qwen/Qwen3-Reranker-4B | 69.10 | 89.19 | 63.22 | 54.88 |
| 2 | Qwen/Qwen3-Reranker-0.6B | 65.52 | 84.09 | 60.74 | 51.73 |
| 3 | BAAI/bge-reranker-v2-m3 | 63.59 | 80.12 | 62.37 | 48.28 |
| 4 | jinaai/jina-reranker-v2-base-multilingual | 62.88 | 76.42 | 61.27 | 50.94 |
| 5 | Alibaba-NLP/gte-multilingual-reranker-base | 62.35 | 79.59 | 60.27 | 47.19 |
| 6 | AITeamVN/Vietnamese_Reranker | 57.18 | 69.13 | 58.93 | 43.48 |

**Khuyến nghị cho RAG Chatbot tiếng Việt:**
- Ưu tiên chất lượng cao nhất: `Qwen/Qwen3-Reranker-4B`
- Cân bằng tốc độ/chi phí: `Qwen/Qwen3-Reranker-0.6B` (chỉ 0.6B tham số, vẫn vượt các reranker
  BERT-based lớn hơn như `bge-reranker-v2-m3`)
- Kết hợp với `Qwen/Qwen3-Embedding-4B` (retriever) + `Qwen/Qwen3-Reranker-4B` (reranker) cho
  pipeline RAG chất lượng cao nhất trong benchmark này.

### Tốc độ xử lý (tham khảo)

Tổng thời gian chạy hết 3 task Reranking (3.411 query, ~76.680 cặp query-document), tính từ lúc
khởi động container tới lúc hoàn tất — **không phải** thông lượng suy luận thuần túy (đã bao gồm
thời gian tải model, warm-up server, và HTTP round-trip cho từng query). Đo trên GPU dùng chung
với workload khác đang chạy song song nên chỉ mang tính tham khảo tương đối, không phải benchmark
thông lượng cô lập:

| Model | Tổng thời gian | Query/s (trung bình) | Thời gian/query |
|-------|----------------|-----------------------|------------------|
| jinaai/jina-reranker-v2-base-multilingual | 76s | 44.9 | 22ms |
| Alibaba-NLP/gte-multilingual-reranker-base | 304s | 11.2 | 89ms |
| BAAI/bge-reranker-v2-m3 | 707s | 4.8 | 207ms |
| Qwen/Qwen3-Reranker-4B | 733s | 4.7 | 220ms |
| AITeamVN/Vietnamese_Reranker | 1109s | 3.1 | 325ms |
| Qwen/Qwen3-Reranker-0.6B | 1521s | 2.2 | 446ms |

`jina-reranker-v2-base-multilingual` nhanh vượt trội (model nhỏ, 278M tham số) — đáng cân nhắc
cho use case cần latency thấp dù MAP thấp hơn Qwen3-Reranker một chút.

---

## Phần 3 — Zalo Legal Text Retrieval (bổ sung)

Benchmark bổ sung trên task `ZacLegalTextRetrieval`
([GreenNode/zalo-ai-legal-text-retrieval-vn](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn),
split `test`) — **không nằm trong 24 task** đã chạy ở Phần 1, chạy riêng để so sánh chất lượng
retrieval trên domain pháp lý (Zalo AI Challenge legal corpus).

### Kết quả

| Model | NDCG@10 | NDCG@1 | NDCG@5 | Recall@10 | MAP@10 | MRR@10 |
|-------|--------:|-------:|-------:|----------:|-------:|-------:|
| Qwen/Qwen3-Embedding-4B | 0.8038 | 0.6624 | 0.7916 | 0.9359 | 0.7605 | 0.7613 |
| Qwen/Qwen3-Embedding-0.6B | 0.7351 | 0.5698 | 0.7191 | 0.8915 | 0.6839 | 0.6844 |
| dxtech-asia/deepx-embedding-v09 | — | — | — | — | — | — |

`dxtech-asia/deepx-embedding-v09` **không load được**: đây không phải checkpoint chuẩn
HF/sentence-transformers mà dùng kiến trúc hybrid tùy biến (GLA/Mamba2 + ColBERT head, custom
`modeling/` code trên repo), và yêu cầu file token-embedding đông cứng
`pretrained/gemma4_e2b_embed.pt` (trích từ Gemma-4 E2B) — file này **không có trong repo** trên
Hub, nên không có cách nào load kể cả viết wrapper thủ công. Có vẻ là checkpoint chưa hoàn chỉnh
tại thời điểm benchmark.

Kết quả nhất quán với xếp hạng ở Phần 1: `Qwen/Qwen3-Embedding-4B` vượt trội hơn bản `0.6B`
khoảng +6.9 điểm NDCG@10 trên domain pháp lý riêng biệt này.

Raw results: [`results/raw/Qwen__Qwen3-Embedding-4B/.../ZacLegalTextRetrieval.json`](results/raw/Qwen__Qwen3-Embedding-4B),
[`results/raw/Qwen__Qwen3-Embedding-0.6B/.../ZacLegalTextRetrieval.json`](results/raw/Qwen__Qwen3-Embedding-0.6B),
CSV tổng hợp: [`results/zalo_legal_retrieval_results.csv`](results/zalo_legal_retrieval_results.csv).

---

## Cách chạy lại

Yêu cầu: [MTEB](https://github.com/embeddings-benchmark/mteb) đã cài đặt, GPU NVIDIA, Docker
(cho các model cần vLLM/TEI).

```bash
cd scripts
python benchmark_vnmteb.py       # Embedding (Retrieval)
python benchmark_reranking.py    # Reranking
```

Kết quả được cache theo `only-missing` strategy — chạy lại sẽ tự động resume, không tính lại
các task đã có kết quả.

**Lưu ý khi chạy `benchmark_reranking.py`**: `AITeamVN/Vietnamese_Reranker` và
`Alibaba-NLP/gte-multilingual-reranker-base` trỏ tới `local_model_dir` cố định
(`/data/samdv/tei_patched/...`) — cần tự tải lại và patch theo hướng dẫn ở mục methodology phía
trên (hoặc chỉnh lại đường dẫn) trước khi chạy trên máy khác.

## Môi trường benchmark

- 2× GPU: NVIDIA RTX 4090 (24GB) + NVIDIA RTX PRO 6000 Blackwell (98GB, dùng chung với workload
  khác — chỉ còn ~37GB trống tại thời điểm benchmark)
- Corpus subsample: tối đa 200,000 document/dataset (giữ nguyên toàn bộ gold document) — chỉ áp
  dụng cho Embedding/Retrieval
- Benchmark: [VN-MTEB (vie, v1)](https://arxiv.org/abs/2507.21500)
