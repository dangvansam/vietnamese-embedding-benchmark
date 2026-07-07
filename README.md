# Vietnamese Embedding Benchmark — VN-MTEB (Retrieval)

Benchmark 19 model embedding tiếng Việt trên tập **VN-MTEB (vie, v1)**, tập trung vào khả năng
**Retrieval** — tiêu chí quan trọng nhất cho hệ thống RAG Chatbot.

## ⚠️ Lưu ý về methodology (KHÔNG phải kết quả MTEB chính thức)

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
4. `jinaai/jina-embeddings-v3`, `jinaai/jina-embeddings-v4` bị loại khỏi benchmark do không
   tương thích với vLLM (kiến trúc không được hỗ trợ) và không dùng được flash_attn trong môi
   trường này.

→ Đây là benchmark **nội bộ, dùng để so sánh tương đối** giữa các model cho mục đích chọn
model embedding cho RAG Chatbot tiếng Việt, không phải submission chính thức lên MTEB.

## Kết quả (NDCG@10 trung bình, 24 task Retrieval)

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

## Cấu trúc repo

```
results/
  vnmteb_final_results.csv     # Bảng xếp hạng tổng hợp
  vnmteb_final_results.json    # Bảng xếp hạng tổng hợp (JSON)
  raw/                         # Kết quả thô từng task, từng model (MTEB TaskResult format)
    <model_name>/<revision>/<TaskName>.json
scripts/
  benchmark_vnmteb.py          # Orchestrator: multi-slot, multi-GPU scheduler
  worker_evaluate.py           # Worker chạy model qua sentence-transformers/torch trực tiếp
  worker_evaluate_docker.py    # Worker chạy model qua Docker + vLLM
  worker_evaluate_tei.py       # Worker chạy model qua Docker + Text Embeddings Inference (TEI)
```

## Cách chạy lại

Yêu cầu: [MTEB](https://github.com/embeddings-benchmark/mteb) đã cài đặt, GPU NVIDIA, Docker
(cho các model cần vLLM/TEI).

```bash
cd scripts
python benchmark_vnmteb.py
```

Kết quả được cache theo `only-missing` strategy — chạy lại sẽ tự động resume, không tính lại
các task đã có kết quả.

## Môi trường benchmark

- 2× GPU: NVIDIA RTX 4090 (24GB) + NVIDIA RTX PRO 6000 Blackwell (98GB)
- Corpus subsample: tối đa 200,000 document/dataset (giữ nguyên toàn bộ gold document)
- Benchmark: [VN-MTEB (vie, v1)](https://arxiv.org/abs/2507.21500)
