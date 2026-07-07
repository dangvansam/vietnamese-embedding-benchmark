import argparse
import os
import sys
import time
import traceback


def subsample_retrieval_task(task, max_corpus_size, seed=42):
    import numpy as np

    if max_corpus_size <= 0:
        return task
    if task.metadata.type != "Retrieval":
        return task

    task.load_data()
    rng = np.random.default_rng(seed)

    for hf_subset in list(task.dataset.keys()):
        for split in list(task.dataset[hf_subset].keys()):
            split_data = task.dataset[hf_subset][split]
            corpus = split_data.get("corpus")
            if corpus is None:
                continue
            n = len(corpus)
            if n <= max_corpus_size:
                continue

            relevant_docs = split_data.get("relevant_docs", {})
            gold_ids = set()
            for rels in relevant_docs.values():
                gold_ids.update(rels.keys())

            ids = corpus["id"]
            id_to_idx = {doc_id: i for i, doc_id in enumerate(ids)}
            gold_indices = np.array(
                sorted({id_to_idx[g] for g in gold_ids if g in id_to_idx}),
                dtype=np.int64,
            )

            all_indices = np.arange(n)
            mask = np.ones(n, dtype=bool)
            if len(gold_indices) > 0:
                mask[gold_indices] = False
            neg_pool = all_indices[mask]

            remaining = max(0, max_corpus_size - len(gold_indices))
            remaining = min(remaining, len(neg_pool))
            if remaining > 0:
                extra_indices = rng.choice(neg_pool, size=remaining, replace=False)
            else:
                extra_indices = np.array([], dtype=np.int64)

            keep_indices = np.sort(
                np.concatenate([gold_indices, extra_indices])
            ).tolist()
            split_data["corpus"] = corpus.select(keep_indices)
            print(
                f"[WORKER] Subsampled {task.metadata.name} corpus: {n} -> {len(keep_indices)} "
                f"(kept {len(gold_indices)} gold docs + {len(extra_indices)} negatives)"
            )
            sys.stdout.flush()

    return task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--gpu_id", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--cache_path", default=".cache/mteb")
    parser.add_argument("--loading_method", default="auto")
    parser.add_argument("--num_proc", type=int, default=16)
    parser.add_argument("--max_corpus_size", type=int, default=200000)
    parser.add_argument("--task-types", default="Retrieval")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import mteb
    from mteb.models import ModelMeta

    print(f"[WORKER] Model: {args.model_name}")
    print(f"[WORKER] GPU: {args.gpu_id}, Batch: {args.batch_size}")
    print(f"[WORKER] Cache: {args.cache_path}")
    print(f"[WORKER] Max corpus size: {args.max_corpus_size}")
    sys.stdout.flush()

    cache = mteb.ResultCache(cache_path=args.cache_path)
    benchmark = mteb.get_benchmark("VN-MTEB (vie, v1)")

    allowed_types = {t.strip() for t in args.task_types.split(",") if t.strip()}
    benchmark_tasks = [
        t for t in benchmark.tasks if t.metadata.type in allowed_types
    ]
    print(
        f"[WORKER] Filtered to task types {sorted(allowed_types)}: "
        f"{len(benchmark_tasks)}/{len(benchmark.tasks)} tasks"
    )

    print(f"[WORKER] Preparing {len(benchmark_tasks)} tasks (subsampling large retrieval corpora)...")
    sys.stdout.flush()
    tasks = [
        subsample_retrieval_task(task, args.max_corpus_size)
        for task in benchmark_tasks
    ]

    start_time = time.time()

    if args.loading_method == "vllm":
        from mteb.models.vllm_wrapper import VllmEncoderWrapper
        model = VllmEncoderWrapper(model=args.model_name)
    else:
        meta = ModelMeta.from_hub(args.model_name)
        try:
            model = meta.load_model(device="cuda:0")
        except Exception as e:
            print(
                f"[WORKER] from_hub().load_model() failed ({e!r}), "
                f"falling back to registered ModelMeta with trust_remote_code=True",
                file=sys.stderr,
            )
            meta = mteb.get_model_meta(args.model_name)
            model = meta.load_model(device="cuda:0", trust_remote_code=True)

    load_time = time.time() - start_time
    print(f"[WORKER] Model loaded in {load_time:.1f}s")
    sys.stdout.flush()

    st_model = getattr(model, "model", None)
    try:
        if st_model is not None and hasattr(st_model, "max_seq_length"):
            first_module = st_model[0] if hasattr(st_model, "__getitem__") else None
            auto_model = getattr(first_module, "auto_model", None) if first_module else None
            max_pos = getattr(getattr(auto_model, "config", None), "max_position_embeddings", None)
            if max_pos is not None and st_model.max_seq_length and st_model.max_seq_length > max_pos:
                safe_len = max(1, max_pos - 2)
                print(
                    f"[WORKER] Clamping max_seq_length {st_model.max_seq_length} -> {safe_len} "
                    f"(model max_position_embeddings={max_pos})"
                )
                st_model.max_seq_length = safe_len
                if hasattr(st_model, "tokenizer") and st_model.tokenizer is not None:
                    st_model.tokenizer.model_max_length = safe_len
                sys.stdout.flush()
    except Exception as e:
        print(f"[WORKER] max_seq_length safety check failed (non-fatal): {e!r}", file=sys.stderr)

    import gc
    import torch

    all_task_results = []
    all_exceptions = []
    model_name_out = None
    model_revision_out = None

    for task in tasks:
        batch_size = args.batch_size
        corpus_size = 0
        for hf_subset in getattr(task, "dataset", {}) or {}:
            for split in task.dataset[hf_subset]:
                corpus = task.dataset[hf_subset][split].get("corpus")
                if corpus is not None:
                    corpus_size = max(corpus_size, len(corpus))
        if corpus_size > 50000:
            batch_size = max(4, args.batch_size // 4)
        elif corpus_size > 10000:
            batch_size = max(8, args.batch_size // 2)

        attempt_batch_size = batch_size
        for attempt in range(3):
            try:
                task_result = mteb.evaluate(
                    model,
                    tasks=task,
                    cache=cache,
                    encode_kwargs={"batch_size": attempt_batch_size},
                    overwrite_strategy="only-missing",
                    raise_error=True,
                    num_proc=args.num_proc,
                    show_progress_bar=True,
                )
                all_task_results.extend(task_result.task_results)
                model_name_out = task_result.model_name
                model_revision_out = task_result.model_revision
                break
            except torch.cuda.OutOfMemoryError as e:
                print(
                    f"[WORKER] OOM on {task.metadata.name} with batch_size={attempt_batch_size}, "
                    f"retrying with smaller batch (attempt {attempt + 1}/3)",
                    file=sys.stderr,
                )
                all_exceptions.append(
                    f"task_name={task.metadata.name!r} OOM at batch_size={attempt_batch_size}"
                )
                attempt_batch_size = max(1, attempt_batch_size // 2)
            except Exception as e:
                print(
                    f"[WORKER] ERROR on {task.metadata.name}: {e}",
                    file=sys.stderr,
                )
                all_exceptions.append(f"task_name={task.metadata.name!r} exception={e!r}")
                break
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        sys.stdout.flush()

    total_time = time.time() - start_time
    n_completed = len(all_task_results)
    n_errors = len(all_exceptions)

    print(f"[WORKER] DONE: {args.model_name}")
    print(f"[WORKER] Tasks: {n_completed}, Errors: {n_errors}, Time: {total_time:.0f}s")

    for exc in all_exceptions:
        print(f"[WORKER] ERROR: {exc}", file=sys.stderr)

    sys.exit(1 if n_errors > 0 else 0)


if __name__ == "__main__":
    main()
