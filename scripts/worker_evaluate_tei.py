import argparse
import atexit
import gc
import subprocess
import sys
import time

import numpy as np
import requests

TEI_IMAGE_TAG_BY_GPU = {
    0: "ghcr.io/huggingface/text-embeddings-inference:89-1.8",
    1: "ghcr.io/huggingface/text-embeddings-inference:hopper-1.8",
}


def container_name_for(model_name: str) -> str:
    return "mteb-tei-" + model_name.replace("/", "__").replace(".", "-").lower()


def stop_docker(name: str):
    subprocess.run(["docker", "stop", name], check=False, capture_output=True)
    subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)


def start_docker(model_name, gpu_id, port, name, hf_cache, retries=3, local_model_dir=None):
    stop_docker(name)
    image = TEI_IMAGE_TAG_BY_GPU.get(gpu_id, TEI_IMAGE_TAG_BY_GPU[0])
    if local_model_dir:
        cmd = [
            "docker", "run", "-d",
            "--gpus", f'"device={gpu_id}"',
            "-p", f"{port}:80",
            "-v", f"{local_model_dir}:/model",
            "--name", name,
            image,
            "--model-id", "/model",
            "--port", "80",
            "--payload-limit", "300000000",
            "--max-client-batch-size", "256",
            "--max-batch-tokens", "131072",
            "--auto-truncate",
        ]
    else:
        cmd = [
            "docker", "run", "-d",
            "--gpus", f'"device={gpu_id}"',
            "-p", f"{port}:80",
            "-v", f"{hf_cache}:/data",
            "--name", name,
            image,
            "--model-id", model_name,
            "--port", "80",
            "--payload-limit", "300000000",
            "--max-client-batch-size", "256",
            "--max-batch-tokens", "131072",
            "--auto-truncate",
        ]
    print(f"[DOCKER] {' '.join(cmd)}")
    sys.stdout.flush()

    last_error = None
    for attempt in range(retries):
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return
        except subprocess.CalledProcessError as e:
            last_error = e
            print(
                f"[DOCKER] docker run failed (attempt {attempt + 1}/{retries}): "
                f"{e.stderr.strip() if e.stderr else e}",
                file=sys.stderr,
            )
            stop_docker(name)
            time.sleep(10)
    raise last_error


def wait_for_server(port, name, timeout=1800):
    start = time.time()
    while time.time() - start < timeout:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True, text=True,
        )
        if result.returncode != 0 or result.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "60", name], capture_output=True, text=True)
            print(f"[DOCKER] Container exited early. Last logs:\n{logs.stdout}\n{logs.stderr}", file=sys.stderr)
            return False
        try:
            r = requests.get(f"http://localhost:{port}/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(5)
    return False


class TeiHttpEncoder:
    mteb_model_meta = None

    def __init__(self, base_url, served_model_name, model_prompts=None, chunk_size=32):
        self.base_url = base_url
        self.served_model_name = served_model_name
        self.model_prompts = model_prompts or {}
        self.chunk_size = chunk_size

    def similarity(self, embeddings1, embeddings2):
        import torch

        a = torch.as_tensor(embeddings1, dtype=torch.float32)
        b = torch.as_tensor(embeddings2, dtype=torch.float32)
        a = torch.nn.functional.normalize(a, dim=-1)
        b = torch.nn.functional.normalize(b, dim=-1)
        return a @ b.T

    def similarity_pairwise(self, embeddings1, embeddings2):
        import torch

        a = torch.as_tensor(embeddings1, dtype=torch.float32)
        b = torch.as_tensor(embeddings2, dtype=torch.float32)
        a = torch.nn.functional.normalize(a, dim=-1)
        b = torch.nn.functional.normalize(b, dim=-1)
        return (a * b).sum(dim=-1)

    def _prompt_prefix(self, task_metadata, prompt_type):
        if not self.model_prompts:
            return ""
        if prompt_type is not None:
            key = f"{task_metadata.type}-{prompt_type.value}"
            if key in self.model_prompts:
                return self.model_prompts[key]
        if task_metadata.type in self.model_prompts:
            return self.model_prompts[task_metadata.type]
        return ""

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        prefix = self._prompt_prefix(task_metadata, prompt_type)
        texts = [prefix + text for batch in inputs for text in batch["text"]]

        all_embeddings = []
        for i in range(0, len(texts), self.chunk_size):
            chunk = texts[i:i + self.chunk_size]
            resp = requests.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": self.served_model_name, "input": chunk},
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            for item in sorted(data, key=lambda x: x["index"]):
                all_embeddings.append(item["embedding"])

        return np.array(all_embeddings, dtype=np.float32)


def subsample_retrieval_task(task, max_corpus_size, seed=42):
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
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--cache_path", default=".cache/mteb")
    parser.add_argument("--max_corpus_size", type=int, default=200000)
    parser.add_argument("--task-types", default="Retrieval")
    parser.add_argument("--hf_cache", default="/data/samdv/.cache/huggingface")
    parser.add_argument("--local_model_dir", default=None)
    args = parser.parse_args()

    import mteb
    from mteb.models import ModelMeta

    name = container_name_for(args.model_name)
    atexit.register(stop_docker, name)

    print(f"[WORKER] Model: {args.model_name} (docker/TEI)")
    print(f"[WORKER] GPU: {args.gpu_id}, Port: {args.port}, Batch: {args.batch_size}")
    if args.local_model_dir:
        print(f"[WORKER] Serving from local patched dir: {args.local_model_dir}")
    sys.stdout.flush()

    start_time = time.time()
    start_docker(args.model_name, args.gpu_id, args.port, name, args.hf_cache, local_model_dir=args.local_model_dir)

    if not wait_for_server(args.port, name):
        print(f"[WORKER] Server failed to start for {args.model_name}", file=sys.stderr)
        stop_docker(name)
        sys.exit(1)

    load_time = time.time() - start_time
    print(f"[WORKER] TEI server ready in {load_time:.1f}s")
    sys.stdout.flush()

    cache = mteb.ResultCache(cache_path=args.cache_path)
    benchmark = mteb.get_benchmark("VN-MTEB (vie, v1)")

    allowed_types = {t.strip() for t in args.task_types.split(",") if t.strip()}
    benchmark_tasks = [t for t in benchmark.tasks if t.metadata.type in allowed_types]
    print(f"[WORKER] Filtered to task types {sorted(allowed_types)}: {len(benchmark_tasks)}/{len(benchmark.tasks)} tasks")
    sys.stdout.flush()

    tasks = [subsample_retrieval_task(t, args.max_corpus_size) for t in benchmark_tasks]

    model_prompts = None
    meta = None
    try:
        meta = mteb.get_model_meta(args.model_name)
        if meta.loader_kwargs:
            model_prompts = meta.loader_kwargs.get("model_prompts")
        print(f"[WORKER] Using registered ModelMeta, revision={meta.revision}")
    except Exception:
        meta = ModelMeta.from_hub(args.model_name)
        print(f"[WORKER] Model not in registry, using from_hub(), revision={meta.revision}")
    sys.stdout.flush()
    model = TeiHttpEncoder(
        base_url=f"http://localhost:{args.port}",
        served_model_name=args.model_name,
        model_prompts=model_prompts,
        chunk_size=args.batch_size,
    )
    model.mteb_model_meta = meta

    all_task_results = []
    all_exceptions = []

    for task in tasks:
        try:
            task_result = mteb.evaluate(
                model,
                tasks=task,
                cache=cache,
                encode_kwargs={"batch_size": args.batch_size},
                overwrite_strategy="only-missing",
                raise_error=True,
                show_progress_bar=True,
            )
            all_task_results.extend(task_result.task_results)
        except Exception as e:
            print(f"[WORKER] ERROR on {task.metadata.name}: {e}", file=sys.stderr)
            all_exceptions.append(f"task_name={task.metadata.name!r} exception={e!r}")
        finally:
            gc.collect()
        sys.stdout.flush()

    total_time = time.time() - start_time
    n_completed = len(all_task_results)
    n_errors = len(all_exceptions)

    print(f"[WORKER] DONE: {args.model_name}")
    print(f"[WORKER] Tasks: {n_completed}, Errors: {n_errors}, Time: {total_time:.0f}s")

    for exc in all_exceptions:
        print(f"[WORKER] ERROR: {exc}", file=sys.stderr)

    stop_docker(name)
    sys.exit(1 if n_errors > 0 else 0)


if __name__ == "__main__":
    main()
