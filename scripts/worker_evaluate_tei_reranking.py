import argparse
import atexit
import gc
import json
import subprocess
import sys
import time

import numpy as np
import requests


def resolve_model_meta_fast(model_name):
    """Builds a ModelMeta without ever calling ModelMeta.from_hub()/get_safetensors_metadata().

    Those calls hit huggingface_hub's Python network layer, which hangs unpredictably in
    this environment. curl to the HF REST API has proven reliable here, so we use it only
    to resolve the current commit sha for cache-key consistency; every other field is left
    as None/best-effort default since this benchmark doesn't depend on them.
    """
    from mteb.models import ModelMeta

    revision = "main"
    try:
        result = subprocess.run(
            ["curl", "-s", "--max-time", "15", f"https://huggingface.co/api/models/{model_name}"],
            capture_output=True, text=True, timeout=20,
        )
        info = json.loads(result.stdout)
        revision = info.get("sha") or "main"
    except Exception as e:
        print(f"[WORKER] curl revision lookup failed ({e!r}), defaulting revision=main", file=sys.stderr)

    return ModelMeta(
        loader=None,
        name=model_name,
        revision=revision,
        release_date=None,
        languages=None,
        n_parameters=None,
        memory_usage_mb=None,
        max_tokens=None,
        embed_dim=None,
        license=None,
        open_weights=None,
        public_training_code=None,
        public_training_data=None,
        framework=["PyTorch"],
        similarity_fn_name=None,
        use_instructions=None,
        training_datasets=None,
        model_type=["cross-encoder"],
    )


TEI_IMAGE_TAG_BY_GPU = {
    0: "ghcr.io/huggingface/text-embeddings-inference:89-1.8",
    1: "ghcr.io/huggingface/text-embeddings-inference:hopper-1.8",
}


def container_name_for(model_name: str) -> str:
    return "mteb-tei-rerank-" + model_name.replace("/", "__").replace(".", "-").lower()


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


class TeiHttpCrossEncoder:
    """CrossEncoderProtocol implementation calling TEI's POST /rerank endpoint.

    Deliberately implements ONLY `.predict()` (+ mteb_model_meta) — must NOT define
    encode()/similarity()/similarity_pairwise(), otherwise mteb's isinstance()-based
    Protocol dispatch will misroute this through SearchEncoderWrapper instead of
    SearchCrossEncoderWrapper.
    """

    mteb_model_meta = None

    def __init__(self, base_url, timeout=600):
        self.base_url = base_url
        self.timeout = timeout

    def predict(self, inputs1, inputs2, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        queries = [text for batch in inputs1 for text in batch["text"]]
        passages = [text for batch in inputs2 for text in batch["text"]]
        assert len(queries) == len(passages), (
            f"queries/passages length mismatch: {len(queries)} vs {len(passages)}"
        )

        n = len(queries)
        scores = [None] * n
        start = 0
        while start < n:
            end = start
            while end < n and queries[end] == queries[start]:
                end += 1
            query_text = queries[start]
            docs = passages[start:end]

            resp = requests.post(
                f"{self.base_url}/rerank",
                json={
                    "query": query_text,
                    "texts": docs,
                    "raw_scores": True,
                    "truncate": True,
                    "return_text": False,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            ranks = resp.json()
            assert len(ranks) == len(docs), (
                f"TEI /rerank returned {len(ranks)} ranks for {len(docs)} docs"
            )
            # Response is sorted descending by score — use "index" to scatter back
            # into the original per-doc order within this query group.
            for r in ranks:
                scores[start + r["index"]] = r["score"]

            start = end

        assert all(s is not None for s in scores), "some scores were never filled in"
        return np.array(scores, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--gpu_id", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--cache_path", default=".cache/mteb")
    parser.add_argument("--task-types", default="Reranking")
    parser.add_argument("--hf_cache", default="/data/samdv/.cache/huggingface")
    parser.add_argument("--local_model_dir", default=None)
    args = parser.parse_args()

    import mteb
    from mteb.models import ModelMeta

    name = container_name_for(args.model_name)
    atexit.register(stop_docker, name)

    print(f"[WORKER] Model: {args.model_name} (docker/TEI reranking)")
    print(f"[WORKER] GPU: {args.gpu_id}, Port: {args.port}")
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
    tasks = [t for t in benchmark.tasks if t.metadata.type in allowed_types]
    print(f"[WORKER] Filtered to task types {sorted(allowed_types)}: {len(tasks)}/{len(benchmark.tasks)} tasks")
    sys.stdout.flush()

    meta = None
    try:
        meta = mteb.get_model_meta(args.model_name, fetch_from_hf=False)
        print(f"[WORKER] Using registered ModelMeta, revision={meta.revision}")
    except Exception:
        meta = resolve_model_meta_fast(args.model_name)
        print(f"[WORKER] Model not in registry, using fast fallback (no Hub network scan), revision={meta.revision}")
    sys.stdout.flush()

    model = TeiHttpCrossEncoder(base_url=f"http://localhost:{args.port}")
    model.mteb_model_meta = meta

    all_task_results = []
    all_exceptions = []

    for task in tasks:
        try:
            task_result = mteb.evaluate(
                model,
                tasks=task,
                cache=cache,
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
