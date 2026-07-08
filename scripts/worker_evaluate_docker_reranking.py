import argparse
import atexit
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import requests


def resolve_model_meta_fast(model_name):
    """Builds a ModelMeta without ever calling ModelMeta.from_hub()/get_safetensors_metadata().

    Those calls hit huggingface_hub's Python network layer, which hangs unpredictably in
    this environment (observed: 40+ minutes stuck on `get_safetensors_metadata` for an
    unregistered model). curl to the HF REST API has proven reliable here, so we use it
    only to resolve the current commit sha for cache-key consistency; every other field is
    left as None/best-effort default since this benchmark doesn't depend on them.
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


def container_name_for(model_name: str) -> str:
    return "mteb-vllm-rerank-" + model_name.replace("/", "__").replace(".", "-").lower()


def stop_docker(name: str):
    subprocess.run(["docker", "stop", name], check=False, capture_output=True)
    subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)


def start_docker(model_name, gpu_id, port, name, hf_cache, dtype, extra_args=None, extra_mounts=None, retries=3):
    stop_docker(name)
    # Use a cache directory SEPARATE from the host's own HF cache (which the
    # worker's host-side mteb.get_model_meta()/ModelMeta.from_hub() calls read
    # from). The container runs as root by default, so any files it downloads
    # end up root-owned; keeping it isolated avoids PermissionError when the
    # host-side (non-root) process later touches the same path.
    docker_hf_cache = f"{hf_cache}_vllm_docker"
    os.makedirs(docker_hf_cache, exist_ok=True)
    cmd = [
        "docker", "run", "-d",
        "--gpus", f'"device={gpu_id}"',
        "-p", f"{port}:8000",
        "-v", f"{docker_hf_cache}:/root/.cache/huggingface",
    ]
    for host_path, container_path in (extra_mounts or []):
        cmd += ["-v", f"{host_path}:{container_path}"]
    cmd += [
        "--shm-size", "8g",
        "--name", name,
        "vllm/vllm-openai:latest",
        "--model", model_name,
        "--runner", "pooling",
        "--trust-remote-code",
        "--port", "8000",
        "--dtype", dtype,
    ]
    cmd += (extra_args or [])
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


class VllmHttpCrossEncoder:
    """CrossEncoderProtocol implementation calling vLLM's POST /v1/rerank endpoint.

    Deliberately implements ONLY `.predict()` (+ mteb_model_meta) — must NOT define
    encode()/similarity()/similarity_pairwise(), otherwise mteb's isinstance()-based
    Protocol dispatch will misroute this through SearchEncoderWrapper instead of
    SearchCrossEncoderWrapper.
    """

    mteb_model_meta = None

    def __init__(self, base_url, served_model_name, timeout=600):
        self.base_url = base_url
        self.served_model_name = served_model_name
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
                f"{self.base_url}/v1/rerank",
                json={
                    "model": self.served_model_name,
                    "query": query_text,
                    "documents": docs,
                    "top_n": len(docs),
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            results = body["results"]
            assert len(results) == len(docs), (
                f"vLLM /v1/rerank returned {len(results)} results for {len(docs)} docs"
            )
            # Response is sorted descending by relevance_score — use "index" to
            # scatter back into the original per-doc order within this query group.
            for r in results:
                scores[start + r["index"]] = r["relevance_score"]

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
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--hf_cache", default="/data/samdv/.cache/huggingface")
    parser.add_argument("--hf-overrides", default=None, help="JSON string passed as --hf-overrides to vllm serve")
    parser.add_argument("--chat-template-path", default=None, help="Host-side path to a chat template file to bind-mount")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None, help="Cap vLLM's GPU memory grab (fraction of TOTAL device memory) — needed when the GPU is shared with another workload")
    args = parser.parse_args()

    import mteb
    from mteb.models import ModelMeta

    name = container_name_for(args.model_name)
    atexit.register(stop_docker, name)

    print(f"[WORKER] Model: {args.model_name} (docker/vLLM reranking)")
    print(f"[WORKER] GPU: {args.gpu_id}, Port: {args.port}")
    sys.stdout.flush()

    extra_args = []
    extra_mounts = []
    if args.hf_overrides:
        json.loads(args.hf_overrides)  # validate it's parseable JSON before handing to docker
        extra_args += ["--hf-overrides", args.hf_overrides]
    if args.chat_template_path:
        container_template_path = "/tmp/chat_template.jinja"
        extra_mounts.append((args.chat_template_path, container_template_path))
        extra_args += ["--chat-template", container_template_path]
    if args.gpu_memory_utilization is not None:
        extra_args += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]

    start_time = time.time()
    start_docker(
        args.model_name, args.gpu_id, args.port, name, args.hf_cache, args.dtype,
        extra_args=extra_args, extra_mounts=extra_mounts,
    )

    if not wait_for_server(args.port, name):
        print(f"[WORKER] Server failed to start for {args.model_name}", file=sys.stderr)
        stop_docker(name)
        sys.exit(1)

    load_time = time.time() - start_time
    print(f"[WORKER] vLLM server ready in {load_time:.1f}s")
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

    model = VllmHttpCrossEncoder(
        base_url=f"http://localhost:{args.port}",
        served_model_name=args.model_name,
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
