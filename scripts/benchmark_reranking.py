import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    name: str
    gpu: int
    backend: str  # "tei" or "vllm"
    port: int
    max_vram_gb: float = 0
    dtype: str = "auto"
    hf_overrides: str | None = None
    chat_template_path: str | None = None
    local_model_dir: str | None = None
    gpu_memory_utilization: float | None = None


MODELS = [
    ModelConfig("AITeamVN/Vietnamese_Reranker", gpu=0, backend="tei", port=8300, max_vram_gb=1.2,
                local_model_dir="/data/samdv/tei_patched/aiteamvn-vietnamese-reranker"),
    ModelConfig("BAAI/bge-reranker-v2-m3", gpu=0, backend="tei", port=8301, max_vram_gb=2.3),
    ModelConfig("Alibaba-NLP/gte-multilingual-reranker-base", gpu=0, backend="tei", port=8302, max_vram_gb=0.6,
                local_model_dir="/data/samdv/tei_patched/gte-multilingual-reranker-base"),
    ModelConfig("jinaai/jina-reranker-v2-base-multilingual", gpu=0, backend="vllm", port=8303, max_vram_gb=1.5,
                gpu_memory_utilization=0.3),
    ModelConfig("Qwen/Qwen3-Reranker-0.6B", gpu=0, backend="vllm", port=8304, max_vram_gb=1.5,
                hf_overrides='{"architectures": ["Qwen3ForSequenceClassification"],"classifier_from_token": ["no", "yes"],"is_original_qwen3_reranker": true}',
                chat_template_path=str(Path(__file__).resolve().parent / "templates" / "qwen3_reranker.jinja"),
                gpu_memory_utilization=0.3),
    ModelConfig("Qwen/Qwen3-Reranker-4B", gpu=1, backend="vllm", port=8305, max_vram_gb=5.4,
                hf_overrides='{"architectures": ["Qwen3ForSequenceClassification"],"classifier_from_token": ["no", "yes"],"is_original_qwen3_reranker": true}',
                chat_template_path=str(Path(__file__).resolve().parent / "templates" / "qwen3_reranker.jinja"),
                gpu_memory_utilization=0.27),
]

CACHE_PATH = ".cache/mteb"
LOG_DIR = Path("logs/vnmteb_reranking")
TASK_TYPES = "Reranking"

# VRAM budget per GPU used for scheduling. GPU1 is shared with another workload
# on this machine — re-check `nvidia-smi` before running and adjust if needed.
# GPU1's two Qwen3-Reranker entries also pass --gpu-memory-utilization=0.27 to vLLM
# (~27GB of the 98GB card) so they don't try to grab 90% of total memory and collide
# with the other workload's ~61GB usage; max_vram_gb=5.4 * multiplier=5.0 == 27.0,
# matching that cap. GPU_VRAM_BUDGET[1]=28 deliberately allows only ONE of the two
# Qwen3 models to run at a time (27+27=54 > 28) since GPU1 only has ~37GB free.
GPU_VRAM_BUDGET = {0: 20.0, 1: 28.0}
VRAM_SAFETY_MULTIPLIER = 5.0


def log_safe_name(model_name: str) -> str:
    return model_name.replace("/", "__")


def resolve_model_meta_fast(model_name):
    """Builds a ModelMeta without ever calling ModelMeta.from_hub()/get_safetensors_metadata().

    Those calls hit huggingface_hub's Python network layer, which hangs unpredictably in
    this environment. curl to the HF REST API has proven reliable here, so we use it only
    to resolve the current commit sha for cache-key consistency (must match whatever the
    worker resolved when it wrote the cached result); every other field is left as
    None/best-effort default since this benchmark doesn't depend on them.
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
    except Exception:
        pass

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


def launch_worker(config: ModelConfig, gpu_id: int) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    safe = log_safe_name(config.name)
    stdout_path = LOG_DIR / f"{safe}.stdout"
    stderr_path = LOG_DIR / f"{safe}.stderr"

    if config.backend == "tei":
        cmd = [
            sys.executable, "worker_evaluate_tei_reranking.py",
            "--model_name", config.name,
            "--gpu_id", str(gpu_id),
            "--port", str(config.port),
            "--cache_path", CACHE_PATH,
            "--task-types", TASK_TYPES,
        ]
        if config.local_model_dir:
            cmd += ["--local_model_dir", config.local_model_dir]
    else:
        cmd = [
            sys.executable, "worker_evaluate_docker_reranking.py",
            "--model_name", config.name,
            "--gpu_id", str(gpu_id),
            "--port", str(config.port),
            "--cache_path", CACHE_PATH,
            "--task-types", TASK_TYPES,
            "--dtype", config.dtype,
        ]
        if config.hf_overrides:
            cmd += ["--hf-overrides", config.hf_overrides]
        if config.chat_template_path:
            cmd += ["--chat-template-path", config.chat_template_path]
        if config.gpu_memory_utilization is not None:
            cmd += ["--gpu-memory-utilization", str(config.gpu_memory_utilization)]

    stdout_f = open(stdout_path, "w")
    stderr_f = open(stderr_path, "w")

    proc = subprocess.Popen(cmd, stdout=stdout_f, stderr=stderr_f)
    proc._stdout_f = stdout_f
    proc._stderr_f = stderr_f
    return proc


def cleanup_proc(proc: subprocess.Popen):
    if hasattr(proc, "_stdout_f"):
        proc._stdout_f.close()
    if hasattr(proc, "_stderr_f"):
        proc._stderr_f.close()


def generate_report():
    import mteb
    from mteb.models import ModelMeta

    cache = mteb.ResultCache(cache_path=CACHE_PATH)
    benchmark = mteb.get_benchmark("VN-MTEB (vie, v1)")
    reranking_tasks = [t for t in benchmark.tasks if t.metadata.type == "Reranking"]

    rows = []
    for config in MODELS:
        metas = []
        try:
            registry_meta = mteb.get_model_meta(config.name, fetch_from_hf=False)
            metas.append(registry_meta)
        except Exception:
            pass
        metas.append(resolve_model_meta_fast(config.name))
        if not metas:
            continue

        task_scores = {}
        for task in reranking_tasks:
            result = None
            for meta in metas:
                result = cache.load_task_result(task.metadata.name, meta)
                if result is not None:
                    break
            if result is None:
                continue
            for split_name, split_scores in result.scores.items():
                for score_dict in split_scores:
                    main_score = score_dict.get("main_score")
                    if main_score is not None:
                        task_scores[task.metadata.name] = main_score
                        break
                break

        if not task_scores:
            continue

        avg = sum(task_scores.values()) / len(task_scores)
        row = {
            "model": config.name,
            "map_avg": round(avg * 100, 2),
            "n_tasks": len(task_scores),
        }
        for t in reranking_tasks:
            if t.metadata.name in task_scores:
                row[t.metadata.name] = round(task_scores[t.metadata.name] * 100, 2)
        rows.append(row)

    rows.sort(key=lambda r: r.get("map_avg", 0), reverse=True)

    task_names = [t.metadata.name for t in reranking_tasks]

    print("\n" + "=" * 120)
    print("VN-MTEB RERANKING BENCHMARK RESULTS")
    print("=" * 120)
    header = f"{'#':>3} | {'Model':<45} | {'MAP avg':>8} | {'Tasks':>5}"
    for t in task_names:
        header += f" | {t:>25}"
    print(header)
    print("-" * len(header))
    for i, row in enumerate(rows, 1):
        line = f"{i:>3} | {row['model']:<45} | {row.get('map_avg', 0):>8.2f} | {row.get('n_tasks', 0):>5}"
        for t in task_names:
            val = row.get(t, "")
            line += f" | {val:>25.2f}" if val != "" else f" | {'N/A':>25}"
        print(line)
    print("=" * 120)

    csv_path = "vnmteb_reranking_results.csv"
    with open(csv_path, "w") as f:
        header_cols = ["#", "Model", "MAP_avg", "Tasks"] + task_names
        f.write(",".join(header_cols) + "\n")
        for i, row in enumerate(rows, 1):
            vals = [str(i), row["model"], str(row.get("map_avg", "")), str(row.get("n_tasks", ""))]
            for t in task_names:
                vals.append(str(row.get(t, "")))
            f.write(",".join(vals) + "\n")
    print(f"\nResults saved to {csv_path}")

    json_path = "vnmteb_reranking_results.json"
    with open(json_path, "w") as f:
        json.dump({"models": rows, "tasks": task_names}, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {json_path}")


def committed_vram(slots):
    return sum(cfg.max_vram_gb * VRAM_SAFETY_MULTIPLIER for _, cfg, _ in slots)


def main():
    gpu0_queue = deque([m for m in MODELS if m.gpu == 0])
    gpu1_queue = deque([m for m in MODELS if m.gpu == 1])

    total_models = len(gpu0_queue) + len(gpu1_queue)
    print(f"Total models: {total_models}")
    print(f"GPU 0 queue: {len(gpu0_queue)} models (budget={GPU_VRAM_BUDGET[0]}GB)")
    print(f"GPU 1 queue: {len(gpu1_queue)} models (budget={GPU_VRAM_BUDGET[1]}GB)")
    print()

    slots = {0: [], 1: []}
    tracker = {}
    completed = 0

    def try_launch(gpu_id, queue):
        if not queue:
            return False
        candidate = queue[0]
        needed = candidate.max_vram_gb * VRAM_SAFETY_MULTIPLIER
        if committed_vram(slots[gpu_id]) + needed > GPU_VRAM_BUDGET[gpu_id]:
            return False
        config = queue.popleft()
        proc = launch_worker(config, gpu_id)
        slots[gpu_id].append((proc, config, time.time()))
        print(
            f"[GPU {gpu_id}] STARTED: {config.name} (backend={config.backend}) "
            f"[{len(slots[gpu_id])} running, {committed_vram(slots[gpu_id]):.1f}/{GPU_VRAM_BUDGET[gpu_id]}GB committed]"
        )
        sys.stdout.flush()
        time.sleep(8)
        return True

    def check_done(gpu_id):
        nonlocal completed
        still_running = []
        for proc, config, start_time in slots[gpu_id]:
            ret = proc.poll()
            if ret is None:
                still_running.append((proc, config, start_time))
                continue
            elapsed = time.time() - start_time
            status = "SUCCESS" if ret == 0 else f"FAILED (exit={ret})"
            tracker[config.name] = {"status": "success" if ret == 0 else "failed", "returncode": ret, "time": elapsed}
            completed += 1
            print(f"[GPU {gpu_id}] {status}: {config.name} ({elapsed:.0f}s) [{completed}/{total_models}]")

            if ret != 0:
                stderr_path = LOG_DIR / f"{log_safe_name(config.name)}.stderr"
                if stderr_path.exists():
                    content = stderr_path.read_text()[-500:]
                    if content.strip():
                        print(f"  Last error: {content.strip()[-200:]}")

            sys.stdout.flush()
            cleanup_proc(proc)
        slots[gpu_id] = still_running

    while gpu0_queue or gpu1_queue or slots[0] or slots[1]:
        check_done(0)
        check_done(1)

        while try_launch(0, gpu0_queue):
            pass
        while try_launch(1, gpu1_queue):
            pass

        if not gpu1_queue and gpu0_queue:
            while try_launch(1, gpu0_queue):
                pass
        if not gpu0_queue and gpu1_queue:
            while try_launch(0, gpu1_queue):
                pass

        time.sleep(10)

    print(f"\nAll {total_models} models completed.")
    print()

    n_success = sum(1 for v in tracker.values() if v["status"] == "success")
    n_failed = sum(1 for v in tracker.values() if v["status"] == "failed")
    print(f"Success: {n_success}, Failed: {n_failed}")

    if n_failed > 0:
        print("\nFailed models:")
        for name, info in tracker.items():
            if info["status"] == "failed":
                print(f"  - {name} (exit={info['returncode']})")

    print("\nGenerating comparison report...")
    generate_report()


if __name__ == "__main__":
    main()
