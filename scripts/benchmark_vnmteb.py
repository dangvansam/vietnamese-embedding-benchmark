import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    name: str
    gpu: int
    batch_size: int
    loading_method: str = "auto"
    max_vram_gb: float = 0
    use_docker: bool = False
    port: int = 0


MODELS = [
    ModelConfig("Qwen/Qwen3-Embedding-4B", gpu=1, batch_size=16, max_vram_gb=7.7),

    ModelConfig("Qwen/Qwen3-Embedding-0.6B", gpu=0, batch_size=32, max_vram_gb=1.1),
    ModelConfig("intfloat/multilingual-e5-large-instruct", gpu=0, batch_size=32, max_vram_gb=1.1),
    ModelConfig("BAAI/bge-m3", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("Snowflake/snowflake-arctic-embed-l-v2.0", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("Snowflake/snowflake-arctic-embed-m-v2.0", gpu=0, batch_size=32, max_vram_gb=1.2),
    ModelConfig("AITeamVN/Vietnamese_Embedding", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("AITeamVN/Vietnamese_Embedding_v2", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("GreenNode/GreenNode-Embedding-Large-VN-V1", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1", gpu=0, batch_size=32, max_vram_gb=2.2),
    ModelConfig("Alibaba-NLP/gte-multilingual-base", gpu=0, batch_size=64, max_vram_gb=0.6),
    ModelConfig("google/embeddinggemma-300m", gpu=0, batch_size=64, max_vram_gb=1.2),
    ModelConfig("huyydangg/DEk21_hcmute_embedding", gpu=0, batch_size=64, max_vram_gb=0.4),
    ModelConfig("keepitreal/vietnamese-sbert", gpu=0, batch_size=64, max_vram_gb=0.5),
    ModelConfig("dangvantuan/vietnamese-document-embedding", gpu=0, batch_size=64, max_vram_gb=0.5),
    ModelConfig("dangvantuan/vietnamese-embedding", gpu=0, batch_size=64, max_vram_gb=0.5),
    ModelConfig("mainguyen9/vietlegal-harrier-0.6b", gpu=0, batch_size=32, max_vram_gb=1.2),
    ModelConfig("aisingapore/SEA-LION-E5-Embedding-600M", gpu=0, batch_size=32, max_vram_gb=1.2),
    ModelConfig("microsoft/harrier-oss-v1-0.6b", gpu=0, batch_size=32, max_vram_gb=1.2),
]

CACHE_PATH = ".cache/mteb"
LOG_DIR = Path("logs/vnmteb")
MAX_CORPUS_SIZE = 200000
TASK_TYPES = "Retrieval"

# VRAM budget per GPU used for scheduling (usable headroom, GB), and a safety
# multiplier applied to each model's static max_vram_gb estimate to account for
# activation/batch spikes seen during actual retrieval corpus encoding.
GPU_VRAM_BUDGET = {0: 20.0, 1: 85.0}
VRAM_SAFETY_MULTIPLIER = 5.0


def log_safe_name(model_name: str) -> str:
    return model_name.replace("/", "__")


def launch_worker(config: ModelConfig, gpu_id: int) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    safe = log_safe_name(config.name)
    stdout_path = LOG_DIR / f"{safe}.stdout"
    stderr_path = LOG_DIR / f"{safe}.stderr"

    if config.use_docker:
        cmd = [
            sys.executable, "worker_evaluate_docker.py",
            "--model_name", config.name,
            "--gpu_id", str(gpu_id),
            "--port", str(config.port),
            "--batch_size", str(config.batch_size),
            "--cache_path", CACHE_PATH,
            "--max_corpus_size", str(MAX_CORPUS_SIZE),
            "--task-types", TASK_TYPES,
        ]
    else:
        cmd = [
            sys.executable, "worker_evaluate.py",
            "--model_name", config.name,
            "--gpu_id", str(gpu_id),
            "--batch_size", str(config.batch_size),
            "--cache_path", CACHE_PATH,
            "--loading_method", config.loading_method,
            "--max_corpus_size", str(MAX_CORPUS_SIZE),
            "--task-types", TASK_TYPES,
        ]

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
    task_type_map = {}
    for task in benchmark.tasks:
        task_type_map[task.metadata.name] = task.metadata.type

    rows = []
    for config in MODELS:
        metas = []
        try:
            metas.append(ModelMeta.from_hub(config.name))
        except Exception:
            pass
        try:
            registry_meta = mteb.get_model_meta(config.name)
            if not any(m.revision == registry_meta.revision for m in metas):
                metas.append(registry_meta)
        except Exception:
            pass
        if not metas:
            continue

        task_type_scores = {}
        all_scores = []
        seen_task_names = set()

        for task in benchmark.tasks:
            result = None
            for meta in metas:
                result = cache.load_task_result(task.metadata.name, meta)
                if result is not None:
                    break
            if result is None or task.metadata.name in seen_task_names:
                continue
            seen_task_names.add(task.metadata.name)
            for split_name, split_scores in result.scores.items():
                for score_dict in split_scores:
                    main_score = score_dict.get("main_score")
                    if main_score is not None:
                        task_type = task_type_map.get(task.metadata.name, "unknown")
                        if task_type not in task_type_scores:
                            task_type_scores[task_type] = []
                        task_type_scores[task_type].append(main_score)
                        all_scores.append(main_score)

        if not all_scores:
            continue

        row = {
            "model": config.name,
            "overall": round(sum(all_scores) / len(all_scores) * 100, 2),
            "n_tasks": len(all_scores),
        }
        for tt, scores in sorted(task_type_scores.items()):
            row[tt] = round(sum(scores) / len(scores) * 100, 2)
        rows.append(row)

    rows.sort(key=lambda r: r.get("Retrieval", r.get("overall", 0)), reverse=True)

    all_types = set()
    for r in rows:
        all_types.update(k for k in r if k not in ("model", "overall", "n_tasks"))
    all_types = sorted(all_types)

    header_cols = ["#", "Model", "Overall", "Tasks"] + all_types
    print("\n" + "=" * 120)
    print("VN-MTEB BENCHMARK RESULTS")
    print("=" * 120)

    header = f"{'#':>3} | {'Model':<55} | {'Overall':>7} | {'Tasks':>5}"
    for tt in all_types:
        header += f" | {tt:>15}"
    print(header)
    print("-" * len(header))

    for i, row in enumerate(rows, 1):
        line = f"{i:>3} | {row['model']:<55} | {row.get('overall', 0):>7.2f} | {row.get('n_tasks', 0):>5}"
        for tt in all_types:
            val = row.get(tt, "")
            if val != "":
                line += f" | {val:>15.2f}"
            else:
                line += f" | {'N/A':>15}"
        print(line)

    print("=" * 120)

    csv_path = "vnmteb_results.csv"
    with open(csv_path, "w") as f:
        csv_header = ",".join(header_cols)
        f.write(csv_header + "\n")
        for i, row in enumerate(rows, 1):
            vals = [str(i), row["model"], str(row.get("overall", "")), str(row.get("n_tasks", ""))]
            for tt in all_types:
                vals.append(str(row.get(tt, "")))
            f.write(",".join(vals) + "\n")

    print(f"\nResults saved to {csv_path}")

    results_json = {"models": rows, "task_types": all_types}
    json_path = "vnmteb_results.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {json_path}")


def committed_vram(slots):
    return sum(cfg.max_vram_gb * VRAM_SAFETY_MULTIPLIER for _, cfg, _ in slots)


def main():
    gpu0_queue = deque([m for m in MODELS if m.gpu == 0])
    gpu1_queue = deque([m for m in MODELS if m.gpu == 1])
    queues = {0: gpu0_queue, 1: gpu1_queue}

    total_models = len(gpu0_queue) + len(gpu1_queue)
    print(f"Total models: {total_models}")
    print(f"GPU 0 queue: {len(gpu0_queue)} models (budget={GPU_VRAM_BUDGET[0]}GB)")
    print(f"GPU 1 queue: {len(gpu1_queue)} models (budget={GPU_VRAM_BUDGET[1]}GB)")
    print()

    slots = {0: [], 1: []}  # list of (proc, config, start_time) per GPU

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
            f"[GPU {gpu_id}] STARTED: {config.name} (batch={config.batch_size}) "
            f"[{len(slots[gpu_id])} running, {committed_vram(slots[gpu_id]):.1f}/{GPU_VRAM_BUDGET[gpu_id]}GB committed]"
        )
        sys.stdout.flush()
        time.sleep(8)  # stagger launches to avoid bursts overwhelming the docker daemon/driver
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

        # Overflow: once a GPU's own queue is empty, let it pull from the other
        # GPU's queue too, as long as VRAM budget allows.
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
