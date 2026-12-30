#!/usr/bin/env python3
"""
Disk-safe, single-process Harbor pilot runner for Terminal-Bench 4.1 & DeepSWE v1.1 on WSL2 Docker,
backed by Whizzfer mg2.dll (4.06 bpw EXL3-KFC + S2S-OPSD FP16 LoRA) via localhost:8094.

Imports Harbor ONCE, runs 1 task at a time, records per-task reward/tokens/timing into a resumable
JSON summary on D:, and IMMEDIATELY removes only newly pulled/built Docker images after each task
(strictly preserving every pre-existing image in base_docker_images.txt so C: never fills up!).
"""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import DatasetConfig, JobConfig
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trial.config import AgentConfig, EnvironmentConfig

BENCH_DIR = Path("/mnt/d/Repos/modelator_bench")
BASE_IMAGES_FILE = BENCH_DIR / "base_docker_images.txt"
RUNS_DIR = BENCH_DIR / "runs"

# Deterministic unbiased 10-task pilots (seed=2026, gpus=0)
PILOT_TASKS = {
    "tb41": {
        "path": BENCH_DIR / "terminal-bench" / "tasks",
        "tasks": [
            "batched-eval-parity",
            "bun-sourcemap-leak",
            "cad-model",
            "layout-config-recreation",
            "photonic-waveguide-routing",
            "protein-autointerp-disulfide",
            "retro-console-soc",
            "rs-archive-clone",
            "vf2-speedup-networkx",
            "vllm-deepseek-streaming",
        ],
    },
    "deepswe": {
        "path": BENCH_DIR / "deep-swe" / "tasks",
        "tasks": [
            "tomlkit-toml-table-converters",
            "sqlfmt-create-table-ddl-formatting",
            "sqlite-utils-safe-import-checkpoints",
            "mashumaro-flattened-dataclass-fields",
            "actionlint-action-pinning-lint",
            "dasel-html-document-format",
            "superjson-error-stack-serialization",
            "httpx-deterministic-cookie-store",
            "obsidian-linter-auto-table-of-contents",
            "dynamodb-toolbox-lazy-recursive-schemas",
        ],
    },
}


def disk_free_gb(path: str = "/mnt/c") -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def c_free_gb() -> float:
    return disk_free_gb("/mnt/c")


def safe_docker_prune(base_images: set[str], only_unused: bool = False):
    """Remove ONLY Docker containers/images created by benchmark tasks; never touch user's baseline images."""
    try:
        subprocess.run(["docker", "container", "prune", "-f"], capture_output=True, timeout=60)
        protected = set(base_images)
        # Always keep Harbor's tiny 62MB egress sidecar cached so it isn't rebuilt 20 times
        for line in subprocess.check_output(["docker", "images", "--format", "{{.ID}} {{.Repository}}"], text=True, timeout=30).splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].startswith("harbor-prebuilt"):
                protected.add(parts[0])
        if only_unused:
            # Protect images used by any currently existing container (including sibling benchmark task)
            cids = subprocess.check_output(["docker", "ps", "-aq"], text=True, timeout=30).splitlines()
            if cids:
                insp = subprocess.check_output(
                    ["docker", "inspect", "--format", "{{.Image}}", *cids], text=True, timeout=30
                ).splitlines()
                for full_id in insp:
                    h = full_id.strip().replace("sha256:", "")
                    if h:
                        protected.add(h[:12])
                        protected.add(h)
            # Also protect images created within the last 5 minutes (may belong to a sibling build)
            now = time.time()
            fmt_out = subprocess.check_output(
                ["docker", "images", "--format", "{{.ID}} {{.CreatedAt}}"], text=True, timeout=30
            ).splitlines()
            for line in fmt_out:
                parts = line.strip().split()
                if not parts:
                    continue
                iid = parts[0]
                if iid in protected:
                    continue
                try:
                    ts = subprocess.check_output(
                        ["docker", "inspect", "--format", "{{.Created}}", iid], text=True, timeout=15
                    ).strip()
                    # ISO timestamp prefix YYYY-MM-DDTHH:MM:SS
                    from datetime import datetime, timezone
                    dt = datetime.fromisoformat(ts[:19]).replace(tzinfo=timezone.utc)
                    if (now - dt.timestamp()) < 300:
                        protected.add(iid)
                except Exception:
                    protected.add(iid)

        cur = subprocess.check_output(["docker", "images", "-q"], text=True, timeout=30).splitlines()
        new_imgs = sorted({x.strip() for x in cur if x.strip() and x.strip() not in protected})
        if new_imgs:
            cmd = ["docker", "rmi"] if only_unused else ["docker", "rmi", "-f"]
            subprocess.run(cmd + new_imgs, capture_output=True, timeout=120)
        if only_unused:
            subprocess.run(["docker", "builder", "prune", "-af", "--filter", "until=5m"], capture_output=True, timeout=120)
        else:
            subprocess.run(["docker", "builder", "prune", "-af"], capture_output=True, timeout=120)
    except Exception as e:
        print(f"  [CLEANUP WARN] {e}", flush=True)


def extract_trial_metrics(job_dir: Path) -> dict:
    """Locate Harbor's trial result.json inside job_dir and pull reward, tokens, and exception."""
    trial_results = sorted(job_dir.glob("*/result.json"))
    if not trial_results:
        job_res = job_dir / "result.json"
        if job_res.exists():
            d = json.loads(job_res.read_text(encoding="utf-8"))
            return {"reward": None, "passed": False, "error": f"no trial result.json; job={str(d)[:200]}"}
        return {"reward": None, "passed": False, "error": "missing result.json"}

    tr = json.loads(trial_results[0].read_text(encoding="utf-8"))
    ver = tr.get("verifier_result") or {}
    rewards = ver.get("rewards") or {}
    reward_val = None
    if isinstance(rewards, dict) and rewards:
        if "reward" in rewards:
            reward_val = rewards["reward"]
        else:
            vals = [v for v in rewards.values() if isinstance(v, (int, float))]
            reward_val = vals[0] if vals else None
    passed = bool(reward_val is not None and float(reward_val) >= 0.999)

    ar = tr.get("agent_result") or {}
    exc = tr.get("exception_info") or {}
    err_msg = None
    if exc:
        err_msg = f"{exc.get('exception_type')}: {str(exc.get('exception_message', ''))[:180]}"

    return {
        "reward": reward_val,
        "rewards": rewards,
        "passed": passed,
        "n_input_tokens": ar.get("n_input_tokens") or 0,
        "n_output_tokens": ar.get("n_output_tokens") or 0,
        "n_cache_tokens": ar.get("n_cache_tokens") or 0,
        "error": err_msg,
        "trial_dir": str(trial_results[0].parent),
    }


async def run_one_task(suite: str, dataset_path: Path, task_id: str, model_id: str, effort: str,
                       agent_timeout: float, max_turns: int, tag: str,
                       base_url: str = "http://127.0.0.1:8094/v1",
                       max_input_tokens: int = 88000,
                       jobs_dir: Path | None = None) -> dict:
    # Prefer fast Linux ext4 single-task staging dir when available (avoids 9P scan blocking!)
    staged = Path("/mnt/docker_bench/tasks_single") / suite / task_id
    eff_dataset_path = staged if (staged / task_id).is_dir() else dataset_path
    eff_jobs_dir = jobs_dir if jobs_dir is not None else RUNS_DIR
    job_name = f"{suite}_{tag}_{task_id}"
    job_dir = eff_jobs_dir / job_name
    if job_dir.exists():
        await asyncio.to_thread(shutil.rmtree, job_dir, True)

    agent_kwargs = {
        "reasoning_effort": effort,
        "temperature": 1.0,
        "model_info": {
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": 16384,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "cache_read_input_token_cost": 0.0,
            "cache_creation_input_token_cost": 0.0,
        },
        "llm_kwargs": {
            "top_p": 0.95,
            "timeout": 1200,
            "extra_body": {"top_k": 64},
        },
    }
    if max_turns and max_turns > 0:
        agent_kwargs["max_turns"] = max_turns

    cfg = JobConfig(
        job_name=job_name,
        jobs_dir=eff_jobs_dir,
        n_samples=1,
        n_concurrent_trials=1,
        quiet=True,
        environment=EnvironmentConfig(delete=True),
        agents=[
            AgentConfig(
                name="terminus-2",
                model_name=f"openai/{model_id}",
                base_url=base_url,
                model_api_format=ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
                override_timeout_sec=agent_timeout,
                kwargs=agent_kwargs,
            )
        ],
        datasets=[
            DatasetConfig(
                path=eff_dataset_path,
                task_names=[task_id],
            )
        ],
    )

    t0 = time.perf_counter()
    run_err = None
    try:
        job = await Job.create(cfg)
        await job.run()
    except Exception as e:
        run_err = f"{type(e).__name__}: {str(e)[:220]}"
    dt = time.perf_counter() - t0

    m = extract_trial_metrics(job_dir)
    if run_err and not m.get("error"):
        m["error"] = run_err
    m["task_id"] = task_id
    m["elapsed_sec"] = round(dt, 1)
    return m


async def main_async(args):
    os.environ["OPENAI_API_KEY"] = "local-mg2"
    isolated_docker = bool(args.docker_host)
    if isolated_docker:
        os.environ["DOCKER_HOST"] = args.docker_host
        base_images = set()  # Dedicated benchmark daemon has zero user images
        disk_path = args.disk_path or "/mnt/docker_bench"
    else:
        base_images = set()
        if BASE_IMAGES_FILE.exists():
            base_images = {x.strip() for x in BASE_IMAGES_FILE.read_text().splitlines() if x.strip()}
        disk_path = args.disk_path or "/mnt/c"

    suites = ["deepswe", "tb41"] if args.suite == "both" else [args.suite]
    print(
        f"[PILOT] Suites={suites} | model={args.model_id} | url={args.base_url} | effort={args.effort} | "
        f"concurrency={args.concurrency} | timeout={args.timeout}s | max_in={args.max_input_tokens} | "
        f"docker_host={args.docker_host or 'default'} | disk={disk_path}({disk_free_gb(disk_path):.2f} GB free)",
        flush=True,
    )

    summaries = {}
    sum_paths = {}
    per_suite_items = {su: [] for su in suites}
    ext4_jobs_dir = Path("/mnt/docker_bench/runs_tmp") if (isolated_docker and Path("/mnt/docker_bench/runs_tmp").is_dir()) else RUNS_DIR
    for su in suites:
        spec = PILOT_TASKS[su]
        tlist = spec["tasks"][:args.limit] if args.limit > 0 else list(spec["tasks"])
        sp = RUNS_DIR / f"{su}_{args.tag}_summary.json"
        sum_paths[su] = sp
        if sp.exists() and not args.force:
            summaries[su] = json.loads(sp.read_text(encoding="utf-8"))
        else:
            summaries[su] = {"suite": su, "tag": args.tag, "model_id": args.model_id, "effort": args.effort, "tasks": {}}
        for idx, tid in enumerate(tlist, 1):
            r = summaries[su]["tasks"].get(tid)
            if r is not None and not args.force and not (r.get("reward") is None and (r.get("n_input_tokens") or 0) == 0):
                print(f"[{su}:{idx:2d}/{len(tlist)}] [CACHE] {tid:40s} | pass={r['passed']} reward={r['reward']} | out_tok={r['n_output_tokens']} | {r['elapsed_sec']}s", flush=True)
            else:
                per_suite_items[su].append((su, spec["path"], idx, len(tlist), tid))

    # Interleave suites (deepswe / tb41) so AWS ECR pulls are spread out and never burst-limited
    work_items = []
    max_len = max((len(v) for v in per_suite_items.values()), default=0)
    for k in range(max_len):
        for su in suites:
            if k < len(per_suite_items[su]):
                work_items.append(per_suite_items[su][k])

    if args.concurrency <= 1:
        for su, spath, idx, tot, tid in work_items:
            cf = disk_free_gb(disk_path)
            if cf < 2.5:
                print(f"[ABORT] {disk_path} free space too low ({cf:.2f} GB < 2.5 GB); stopping safely.", flush=True)
                break

            print(f"\n[{su}:{idx:2d}/{tot}] Starting {su}/{tid} (disk_free={cf:.2f} GB)...", flush=True)
            res = await run_one_task(
                su, spath, tid, args.model_id, args.effort,
                args.timeout, args.max_turns, args.tag,
                base_url=args.base_url, max_input_tokens=args.max_input_tokens,
            )
            safe_docker_prune(base_images, only_unused=False)
            cf_after = disk_free_gb(disk_path)
            res["disk_free_gb_after"] = round(cf_after, 2)
            summaries[su]["tasks"][tid] = res
            sum_paths[su].write_text(json.dumps(summaries[su], indent=2), encoding="utf-8")

            done_list = list(summaries[su]["tasks"].values())
            n_pass = sum(1 for x in done_list if x["passed"])
            status = "PASS" if res["passed"] else "FAIL"
            cache_pct = 100.0 * res["n_cache_tokens"] / max(1, res["n_input_tokens"])
            print(
                f"[{su}:{idx:2d}/{tot}] {status:4s} {tid:40s} | reward={res['reward']} | "
                f"in={res['n_input_tokens']} (cache={cache_pct:.0f}%) out={res['n_output_tokens']} | "
                f"{res['elapsed_sec']:.1f}s | {su}={n_pass}/{len(done_list)} | free={cf_after:.2f} GB"
                + (f" | err={res['error']}" if res.get("error") else ""),
                flush=True,
            )
    else:
        HEAVY_TASKS = set() if isolated_docker else {"layout-config-recreation", "vllm-deepseek-streaming"}
        light_pending = [w for w in work_items if w[4] not in HEAVY_TASKS]
        heavy_pending = [w for w in work_items if w[4] in HEAVY_TASKS]

        state_lock = asyncio.Lock()
        docker_lock = asyncio.Lock()
        ecr_pace_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.concurrency)
        active = {"count": 0}
        aborted = {"flag": False}
        min_slot_gb = 6.0 if isolated_docker else 4.5

        async def worker(su: str, spath: Path, idx: int, tot: int, tid: str):
            async with sem:
                while True:
                    if aborted["flag"]:
                        return
                    cf = disk_free_gb(disk_path)
                    if active["count"] == 0:
                        if cf < 2.5:
                            print(f"[ABORT] {disk_path} free space too low ({cf:.2f} GB < 2.5 GB); stopping safely.", flush=True)
                            aborted["flag"] = True
                            return
                        break
                    if cf >= min_slot_gb:
                        break
                    print(f"[{su}:{idx:2d}/{tot}] Waiting for {disk_path} space before {tid} ({cf:.2f} GB < {min_slot_gb} GB, active={active['count']})...", flush=True)
                    await asyncio.sleep(15)

                # Pace DeepSWE ECR image pulls (15s spacing) so public.ecr.aws never rate-limits
                if su == "deepswe":
                    async with ecr_pace_lock:
                        await asyncio.sleep(12)

                async with state_lock:
                    active["count"] += 1

                cf = disk_free_gb(disk_path)
                print(f"\n[{su}:{idx:2d}/{tot}] Starting {su}/{tid} (active={active['count']}, free={cf:.2f} GB)...", flush=True)
                res = None
                try:
                    for attempt in range(1, 4):
                        res = await run_one_task(
                            su, spath, tid, args.model_id, args.effort,
                            args.timeout, args.max_turns, args.tag,
                            base_url=args.base_url, max_input_tokens=args.max_input_tokens,
                            jobs_dir=ext4_jobs_dir,
                        )
                        is_docker_infra = (
                            res.get("reward") is None
                            and (res.get("n_input_tokens") or 0) == 0
                            and res.get("error")
                            and ("Docker compose" in res["error"] or "Rate exceeded" in res["error"] or "toomanyrequests" in res["error"])
                        )
                        if not is_docker_infra or attempt == 3:
                            break
                        wait_s = 45 * attempt
                        print(f"[{su}:{idx:2d}/{tot}] [RETRY {attempt}/3] {tid} hit Docker/ECR pull error; waiting {wait_s}s...", flush=True)
                        await asyncio.sleep(wait_s)
                finally:
                    async with state_lock:
                        active["count"] -= 1
                        remaining_active = active["count"]
                async with docker_lock:
                    await asyncio.to_thread(safe_docker_prune, base_images, remaining_active > 0)
                cf_after = disk_free_gb(disk_path)
                res["disk_free_gb_after"] = round(cf_after, 2)
                async with state_lock:
                    summaries[su]["tasks"][tid] = res
                    sum_paths[su].write_text(json.dumps(summaries[su], indent=2), encoding="utf-8")
                    done_list = list(summaries[su]["tasks"].values())
                    n_pass = sum(1 for x in done_list if x["passed"])
                    status = "PASS" if res["passed"] else "FAIL"
                    cache_pct = 100.0 * res["n_cache_tokens"] / max(1, res["n_input_tokens"])
                    print(
                        f"[{su}:{idx:2d}/{tot}] {status:4s} {tid:40s} | reward={res['reward']} | "
                        f"in={res['n_input_tokens']} (cache={cache_pct:.0f}%) out={res['n_output_tokens']} | "
                        f"{res['elapsed_sec']:.1f}s | {su}={n_pass}/{len(done_list)} | free={cf_after:.2f} GB"
                        + (f" | err={res['error']}" if res.get("error") else ""),
                        flush=True,
                    )

        if light_pending:
            await asyncio.gather(*(worker(*w) for w in light_pending))
            safe_docker_prune(base_images, only_unused=False)

        for su, spath, idx, tot, tid in heavy_pending:
            if aborted["flag"]:
                break
            cf = disk_free_gb(disk_path)
            if cf < 2.5:
                print(f"[ABORT] {disk_path} free space too low ({cf:.2f} GB < 2.5 GB) before heavy task {tid}; stopping safely.", flush=True)
                break
            print(f"\n[{su}:{idx:2d}/{tot}] Starting HEAVY solo {su}/{tid} (free={cf:.2f} GB)...", flush=True)
            res = await run_one_task(
                su, spath, tid, args.model_id, args.effort,
                args.timeout, args.max_turns, args.tag,
                base_url=args.base_url, max_input_tokens=args.max_input_tokens,
            )
            safe_docker_prune(base_images, only_unused=False)
            cf_after = disk_free_gb(disk_path)
            res["disk_free_gb_after"] = round(cf_after, 2)
            summaries[su]["tasks"][tid] = res
            sum_paths[su].write_text(json.dumps(summaries[su], indent=2), encoding="utf-8")
            done_list = list(summaries[su]["tasks"].values())
            n_pass = sum(1 for x in done_list if x["passed"])
            status = "PASS" if res["passed"] else "FAIL"
            cache_pct = 100.0 * res["n_cache_tokens"] / max(1, res["n_input_tokens"])
            print(
                f"[{su}:{idx:2d}/{tot}] {status:4s} {tid:40s} | reward={res['reward']} | "
                f"in={res['n_input_tokens']} (cache={cache_pct:.0f}%) out={res['n_output_tokens']} | "
                f"{res['elapsed_sec']:.1f}s | {su}={n_pass}/{len(done_list)} | free={cf_after:.2f} GB"
                + (f" | err={res['error']}" if res.get("error") else ""),
                flush=True,
            )

    for su in suites:
        tlist = PILOT_TASKS[su]["tasks"][:args.limit] if args.limit > 0 else list(PILOT_TASKS[su]["tasks"])
        done_list = [summaries[su]["tasks"][t] for t in tlist if t in summaries[su]["tasks"]]
        n_pass = sum(1 for x in done_list if x["passed"])
        tot_out = sum(x["n_output_tokens"] for x in done_list)
        tot_in = sum(x["n_input_tokens"] for x in done_list)
        tot_cache = sum(x["n_cache_tokens"] for x in done_list)
        tot_sec = sum(x["elapsed_sec"] for x in done_list)
        print("\n" + "=" * 88)
        print(f"PILOT SUMMARY [{su} / {args.tag}]: {n_pass}/{len(done_list)} ({100.0*n_pass/max(1,len(done_list)):.1f}%)")
        print(f"  Sum task-time={tot_sec/60:.1f}m | in_tok={tot_in:,} (cached={100.0*tot_cache/max(1,tot_in):.1f}%) | out_tok={tot_out:,} | free={disk_free_gb(disk_path):.2f} GB")
        print("=" * 88, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["tb41", "deepswe", "both"], required=True)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--tag", default="mg2_lora")
    ap.add_argument("--model-id", default="muse-glimmer-1.5-30b-s2s-opsd")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--base-url", default="http://127.0.0.1:8094/v1")
    ap.add_argument("--max-input-tokens", type=int, default=88000)
    ap.add_argument("--docker-host", default="")
    ap.add_argument("--disk-path", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
