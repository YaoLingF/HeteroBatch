"""Run matched chapter ablations without changing the combined benchmark."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from experiments.chapter_ablation_summary import audit, summarize
from experiments.joint_protocol import cache_spec, file_sha, validate_command, write_json
from experiments.joint_suite import environment, freeze
from experiments.supplement_suite import previous_child_is_running, stop_child
from thesisgnn.paths import RESOURCES, WORKSPACE, data_root


DATASETS = ("ogbn-papers100M", "uk", "twitter")
PPO_CONTROLS = ("ppo-resource", "ppo-resource-frozen", "linucb-memory", "fixed-cpu-shared")
CACHE_VARIANTS = ("W1-off", "W1-future", "W16-off", "W16-all", "W16-future")
COMPUTE_VARIANTS = {"sage": "direct", "gcn": "guarded-pool-reclaim", "gat": "normalizer"}
CACHE_GIB = 15
REPEATS = 3
CONTROL_ORDERS = ((0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 0, 1))


def plan(directory):
    source = directory / "source"
    freeze(source)
    python = str(WORKSPACE / "envs/morph/bin/python")
    prepared = data_root().resolve()
    caches = {}
    for dataset in DATASETS:
        data = prepared / (dataset + ".cache")
        caches[dataset] = cache_spec(data, CACHE_GIB)
        caches[dataset]["train_nodes"] = int(np.load(data / "train_idx.npy", mmap_mode="r").size)
    jobs = []

    def add(chapter, dataset, model, variants, epochs, arguments, trial=None):
        name = f"c{chapter}-{dataset}-{model}" + (f"-r{trial}" if trial is not None else "")
        target = directory / (name + ".json")
        command = [python, "-B", *arguments, "--dataset", dataset, "--model", model,
                   "--out", str(target)]
        # Both entries use the frozen project on PYTHONPATH. The adaptive
        # wrapper is resolved to its parser by validate_command.
        validate_command(command)
        jobs.append(dict(name=name, chapter=chapter, dataset=dataset, model=model,
                         variants=list(variants), epochs=epochs, trial=trial,
                         repeats=1 if chapter == 3 else REPEATS, trace=None,
                         out=str(target), command=command))

    def schedule(dataset, trial):
        capacity = caches[dataset]["feature_gib"]
        trace = directory / f"c3-{dataset}-trace.json"
        phases = [{"cores": cores, "feature_gib": feature_gib}
                  for cores, feature_gib in ((14, capacity), (2, 0.), (14, 0.), (2, capacity)) * 2]
        write_json(trace, {"phases": phases})
        indices = CONTROL_ORDERS[trial]
        if dataset == "uk":
            indices = tuple(reversed(indices))
        controls = [PPO_CONTROLS[index] for index in indices]
        arguments = [str(source / "adaptive.py"), "--trace", str(trace),
                     "--feature-ceiling-gib", str(capacity), "--execution-space", "shared",
                     "--lookahead", "16", "--score-discard", "16",
                     "--root-seed", str(245701 + trial * 1009), "--policy-seed", str(3817 + trial * 101),
                     "--controllers", *controls]
        if dataset == "ogbn-papers100M":
            arguments += ["--validate"]
        add(3, dataset, "sage", controls, len(phases), arguments, trial)
        jobs[-1]["trace"] = phases
        jobs[-1]["trace_sha256"] = file_sha(trace)

    def fixed_supply(chapter, dataset, model):
        # The C4 variants share direct SAGE, and the C5 variants share W1
        # sampling and static residency in all models.
        variants = CACHE_VARIANTS if chapter == 4 else ("native", COMPUTE_VARIANTS[model])
        arguments = [str(source / "thesisgnn/cli/chapters.py"), "--task",
                     "c2" if chapter == 4 else "compute", "--cache-gib", str(CACHE_GIB),
                     "--epochs", "5", "--repeats", str(REPEATS), "--root-seed", "256701",
                     "--variant-order", "cyclic", "--variants", *variants]
        if chapter == 4:
            arguments += ["--c2-cache-modes", "off", "future", "all"]
        elif model == "gcn":
            arguments += ["--pool-reclaim"]
        elif model == "gat":
            arguments += ["--gat-normalizer"]
        add(chapter, dataset, model, variants, 5, arguments)

    # Interleave initial representative cases so each chapter reports early.
    fixed_supply(5, "ogbn-papers100M", "gat")
    fixed_supply(4, "uk", "sage")
    for dataset in DATASETS[:2]:
        schedule(dataset, 0)
    for dataset in DATASETS:
        if dataset != "uk":
            fixed_supply(4, dataset, "sage")
        for model in COMPUTE_VARIANTS:
            if (dataset, model) != ("ogbn-papers100M", "gat"):
                fixed_supply(5, dataset, model)
    for trial in range(1, REPEATS):
        for dataset in DATASETS[:2]:
            schedule(dataset, trial)
    protocol = dict(cache_gib=CACHE_GIB, fanouts=[15, 10, 5], source=str(source),
                    workspace=str(WORKSPACE), resources=str(RESOURCES), data_root=str(prepared),
                    manifest_sha256=file_sha(source / "snapshot-manifest.json"), caches=caches, jobs=jobs)
    write_json(directory / "protocol.json", protocol)
    return protocol


def verify_inputs(protocol):
    source = Path(protocol["source"])
    manifest_path = source / "snapshot-manifest.json"
    if file_sha(manifest_path) != protocol["manifest_sha256"]:
        raise ValueError("Frozen source manifest changed")
    manifest = json.loads(manifest_path.read_text())
    for group in ("source_sha256", "runtime_asset_sha256"):
        for name, digest in manifest[group].items():
            if file_sha(source / name) != digest:
                raise ValueError(f"Frozen source changed: {name}")
    for job in protocol["jobs"]:
        if job["trace"]:
            command = job["command"]
            if file_sha(command[command.index("--trace") + 1]) != job["trace_sha256"]:
                raise ValueError(f"Resource trace changed for {job['name']}")
    return manifest["source_sha256"]


def execute(directory, protocol, retry_failed):
    protocol_path = directory / "protocol.json"
    protocol_sha = file_sha(protocol_path)
    source_sha = verify_inputs(protocol)
    status_path = directory / "status.json"
    state = (json.loads(status_path.read_text()) if status_path.exists()
             else dict(protocol_sha256=protocol_sha, jobs={}, started=time.time()))
    if state["protocol_sha256"] != protocol_sha:
        raise ValueError("Protocol changed since the start of the campaign")
    for record in state["jobs"].values():
        if previous_child_is_running(record):
            raise RuntimeError(f"Child {record['pid']} is still running")
        if record["status"] == "running":
            record.update(status="failed", error="Previous coordinator interrupted")
    source = protocol["source"]
    env = environment(Path(protocol["workspace"]), False, Path(protocol["resources"]),
                      protocol["data_root"])
    env.update(PYTHONPATH=source, THESISGNN_WORKSPACE_ROOT=protocol["workspace"],
               THESISGNN_RESOURCE_ROOT=protocol["resources"], OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    state.update(status="running", pid=os.getpid(), planned_jobs=len(protocol["jobs"]))
    state.pop("ended", None)
    state.pop("error", None)

    def persist():
        state["heartbeat"] = time.time()
        state["completed_jobs"] = sum(r["status"] == "complete" for r in state["jobs"].values())
        write_json(status_path, state)

    persist()
    try:
        for job in protocol["jobs"]:
            previous = state["jobs"].get(job["name"])
            if previous and (previous["status"] == "complete" or not retry_failed):
                continue
            attempts = []
            target = Path(job["out"])
            command = list(job["command"])
            if previous:
                attempts = [*previous.get("attempts", []),
                            {key: value for key, value in previous.items() if key != "attempts"}]
                target = target.with_stem(f"{target.stem}-attempt{len(attempts) + 1}")
                command[command.index("--out") + 1] = str(target)
            record = dict(status="running", started=time.time(), out=str(target),
                          command=command, attempts=attempts)
            state["jobs"][job["name"]] = record
            persist()
            print(json.dumps(dict(job=job["name"], status="running",
                                  completed=state["completed_jobs"])), flush=True)
            child = None
            try:
                if target.exists():
                    raise FileExistsError(target)
                with target.with_suffix(".driver.log").open("x") as log:
                    child = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    record["pid"] = child.pid
                    persist()
                    while True:
                        try:
                            code = child.wait(timeout=20)
                            break
                        except subprocess.TimeoutExpired:
                            persist()
                if code:
                    raise RuntimeError(f"Child exited with {code}; see {target.with_suffix('.driver.log')}")
                raw = json.loads(target.read_text())
                if raw["source_sha256"] != source_sha:
                    raise ValueError("Measured source differs from the frozen plan")
                rows = audit(job, raw, protocol["caches"][job["dataset"]])
                del raw
                record.update(status="complete", sha256=file_sha(target), rows=rows)
            except Exception as error:
                record.update(status="failed", error=str(error))
                if child is not None and child.poll() is None:
                    stop_child(child)
            finally:
                record["ended"] = time.time()
                persist()
            print(json.dumps(dict(job=job["name"], status=record["status"],
                                  seconds=record["ended"] - record["started"],
                                  error=record.get("error"))), flush=True)
            summarize(directory, protocol, state)
        if file_sha(protocol_path) != protocol_sha:
            raise ValueError("Protocol changed during the campaign")
        verify_inputs(protocol)
        for record in state["jobs"].values():
            if record["status"] == "complete" and file_sha(record["out"]) != record["sha256"]:
                raise ValueError(f"Result changed: {record['out']}")
        state.update(status="complete" if state["completed_jobs"] == len(protocol["jobs"]) else "partial",
                     ended=time.time())
        persist()
        summarize(directory, protocol, state)
        print(json.dumps(dict(status=state["status"], completed_jobs=state["completed_jobs"])), flush=True)
        return int(state["status"] != "complete")
    except BaseException as error:
        state.update(status="interrupted", error=repr(error), ended=time.time())
        persist()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "campaign.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = directory / "protocol.json"
        protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else plan(directory)
        print(json.dumps(dict(campaign=str(directory), planned_jobs=len(protocol["jobs"]),
                              trained_arms=sum(len(j["variants"]) * j["repeats"] for j in protocol["jobs"]),
                              execute=args.execute)), flush=True)
        return execute(directory, protocol, args.retry_failed) if args.execute else 0


if __name__ == "__main__":
    raise SystemExit(main())
