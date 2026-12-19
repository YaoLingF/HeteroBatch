"""Audit the training work and report matched chapter-specific measurements."""

from collections import defaultdict
from statistics import geometric_mean, mean

from experiments.joint_protocol import write_json
from experiments.summarize_supplement import csvwrite


GIB = 2**30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sampled_work(epoch):
    return [(r["sample_seed"], r.get("coupled_seed"), r["nodes"], r["input_nodes"], r["sampled_edges"])
            for r in epoch["records"]]


def audit(job, raw, cache):
    """Check workload and intervention before allowing an arm into a ratio."""
    require(raw["status"] == "complete" and not raw["source_changed_during_run"], "Incomplete or changed source")
    config = raw["config"]
    chapter = job["chapter"]
    online = chapter == 3
    require(all(config[k] == job[k] for k in ("dataset", "model")), "Wrong dataset or model")
    require(config["max_batches"] == 0 and config["repeats"] == job["repeats"], "Wrong run budget")
    require(len(raw["arms"]) == len(job["variants"]) * job["repeats"], "Missing comparison arms")
    require(config["root_seed"] == int(job["command"][job["command"].index("--root-seed") + 1]),
            "Root seed differs from plan")
    if online:
        require(raw["trace"]["phases"] == job["trace"] and raw["trace_sha256"] == job["trace_sha256"],
                "Resource phases differ from plan")
        require(raw["offline_samples"] == 0 and not config["joint_chapters"]
                and config["backend"] == "direct" and config["execution_space"] == "shared",
                "C3 policy arms must share the zero-offline direct-SAGE runtime")
        constants = raw["feature_cache_constants"]
        require(constants["label_bytes"] == cache["label_bytes"]
                and constants["adjacency_cache_bytes"] == cache["adjacency_bytes"],
                "Wrong label or adjacency residency")
        require(config["feature_ceiling_gib"] == cache["feature_gib"]
                and config["policy_seed"] == int(job["command"][job["command"].index("--policy-seed") + 1]),
                "Wrong feature ceiling or policy seed")
    else:
        require(raw["supply"] == dict(alpha=0., rho=0., helper_cores=14, sample_cores=12, gather_cores=2),
                "Supply configuration changed")
        require(raw["feature_cache"]["content_bytes"] ==
                cache["label_bytes"] + cache["adjacency_bytes"] + cache["feature_rows"] * cache["width"] * 2,
                "Wrong persistent cache content")
        require(config["task"] == ("c2" if chapter == 4 else "compute") and config["variant_order"] == "cyclic",
                "Wrong fixed-supply experiment")
    trials = defaultdict(dict)
    for arm in raw["arms"]:
        variant = arm["controller"] if online else arm["variant"]["name"]
        trial = job["trial"] if online else arm["trial"]
        require(variant not in trials[trial], "Duplicate variant")
        require(arm["status"] == "complete" and len(arm["epochs"]) == job["epochs"], "Incomplete epochs")
        trials[trial][variant] = arm
    require(len(trials) == job["repeats"], "Wrong number of paired trials")

    rows = []
    for trial, arms in trials.items():
        require(set(arms) == set(job["variants"]), "Wrong comparison variants")
        if online:
            test_policies(arms, config["validate"])
        else:
            test_fixed_variants(chapter, job["model"], arms)
        for epoch_number in range(job["epochs"]):
            epochs = [a["epochs"][epoch_number] for a in arms.values()]
            require(len({e["roots_sha256"] for e in epochs}) == 1, "Root order differs within a comparison")
            batches = (cache["train_nodes"] + 1023) // 1024
            steps = (epoch_number + 1 if online else max(1, epoch_number)) * batches
            for variant, epoch in zip(arms, epochs):
                require(epoch["nodes"] == cache["train_nodes"] and epoch["batches"] == batches
                        and epoch["adam_steps"] == [steps] and len(epoch["records"]) == batches,
                        "Root count, batches or Adam updates differ")
                if online:
                    phase = job["trace"][epoch_number]
                    require(all(epoch[k] == phase[k] for k in ("cores", "feature_gib")),
                            "Runtime allocation differs from the trace")
                else:
                    require(epoch["cores"] == 14 and all(r["mode"] == "cpu" and r["rho"] == 0.
                            for r in epoch["records"]), "A fixed-supply arm changed route")
                    if chapter == 4 and not variant.endswith("-off"):
                        require(all(r["cache_hits"] + r["cache_uva_misses"] == r["cold_rows"]
                                    for r in epoch["records"]), "Dynamic-cache counters do not cover the cold requests")
            if not online:
                by_window = {}
                for arm, epoch in zip(arms.values(), epochs):
                    window = arm["variant"]["window"]
                    work = sampled_work(epoch)
                    require(by_window.setdefault(window, work) == work,
                            "Sample keys or work shapes differ within the same window")
        for position, (variant, arm) in enumerate(arms.items(), start=1):
            epochs = arm["epochs"] if online else arm["epochs"][1:]
            records = [r for e in epochs for r in e["records"]]
            hits = sum(r.get("cache_hits", 0) for r in records)
            misses = sum(r.get("cache_uva_misses", 0) for r in records)
            admissions = sum(r.get("cache_admitted", 0) for r in records)
            rows.append(dict(chapter=chapter, dataset=job["dataset"], model=job["model"], trial=trial,
                variant=variant, position=position, epochs=len(epochs),
                mean_epoch_seconds=mean(e["seconds"] for e in epochs), net_seconds=arm.get("net_seconds"),
                peak_allocated_gib=max(e["gpu_peak_allocated"] for e in epochs) / GIB,
                peak_reserved_gib=max(e["gpu_peak_reserved"] for e in epochs) / GIB,
                online_updates=len(arm.get("updates", [])), validation_accuracy=arm.get("validation", {}).get("accuracy"),
                gpu_sampling_fraction=sum(r["mode"] == "gpu" for r in records) / len(records),
                mean_host_input_wait_ms=mean(r["host_input_wait_ms"] for r in records),
                cold_rows=sum(r["cold_rows"] for r in records), cache_hits=hits, cache_misses=misses,
                dynamic_hit_rate=hits / (hits + misses) if hits + misses else None,
                admissions=admissions, logical_value_write_mib=admissions * 2 * cache["width"] / 2**20,
                observed_id_bytes=sum(r.get("cache_observe_id_bytes", 0) for r in records),
                private_reclaim_events=sum(e.get("private_reclaim_events", 0) for e in epochs),
                normalizer_invocations=arm.get("normalizer_invocations", 0)))
    return rows


def test_policies(arms, validate):
    require(len({(a["model_cpu_rng_sha256"], a["model_cuda_rng_sha256"])
                 for a in arms.values()}) == 1, "Model RNG differs before the arms")
    active = arms["ppo-resource"]
    frozen = arms["ppo-resource-frozen"]
    require(active["initial_policy_digest"] == frozen["initial_policy_digest"]
            == frozen["final_policy_digest"] and active["policy_learning_enabled"]
            and not frozen["policy_learning_enabled"] and not frozen["updates"],
            "Frozen control differs before the learning switch")
    require(active["updates"] and active["final_policy_digest"] != active["initial_policy_digest"]
            and any(w["choice"]["version"] > 0 for e in active["epochs"] for w in e["windows"]),
            "Updated PPO was never used for decisions")
    if validate:
        require(all(0 <= a["validation"]["accuracy"] <= 1 for a in arms.values()), "Missing PA evaluation")


def test_fixed_variants(chapter, model, arms):
    initial = next(iter(arms.values()))["initial_parameters_sha256"]
    require(all(a["initial_parameters_sha256"] == initial for a in arms.values()),
            "Initial model weights differ")
    if chapter == 4:
        for name, arm in arms.items():
            window, mode = name.split("-")
            spec = arm["variant"]
            require(spec["cache"] == mode and spec["window"] == int(window[1:])
                    and spec["backend"] == "direct" and not spec["pool"], "Changed C4 path")
            require(arm["reservation"]["dynamic_bytes"] == (0 if mode == "off" else 256 * 2**20),
                    "Wrong dynamic cache reservation")
        require(arms["W16-all"]["reservation"] == arms["W16-future"]["reservation"],
                "Admission controls use different reservations")
    else:
        native = arms["native"]["variant"]
        require(native["backend"] == "native" and not native["pool"], "Wrong native compute control")
        require(all(a["variant"]["window"] == 1 and a["variant"]["cache"] == "off"
                    for a in arms.values()), "C5 changed sampling or cache policy")
        if model == "gcn":
            design = arms["guarded-pool-reclaim"]["variant"]
            require(design["backend"] == "guarded" and design["pool"] and design["reclaim"],
                    "GCN optimized path is inactive")
        elif model == "gat":
            normalizer = arms["normalizer"]
            require(normalizer["variant"]["model_variant"] == "normalizer"
                    and normalizer["normalizer_invocations"] == 3 * sum(e["batches"] for e in normalizer["epochs"]),
                    "GAT normalizer was not exercised")
        else:
            require(arms["direct"]["variant"]["backend"] == "direct"
                    and all(r.get("direct_first_layer") for e in arms["direct"]["epochs"] for r in e["records"]),
                    "SAGE first layer never took the direct path")


def contrasts(chapter, variants):
    if chapter == 3:
        return [(variant, "ppo-resource") for variant in
                ("ppo-resource-frozen", "linucb-memory", "fixed-cpu-shared")]
    if chapter == 4:
        return [("W16-all", "W16-future"), ("W16-off", "W16-future"),
                ("W1-off", "W16-future"), ("W1-off", "W16-off"), ("W1-off", "W1-future")]
    return [("native", next(name for name in variants if name != "native"))]


def summarize(directory, protocol, state):
    rows = [row for job in state["jobs"].values() if job["status"] == "complete" for row in job["rows"]]
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["chapter"], row["dataset"], row["model"])
        grouped[key][row["trial"]][row["variant"]] = row
    comparisons = []
    for (chapter, dataset, model), trials in sorted(grouped.items()):
        for baseline, method in contrasts(chapter, next(iter(trials.values()))):
            paired = [(arms[baseline], arms[method]) for _, arms in sorted(trials.items())]
            field = "net_seconds" if chapter == 3 else "mean_epoch_seconds"
            ratios = [before[field] / after[field] for before, after in paired]
            memory = [before["peak_allocated_gib"] - after["peak_allocated_gib"] for before, after in paired]
            reduction = [100 * (1 - after["admissions"] / before["admissions"]) for before, after in paired
                         if before["admissions"] and after["cache_hits"] + after["cache_misses"]]
            comparisons.append(dict(chapter=chapter, dataset=dataset, model=model, baseline=baseline, method=method,
                time_field=field, pairs=len(ratios), time_ratios=ratios, geometric_mean=geometric_mean(ratios),
                min_ratio=min(ratios), max_ratio=max(ratios), faster_pairs=sum(r > 1 for r in ratios),
                allocated_saved_gib=mean(memory), per_pair_allocated_saved_gib=memory,
                admission_reduction_pct=mean(reduction) if reduction else None))

    out = directory / "summary"
    out.mkdir(exist_ok=True)
    csvwrite(out / "runs.csv", rows)
    csvwrite(out / "comparisons.csv", comparisons)
    failures = [dict(job=name, error=record.get("error"), out=record["out"])
                for name, record in state["jobs"].items() if record["status"] == "failed"]
    write_json(out / "summary.json", dict(status=state["status"], completed_jobs=state["completed_jobs"],
        planned_jobs=len(protocol["jobs"]), measured_arms=len(rows), comparisons=comparisons, failures=failures))
    lines = ["# 三章独立消融", "",
        f"完成 {state['completed_jobs']}/{len(protocol['jobs'])} 项进程任务，已核对 {len(rows)} 条训练路径。", "",
        f"缓存内容上限 {protocol['cache_gib']} GiB，根向外 fanout 为 {protocol['fanouts']}，batch size 为 1024。"
        " UK 与 Twitter 测量吞吐，真实标签的 PA 另有策略末点评价。", "",
        "- 第 3 章在 PA 和 UK 的 GraphSAGE 上交替切换可用 CPU 核数与特征容量。"
        "在线 PPO、同架构冻结 PPO、LinUCB 与固定 CPU 供给共用资源轨迹。"
        "从随机初始化开始，8 个有用轮次、资源迁移和策略开销计入净时间。",
        "- 第 4 章固定 CPU 供给和 direct SAGE，比较 W1/W16 的静态与引用准入路径。"
        "W16 的 all 与 future 保持相同 256 MiB 动态区和引用感知替换，改变准入条件。",
        "- 第 5 章固定 CPU 供给、W1 和静态缓存。逐模型比较原生计算与 direct SAGE、"
        "GCN 独占规范化及输入池回收、GAT 归一化融合。",
        "- 第 4、5 章每臂 5 轮，预热后重置参数和 Adam，取后 4 轮均值。"
        " 同窗口核对逐批采样键和子图形状。动态写入量来自逻辑准入计数，峰值使用 Torch allocated。",
        "- 每项计划 3 组独立配对，展示观察范围和全部符号。", "",
        "| 章 | 图 / 模型 | 对照 → 方法 | 次数 | 对照时间 / 方法时间 | 配对范围 | allocated 减少/GiB | 准入量减少/% |",
        "|---|---|---|---:|---:|---:|---:|---:|"]
    for c in comparisons:
        reduction = c["admission_reduction_pct"]
        lines.append(f"| {c['chapter']} | {c['dataset']} / {c['model']} |"
            f" {c['baseline']} → {c['method']} | {c['pairs']} | {c['geometric_mean']:.3f}× |"
            f" {c['min_ratio']:.3f}–{c['max_ratio']:.3f} | {c['allocated_saved_gib']:+.3f} |"
            f" {f'{reduction:+.1f}' if reduction is not None else '—'} |")
    lines.extend(["", "第 3 章的冻结比较衡量在线更新增量，另两项衡量完整策略相对真实控制器的速度。"
        " 第 4 章的 all 比较衡量门控，静态比较衡量动态路径的端到端净值。"
        " 第 5 章保留速度和显存的各自方向。原 15 GiB 累加实验可继续用于检查固定资源下的组合实效。"])
    if failures:
        lines.extend(["", "## 失败记录", ""])
        lines.extend(f"- {record['job']} · {record['error']}" for record in failures)
    temporary = out / "REPORT.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(out / "REPORT.md")
