
import argparse
import bisect
from collections import defaultdict
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))
from server import (
    select_runtime,
    memory_failure,
    memory_scope,
    read_jsonl,
    running_server,
    sha256,
    source_commit,
    verify_inputs,
    write_json,
)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=["a100"], required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--models-root", type=Path)
    p.add_argument("--sglang", type=Path, default=Path(__file__).resolve().parents[1] / "sglang")
    p.add_argument("--gpus", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--nsys")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.sglang is None:
        p.error("Set --sglang to the patched checkout")
    a.sglang = a.sglang.resolve()
    a.workspace = a.workspace.resolve()
    a.output = a.output.resolve()
    a.models_root = (a.models_root or a.workspace / "models").resolve()
    return a


def server_configuration(args):
    gb = args.platform == "gb10"
    workspace = Path(args.workspace)
    method = args.method
    compact = method in ("twig", "ls-compact", "am-compact")
    dynamic = method == "adaserve" or compact
    b = args.bs or 4
    (d, k) = (args.depth or 8, args.topk or 4)
    default_nodes = {1: 64, 2: 64, 4: 32, 8: 16}.get(b, 16)
    n = args.nodes or default_nodes
    for name in ("bs", "depth", "topk", "nodes"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive")
    name = Path(args.model_path).name
    model = str(args.model_path)
    gpus = args.gpus
    ids = [int(v) for v in gpus.split(",")]
    if len(ids) != len(set(ids)) or min(ids) < 0:
        raise ValueError("GPU ids must be distinct and nonnegative")
    (fraction, kv, ssm) = (0.85, 16384, b + 8)
    (context, seed, log, watchdog) = (None, None, 50, 300)
    cpu = None if gb else f"{ids[0] * 8}-{ids[0] * 8 + 7}"
    if "122B" in name:
        (ssm, cpu) = (max(16, b + 8), None)
    elif gb:
        fraction = 0.82 if "27B" in name else 0.8
        (kv, ssm) = (16384 if "27B" in name else 49152, 64)
    else:
        fraction = 0.9 if "27B" in name else 0.78 if b < 4 else 0.84
        ssm = b + 8 if "27B" in name else max(64, 8 * b)
    launch = SimpleNamespace(
        family="motivation",
        platform=args.platform,
        method=method,
        model=model,
        workspace=str(workspace),
        gpus=gpus,
        batch=b,
        depth=d,
        topk=k,
        nodes=n,
        fraction=fraction,
        kv=kv,
        ssm=ssm,
        context=context,
        seed=seed,
        log_interval=log,
        watchdog=watchdog,
        prefix=False,
        precision=args.precision,
        cpu=cpu,
    )
    env = {
        "CUDA_VISIBLE_DEVICES": gpus,
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "LTS_WY": str(int(compact)),
        "LTS_KDA": str(int(False)),
        "TWIG_MAMBA2": str(int(False)),
        "LTS_WY_DEPTH": str(d),
        "TWIG_GDN_PRECISION": args.precision,
        "SGLANG_ENABLE_SPEC_V2": str(int(method not in ("ar", "tree", "ls"))),
        "LTS_SSM_PACKED": str(int(dynamic)),
        "SGLANG_DFLASH_TREE": str(int(False)),
    }
    env["CUDA_HOME"] = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    env["PATH"] = os.pathsep.join(
        [
            str(Path(sys.executable).parent),
            str(Path(env["CUDA_HOME"]) / "bin"),
            os.environ.get("PATH", ""),
        ]
    )
    for flag in (
        "LTS_BUBBLE_OPT",
        "LTS_FBREUSE",
        "LTS_PREPCAP",
        "LTS_PRESERVE",
        "LTS_TOPKREUSE",
        "LTS_EXTMETA",
    ) + ("LTS_FUSED_SELECTTOPK", "LTS_FUSED_TOPKSOFTMAX", "LTS_FUSED_OUTERTOPK"):
        env[flag] = str(int(compact))
    if compact:
        env.update(
            LTS_WY_FILLSSM="0",
            LTS_WY_RAGGED=str(int(dynamic)),
            LTS_WY_RAGGED_COMMIT=str(int(dynamic)),
            LTS_WY_RAGGED_FUSE_G1_GQK="0",
        )
    if dynamic:
        cap = 64 if gb else 128
        qcap = cap
        env.update(
            LTS_TREE_PRUNE="freeq",
            LTS_FREEQ_RAGGED="1",
            LTS_FREEQ_RAGGED_V4="1",
            LTS_FREEQ_SMART="0",
            LTS_ADASERVE_GRAPH="1",
            LTS_ADASERVE_MAX_Q=str(cap),
            LTS_ADASERVE_QCAP=str(qcap),
            LTS_ADASERVE_MASK_CTX=str(kv),
            LTS_SKIP_EMPTY="1",
            LTS_SPLIT_MASK="1",
        )
    if gb and (workspace / "deps/python3.12").is_dir():
        env["CPATH"] = str(workspace / "deps/python3.12")
    launch.env = env
    bootstrap = f"""import sys,runpy,pathlib;sys.path.insert(0,{str(args.sglang / "python")!r});import sglang;assert pathlib.Path(sglang.__file__).resolve().is_relative_to({str(args.sglang / "python")!r});runpy.run_module("sglang.launch_server",run_name="__main__",alter_sys=True)"""
    command = [
        sys.executable,
        "-c",
        bootstrap,
        "--model-path",
        model,
        "--attention-backend",
        "triton",
        "--disable-custom-all-reduce",
        "--mamba-scheduler-strategy",
        "no_buffer",
        "--mem-fraction-static",
        str(fraction),
        "--max-running-requests",
        str(b),
        "--max-mamba-cache-size",
        str(ssm),
        "--cuda-graph-bs",
        *map(str, range(1, b + 1)),
        *["--disable-cuda-graph-padding"],
        "--trust-remote-code",
        "--port",
        str(None or 30300 + ids[0]),
    ]
    if kv is not None:
        command += ["--max-total-tokens", str(kv)]
    if context is not None:
        command += ["--context-length", str(context)]
    if len(ids) != 1:
        command += ["--tp-size", str(len(ids))]
    command += ["--disable-piecewise-cuda-graph"]
    if args.profile:
        command[1:3] = ["-m", "diagnostics"]
        env.update(AE_PROFILE_FORWARD="1")
    command += ["--disable-radix-cache"]
    if seed is not None:
        command += ["--random-seed", str(seed)]
    if log != 40:
        command += ["--decode-log-interval", str(log)]
    if watchdog != 300:
        command += ["--watchdog-timeout", str(watchdog)]
    if method != "ar":
        command += [
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-draft-model-path",
            model,
        ]
        command += [
            "--speculative-num-steps",
            str(d),
            "--speculative-eagle-topk",
            str(k),
            "--speculative-num-draft-tokens",
            str(n),
        ]
    if cpu:
        command = ["taskset", "-c", cpu, *command]
    launch.command = command
    return launch


def serving_point(
    a,
    label,
    model,
    method,
    batch,
    nodes,
    dataset="mbpp",
    depth=8,
    topk=4,
    limited=False,
    precision="fast",
    profile=False,
):
    b = copy.copy(a)
    aliases = {
        "kimi": "Kimi-Linear-48B-A3B-Instruct",
        "ling": "Ling-3.0-flash",
        "nemotron": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    }
    (b.model, b.method, b.bs, b.nodes, b.depth, b.topk, b.precision) = (
        model,
        method,
        batch,
        nodes,
        depth,
        topk,
        precision,
    )
    (b.profile, b.limited_cache, b.kv_tokens) = (profile, limited, None)
    b.model_path = str(a.models_root / aliases.get(model, "Qwen3.5-" + model))
    count = (
        1
        if a.platform == "gb10"
        else {"122B-A10B": 4, "kimi": 2, "ling": 4, "nemotron": 2}.get(model, 1)
    )
    ids = a.gpus.split(",")[:count]
    if len(ids) != count or len(set(ids)) != count or any((int(v) < 0 for v in ids)):
        raise ValueError("Insufficient or invalid GPU IDs")
    b.gpus = ",".join(ids)
    if a.platform == "gb10" and limited:
        return dict(
            label=label,
            measurement="serving",
            spec=dict(
                model=model,
                method=method,
                bs=batch,
                nodes=nodes,
                dataset=dataset,
                limited=limited,
                precision=precision,
                profile=profile,
            ),
        )
    launch = server_configuration(b)
    return dict(
        label=label,
        measurement="serving",
        environment=launch.env,
        command=launch.command,
        configuration=vars(launch),
        spec=dict(
            model=model,
            method=method,
            bs=batch,
            nodes=nodes,
            dataset=dataset,
            limited=limited,
            precision=precision,
            profile=profile,
        ),
    )


def configurations(a):
    points = []
    for nodes in [8, 16, 32, 64]:
        for method in ["tree", "twig"]:
            points.append(
                serving_point(
                    a,
                    f"motivation-n{nodes}-{method}",
                    "9B",
                    method,
                    4,
                    nodes,
                    profile=True,
                )
            )
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return [select_runtime(point) for point in points]


def prepare_prompts(args, launch):
    from transformers import AutoTokenizer

    b = Path(launch.workspace)
    if args.dataset == "mbpp":
        (source, order_file) = (b / "inputs/mbpp.jsonl", b / "inputs/mbpp-order.json")
    else:
        data_root = args.data_root
        order_root = args.order_root
        source = data_root / f"{args.dataset}/{args.dataset}.jsonl"
        order_file = order_root / f"{args.dataset}.json"
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = read_jsonl(source)
    short = args.platform == "gb10" and args.method == "ar"
    count = 8
    if order_file:
        order_data = json.loads(order_file.read_text())
        if order_data.get("source_sha256", source_sha256) != source_sha256:
            raise RuntimeError("Dataset bytes do not match the recorded sample order")
        order = order_data["ordered_indices"]
    else:
        import random

        order = list(range(len(rows)))
        random.Random(0).shuffle(order)
    selected = [rows[i] for i in order[:count]]
    if len(selected) != count:
        raise ValueError("Insufficient input rows")
    tokenizer = AutoTokenizer.from_pretrained(
        launch.model, trust_remote_code=True, local_files_only=True
    )
    prompts = []
    for row in selected:
        text = row["prompt"]
        limit = 4096 if args.dataset in ("sharegpt", "cnn_dailymail") else 2048
        tokens = tokenizer(text, add_special_tokens=True).input_ids
        if len(tokens) > limit:
            text = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
        prompts.append(text)
    maximum = 256 if args.dataset == "cnn_dailymail" else 512
    if short:
        maximum //= 2
    maximum = 128
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="motivation"
        in ("shape", "alternatives", "long-generation", "motivation"),
    )
    provenance = dict(
        source=str(source),
        source_sha256=source_sha256,
        ordered_indices=order[:count],
        prompt_sha256=hashlib.sha256(
            json.dumps(prompts, ensure_ascii=False).encode()
        ).hexdigest(),
        sampling=sampling,
        requests=count,
        gb10_short_ar=short,
    )
    return (prompts, sampling, provenance)


def measure_requests(base, prompts, sampling, batch, out, phase):
    from client import concurrent_requests

    chosen = prompts[:batch] if phase == "warmup" else prompts
    (outputs, elapsed) = concurrent_requests(
        base, chosen, sampling["max_new_tokens"], batch, sampling["ignore_eos"]
    )
    if any((row["tpot_ms"] is None for row in outputs)):
        raise ValueError("Missing TPOT")
    mean = sum((row["tpot_ms"] for row in outputs)) / len(outputs)
    result = dict(
        requests=len(outputs),
        mean_tpot_ms=mean,
        decode_tok_s=1000 * batch / mean,
        completion_tokens=sum((row["completion_tokens"] for row in outputs)),
        elapsed_s=elapsed,
        phase=phase,
    )
    write_json(out / (phase + "-requests.json"), outputs)
    write_json(out / (phase + "-metrics.json"), result)
    return result


def measure_serving(a, point, base, out):
    import requests

    b = copy.copy(a)
    b.method = point["configuration"]["method"]
    b.dataset = "mbpp"
    (prompts, sampling, provenance) = prepare_prompts(
        b, SimpleNamespace(**point["configuration"])
    )
    write_json(out / "input-provenance.json", provenance)
    batch = point["configuration"]["batch"]
    measure_requests(base, prompts, sampling, batch, out, "warmup")
    requests.post(
        base + "/start_profile", json=dict(activities=["CUDA_PROFILER"]), timeout=30
    ).raise_for_status()
    result = measure_requests(base, prompts, sampling, batch, out, "measured")
    requests.post(base + "/stop_profile", json={}, timeout=30).raise_for_status()
    return result


def summarize(database):
    db = sqlite3.connect("file:" + str(database.resolve()) + "?mode=ro", uri=True)
    strings = dict(db.execute("select id, value from StringIds"))
    ranges = defaultdict(list)
    for start, end, tid, text, text_id in db.execute(
        "select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null"
    ):
        name = text or strings.get(text_id, "")
        if name.startswith(("ae.target.", "ae.draft.")):
            ranges[tid].append((start, end, name))
    for values in ranges.values():
        values.sort()
    starts = {tid: [row[0] for row in rows] for (tid, rows) in ranges.items()}
    launches = {}
    for start, tid, correlation in db.execute(
        "select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        index = bisect.bisect_right(starts.get(tid, []), start) - 1
        if index >= 0 and start <= ranges[tid][index][1]:
            interval = ranges[tid][index]
            launches[tid & ~((1 << 24) - 1), correlation] = (tid, *interval)
    (groups, frames) = (defaultdict(lambda: defaultdict(list)), {})
    (total, attributed, graph_nodes) = (0, 0, 0)
    for start, end, pid, correlation, name_id, graph_node in db.execute(
        "select start,end,globalPid,correlationId,demangledName,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        total += end - start
        if graph_node is not None:
            graph_nodes += 1
        frame = launches.get((pid, correlation))
        if frame is None:
            continue
        attributed += end - start
        groups[frame[-1]][strings[name_id]].append(end - start)
        if frame not in frames:
            frames[frame] = [start, end]
        else:
            frames[frame][0] = min(frames[frame][0], start)
            frames[frame][1] = max(frames[frame][1], end)
    if not graph_nodes or "ae.target.target_verify" not in groups:
        raise RuntimeError(
            "Need captured graph nodes and attributed target verification kernels"
        )
    summary = dict(
        total_kernel_ns=total,
        attributed_kernel_ns=attributed,
        attribution_fraction=attributed / total,
        graph_kernel_nodes=graph_nodes,
        modes={},
    )
    for mode, kernels in groups.items():
        spans = [
            end - start for (frame, (start, end)) in frames.items() if frame[-1] == mode
        ]
        summary["modes"][mode] = dict(
            forwards=len(spans),
            mean_gpu_span_ms=sum(spans) / len(spans) / 1000000.0,
            summed_kernel_ns=sum((sum(times) for times in kernels.values())),
            kernels={
                name: dict(
                    instances=len(times),
                    sum_ns=sum(times),
                    min_ns=min(times),
                    max_ns=max(times),
                )
                for (name, times) in kernels.items()
            },
        )
    db.close()
    return (summary, groups)


def analyze_profile(a):
    report = a.run / "timeline.nsys-rep"
    database = a.run / "timeline.sqlite"
    if not database.exists():
        subprocess.run(
            [
                str(a.nsys),
                "export",
                "--type",
                "sqlite",
                "--output",
                str(database),
                str(report),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    (result, groups) = summarize(database)
    result.update(
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(
            (a.run / "results.json").read_bytes()
        ).hexdigest(),
    )
    out = a.run / "attributed-profile.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2))
    for mode, kernels in groups.items():
        total = sum((sum(v) for v in kernels.values()))
        with (a.run / (mode + ".kernsum.csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "Time (%)",
                    "Total Time (ns)",
                    "Instances",
                    "Avg (ns)",
                    "Med (ns)",
                    "Min (ns)",
                    "Max (ns)",
                    "StdDev (ns)",
                    "Name",
                ]
            )
            for name, times in sorted(kernels.items(), key=lambda item: -sum(item[1])):
                times = sorted(times)
                writer.writerow(
                    [
                        100 * sum(times) / total,
                        sum(times),
                        len(times),
                        sum(times) / len(times),
                        times[len(times) // 2],
                        min(times),
                        max(times),
                        "",
                        name,
                    ]
                )
    print(
        json.dumps(
            dict(
                path=str(out),
                attribution_fraction=result["attribution_fraction"],
                modes={
                    key: {k: v for (k, v) in value.items() if k != "kernels"}
                    for (key, value) in result["modes"].items()
                },
            )
        )
    )


def main(argv=None):
    a = parse(argv)
    points = configurations(a)
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    from run_offline import prepare_public_inputs as prepare_mbpp
    from server import record_public_inputs

    prepare_mbpp(a)
    record_public_inputs(a.workspace, "motivation_share", a.platform, [a.workspace / "inputs/mbpp.jsonl", a.workspace / "inputs/mbpp-order.json"], dict())
    checksum = verify_inputs(a.workspace, "motivation_share", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="motivation_share",
        platform=a.platform,
        commit=commit,
        input_manifest_sha256=checksum,
        measured_passes=1,
        status="running",
        cases=[],
    )
    for point in points:
        out = a.output / point["label"]
        started = time.monotonic()
        error = failure = None
        print(
            json.dumps(dict(event="experiment_start", label=point["label"])), flush=True
        )
        metadata = dict(
            status="starting",
            configuration=point.get("configuration", {}),
            implementation=dict(
                head=commit,
                source=str(a.sglang / "python"),
                flags=point.get("environment", {}),
            ),
        )
        try:
            if source_commit(a.sglang) != commit:
                raise RuntimeError("Serving commit changed during sweep")
            out.mkdir()
            controls = dict(point["environment"])
            metadata["configuration"] = point["configuration"]
            metadata["implementation"]["flags"] = controls
            metadata["command"] = point["command"]
            write_json(out / "results.json", metadata)
            argv = point["command"]
            if point["spec"].get("profile"):
                nsys = (
                    a.nsys
                    or shutil.which("nsys")
                    or str(
                        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
                        / "bin/nsys"
                    )
                )
                argv = [
                    nsys,
                    "profile",
                    "--trace=cuda,nvtx",
                    "--cuda-graph-trace=node",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--capture-range=cudaProfilerApi",
                    "--capture-range-end=stop",
                    "--output",
                    str(out / "timeline"),
                    *argv,
                ]
            with running_server(
                argv, controls, a.sglang, point["configuration"]["gpus"], out, provenance=metadata["implementation"]
            ) as (base, info):
                metadata["server_info"] = info
                write_json(out / "results.json", metadata)
                metadata.update(
                    status="profiled" if point["spec"].get("profile") else "completed",
                    summary=measure_serving(a, point, base, out),
                )
        except BaseException as exc:
            error = exc
            failure = (
                None
                if isinstance(exc, (KeyboardInterrupt, SystemExit))
                else memory_failure(out / "server.log")
            )
            metadata.update(
                status="interrupted"
                if isinstance(exc, (KeyboardInterrupt, SystemExit))
                else "failed",
                error=repr(exc),
            )
        out.mkdir(parents=True, exist_ok=True)
        metadata["total_elapsed_s"] = time.monotonic() - started
        write_json(out / "results.json", metadata)
        if not error and point["spec"].get("profile"):
            analyze_profile(
                SimpleNamespace(
                    run=out,
                    nsys=a.nsys or shutil.which("nsys") or "/usr/local/cuda/bin/nsys",
                )
            )
        experiment["cases"].append(
            dict(
                label=point["label"],
                spec=point["spec"],
                result=point["label"] + "/results.json",
                sha256=sha256(out / "results.json"),
                returncode=int(error is not None),
                failure_kind=failure,
                elapsed_s=metadata["total_elapsed_s"],
            )
        )
        experiment["status"] = "failed" if error and (not failure) else "running"
        write_json(a.output / "experiment.json", experiment)
        print(
            json.dumps(
                dict(
                    event="experiment_end",
                    label=point["label"],
                    elapsed_s=metadata["total_elapsed_s"],
                    status=metadata["status"],
                )
            ),
            flush=True,
        )
        if error and (not failure):
            raise error
    experiment["status"] = "completed"
    write_json(a.output / "experiment.json", experiment)


if __name__ == "__main__":
    main()
