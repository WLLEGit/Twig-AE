
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))
from server import (
    memory_failure,
    memory_scope,
    running_server,
    sha256,
    source_commit,
    verify_inputs,
    write_json,
)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=["a100", "gb10"], required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--models-root", type=Path)
    p.add_argument("--gap-scale", type=float)
    p.add_argument("--arrival-seed", type=int)
    p.add_argument("--sglang", type=Path, default=Path(__file__).resolve().parents[1] / "sglang")
    p.add_argument("--gpus", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.gap_scale is None:
        a.gap_scale = 2 if a.platform == "gb10" else 1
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
    b = args.bs or 2
    (d, k) = (args.depth or 8, args.topk or 4)
    default_nodes = 32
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
    (seed, cpu, log) = (198327374, None, 50 if gb else 10)
    (fraction, context) = (0.73 if gb else 0.91, 65536)
    (kv, ssm) = (79872, 48) if args.limited_cache else (262144, 160)
    if gb:
        kv, ssm = None, None
    launch = SimpleNamespace(
        family="ablation",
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
        prefix=True,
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
        "SGLANG_ENABLE_SPEC_V2": str(int(True)),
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
        env[flag] = "1"
    if compact:
        env.update(
            LTS_WY_FILLSSM="0",
            LTS_WY_RAGGED=str(int(dynamic)),
            LTS_WY_RAGGED_COMMIT=str(int(dynamic)),
            LTS_WY_RAGGED_FUSE_G1_GQK="0",
        )
    if gb:
        env["TWIG_RETAIN_SPEC_STATE"] = str(int(compact and args.limited_cache))
    if dynamic:
        cap = 256 if gb else 64
        qcap = cap
        if gb:
            (cap, qcap) = (256, 64)
        env.update(
            LTS_TREE_PRUNE="freeq",
            LTS_FREEQ_RAGGED="1",
            LTS_FREEQ_RAGGED_V4="1",
            LTS_FREEQ_SMART="0",
            LTS_ADASERVE_GRAPH="1",
            LTS_ADASERVE_MAX_Q=str(cap),
            LTS_ADASERVE_QCAP=str(qcap),
            LTS_ADASERVE_MASK_CTX=str(context),
            LTS_SKIP_EMPTY="1",
            LTS_SPLIT_MASK="0",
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
        "extra_buffer",
        "--mem-fraction-static",
        str(fraction),
        *(["--mamba-full-memory-ratio", "2.5"] if gb else []),
        "--max-running-requests",
        str(b),
        *(["--max-mamba-cache-size", str(ssm)] if ssm is not None else []),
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
    if not gb:
        command += ["--disable-piecewise-cuda-graph"]
    command += ["--enable-metrics"]
    if not gb:
        command += ["--dtype", "bfloat16", "--moe-runner-backend", "triton"]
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
    (b.profile, b.limited_cache) = (profile, limited)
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
    for stage, method, nodes, limited in [
        ("initial", "tree", 48 if a.platform == "gb10" else 96, True),
        ("budget", "adaserve", 32, True),
        ("solver", "twig", 32, True),
        ("full", "twig", 32, False),
    ]:
        points.append(
            serving_point(
                a,
                "ablation-" + stage,
                "27B" if a.platform == "gb10" else "122B-A10B",
                method,
                2,
                nodes,
                limited=limited,
            )
        )
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return points


def measure_serving(a, point, base, out):
    import requests
    from client import replay_sessions

    platform = point["configuration"]["platform"]
    trace = (
        a.workspace
        / "inputs/online"
        / a.platform
        / ("main" if a.platform == "gb10" else "r125-g10")
    )
    sources = [trace / "sessions.jsonl", trace / "schedule.jsonl"]
    schedule = [
        json.loads(line) for line in sources[1].read_text().splitlines() if line.strip()
    ]
    expected = sum((len(row["turns"]) for row in schedule))
    if expected != 320:
        raise ValueError("The load-sweep trace must contain 320 requests")
    max_turns = 20 if platform == "gb10" else None
    if max_turns is not None:
        expected = sum(min(len(row["turns"]), max_turns) for row in schedule)
    write_json(
        out / "online-provenance.json",
        dict(
            files={str(p): sha256(p) for p in sources},
            max_turns_per_session=max_turns,
            gap_scale=a.gap_scale,
            arrival_seed=a.arrival_seed,
        ),
    )
    deadline = time.monotonic() + 90
    while True:
        response = requests.post(base + "/flush_cache", json={}, timeout=30)
        if response.ok:
            break
        if response.status_code != 400 or time.monotonic() > deadline:
            response.raise_for_status()
        time.sleep(0.5)
    summary = replay_sessions(
        base_url=base,
        dataset=str(sources[0]),
        schedule=str(sources[1]),
        model=point["configuration"]["model"],
        output_dir=str(out / "run"),
        method={"ar": "V", "tree": "T", "adaserve": "A", "twig": "Ours"}[
            point["configuration"]["method"]
        ],
        request_timeout=1800 if platform == "gb10" else 600,
        max_new_cap=None if platform == "gb10" else 512,
        max_turns=max_turns,
        gap_scale=a.gap_scale,
        arrival_seed=a.arrival_seed,
    )
    if summary["errors"] or summary["successful_requests"] != expected:
        raise RuntimeError("Incomplete online replay")
    write_json(out / "online-summary.json", summary)
    return summary


def main(argv=None):
    a = parse(argv)
    points = configurations(a)
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    from run_online import prepare_public_trace

    prepare_public_trace(a, "ablation")
    checksum = verify_inputs(a.workspace, "ablation", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="ablation",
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
            with running_server(
                argv, controls, a.sglang, point["configuration"]["gpus"], out
            ) as (base, info):
                if point["configuration"]["kv"] is not None and info.get("max_total_num_tokens") != point["configuration"]["kv"]:
                    raise RuntimeError("Actual KV capacity differs from the fixed ablation capacity")
                metadata["server_info"] = info
                write_json(out / "results.json", metadata)
                metadata.update(
                    status="completed", summary=measure_serving(a, point, base, out)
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
