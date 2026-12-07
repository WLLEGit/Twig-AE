
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))
from server import (
    select_runtime,
    environment,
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
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--measure-case", help=argparse.SUPPRESS)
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
    if gb:
        raise ValueError("The recorded shape/alternative serving protocol is A100 only")
    (fraction, kv, ssm, seed, watchdog) = (0.7, 8192, 16, None, 120)
    log = 40
    launch = SimpleNamespace(
        family="quality",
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
    command += ["--disable-radix-cache"]
    if seed is not None:
        command += ["--random-seed", str(seed)]
    if log != 40:
        command += ["--decode-log-interval", str(log)]
    if watchdog != 300:
        command += ["--watchdog-timeout", str(watchdog)]
    if method in ("tree", "ls"):
        command += ["--disable-overlap-schedule"]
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


def long_configuration(args):
    gb = args.platform == "gb10"
    workspace = Path(args.workspace)
    method = args.method
    compact = method in ("twig", "ls-compact", "am-compact")
    dynamic = method == "adaserve"
    b = args.bs or 1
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
    if gb:
        raise ValueError("The recorded shape/alternative serving protocol is A100 only")
    (fraction, kv, ssm, seed, watchdog) = (0.7, 8192, 16, None, 120)
    log = 40
    launch = SimpleNamespace(
        family="long-generation",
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
    command[1:3] = ["-m", "diagnostics"]
    command += ["--disable-cuda-graph"]
    env.update(AE_PAIRED_DIAGNOSTIC="1")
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


def kernel_point(
    a, label, measurement, precision="fast", counter_batch=None, counter_method=None
):
    gpu = a.gpus.split(",")[0]
    controls = dict(
        CUDA_VISIBLE_DEVICES=gpu,
        TWIG_GDN_PRECISION=precision,
        LTS_WY_DEPTH="8",
        DYN_DEPTH="8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
    )
    return dict(
        label=label,
        measurement=measurement,
        environment=controls,
        configuration=dict(
            platform=a.platform,
            model=str(a.models_root / "Qwen3.5-9B"),
            method="twig",
            batch=counter_batch or 1,
            nodes=32,
            depth=8,
            topk=4,
            precision=precision,
            gpus=gpu,
        ),
        spec=dict(counter_batch=counter_batch, counter_method=counter_method),
    )


def configurations(a):
    points = []
    points.append(kernel_point(a, "kernel-numeric-9b", "numeric", "high"))
    for dataset in ["mbpp", "gsm8k"]:
        for method in ["tree", "twig"]:
            points.append(
                serving_point(
                    a,
                    f"quality-9b-{dataset}-{method}",
                    "9B",
                    method,
                    4,
                    32,
                    dataset=dataset,
                    precision="high",
                )
            )
    points.append(kernel_point(a, "kernel-coverage-9b", "coverage", "high"))
    point = serving_point(
        a, "long-generation-9b", "9B", "twig", 1, 32, precision="high"
    )
    point["measurement"] = "long"
    points.append(point)
    for i, p in enumerate(points):
        if p["measurement"] == "long":
            b = copy.copy(a)
            b.model = "9B"
            b.method = "twig"
            b.bs = 1
            b.nodes = 32
            b.depth = 8
            b.topk = 4
            b.precision = "high"
            b.profile = False
            b.limited_cache = False
            b.kv_tokens = None
            b.model_path = str(a.models_root / "Qwen3.5-9B")
            b.gpus = a.gpus.split(",")[0]
            launch = long_configuration(b)
            p.update(
                command=launch.command,
                environment=launch.env,
                configuration=vars(launch),
            )
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return [select_runtime(point) for point in points]


from decimal import Decimal, InvalidOperation
import re


def numeric_answer(text):
    if "####" not in text:
        return None
    match = re.match(
        "\\$?\\s*([-+]?(?:\\d[\\d,]*)(?:\\.\\d+)?)", text.rsplit("####", 1)[1].strip()
    )
    if not match:
        return None
    try:
        return Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None


def source_code(text):
    blocks = re.findall(
        "```(?:python|py)?\\s*\\n(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if blocks:
        return blocks[-1].strip()
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if re.match("^(?:def |class |import |from |@)", line):
            return "\n".join(lines[index:]).strip()
    return text.strip()


def mbpp_score(text, tests, setup=""):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("MBPP scoring requires bubblewrap isolation")
    code = source_code(text)
    prefixes = list(
        dict.fromkeys(
            [str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve())]
        )
    )
    packages = [
        str(
            Path(prefix)
            / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        )
        for prefix in prefixes
    ]
    wrapper = (
        "import resource,sys\nsys.path[:0]="
        + repr(packages)
        + "\nresource.setrlimit(resource.RLIMIT_CPU,(5,5))\nresource.setrlimit(resource.RLIMIT_AS,(1073741824,1073741824))\nresource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))\nresource.setrlimit(resource.RLIMIT_NPROC,(32,32))\nscope={}\nexec("
        + repr(setup)
        + ",scope)\nexec("
        + repr(code)
        + ",scope)\nexec("
        + repr("\n".join(tests))
        + ",scope)\n"
    )
    help_text = subprocess.check_output([bwrap, "--help"], text=True)
    bounded_tmpfs = "--size " in help_text
    command = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
        "--ro-bind",
        "/lib",
        "/lib",
        "--ro-bind",
        "/lib64",
        "/lib64",
        "--dev",
        "/dev",
    ]
    for prefix in prefixes:
        if not prefix.startswith("/usr/"):
            command += ["--ro-bind", prefix, prefix]
    if bounded_tmpfs:
        command += ["--size", "16777216"]
    command += ["--tmpfs", "/tmp", "--chdir", "/tmp"]
    for key, value in dict(
        PATH="/usr/bin:/bin",
        HOME="/tmp",
        LC_ALL="C.UTF-8",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    ).items():
        command += ["--setenv", key, value]
    command += [str(Path(sys.executable).resolve()), "-I", "-S", "-c", wrapper]
    if not bounded_tmpfs:
        manager = shutil.which("systemd-run")
        if not manager:
            raise RuntimeError(
                "Older bubblewrap requires a user memory-limited systemd scope"
            )
        command = [
            manager,
            "--user",
            "--scope",
            "--quiet",
            "--collect",
            "-p",
            "MemoryMax=1G",
            "-p",
            "MemorySwapMax=0",
            "-p",
            "TasksMax=32",
            *command,
        ]
    environment = dict(
        PATH="/usr/bin:/bin",
        HOME="/tmp",
        LC_ALL="C.UTF-8",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    import os

    for key in ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"]:
        if key in os.environ:
            environment[key] = os.environ[key]
    try:
        result = subprocess.run(
            command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return dict(
            passed=result.returncode == 0, returncode=result.returncode, timed_out=False
        )
    except subprocess.TimeoutExpired:
        return dict(passed=False, returncode=None, timed_out=True)


def validate_sandbox():
    result = mbpp_score("def answer():\n return 7", ["assert answer() == 7"])
    if not result["passed"]:
        raise RuntimeError(
            "The MBPP sandbox self-test failed. Do not score model outputs as failures."
        )


def measure_quality(base, prompts, sampling, tasks, batch, dataset, output):
    import requests

    if len(prompts) != len(tasks):
        raise RuntimeError("Task/prompt mismatch")
    generated = []
    response = requests.post(
        base + "/generate",
        json=dict(text=prompts[:batch], sampling_params=sampling),
        timeout=600,
    )
    response.raise_for_status()
    (output / "quality-warmup.json").write_text(json.dumps(response.json(), indent=2))
    started = time.monotonic()
    for offset in range(0, len(prompts), batch):
        group = prompts[offset : offset + batch]
        response = requests.post(
            base + "/generate",
            json=dict(text=group, sampling_params=sampling),
            timeout=600,
        )
        response.raise_for_status()
        values = response.json()
        if not isinstance(values, list) or len(values) != len(group):
            raise RuntimeError("Incomplete quality batch")
        for task, result in zip(tasks[offset : offset + batch], values):
            row = dict(
                id=task["id"], text=result["text"], meta_info=result["meta_info"]
            )
            if dataset == "mbpp":
                row["score"] = mbpp_score(
                    row["text"],
                    task["meta"]["test_list"],
                    task["meta"].get("test_setup_code", ""),
                )
            else:
                reference = numeric_answer(task["answer"])
                prediction = numeric_answer(row["text"].split("</think>")[-1])
                if reference is None:
                    raise RuntimeError("Unparseable reference answer")
                row["score"] = dict(
                    passed=prediction == reference,
                    prediction=str(prediction),
                    reference=str(reference),
                )
            generated.append(row)
        (output / "quality-outputs.json").write_text(json.dumps(generated, indent=2))
        print(
            json.dumps(
                dict(
                    event="quality_progress",
                    completed=len(generated),
                    total=len(tasks),
                    elapsed_s=time.monotonic() - started,
                )
            ),
            flush=True,
        )
    passed = sum((row["score"]["passed"] for row in generated))
    report = dict(
        dataset=dataset,
        requests=len(tasks),
        passed=passed,
        accuracy=passed / len(tasks),
        elapsed_s=time.monotonic() - started,
        sampling=sampling,
        scoring="Bubblewrap-isolated MBPP assertions"
        if dataset == "mbpp"
        else "Numeric exact match after final ####",
    )
    (output / "quality.json").write_text(json.dumps(report, indent=2))
    return report


def measure_long(base, prompts, out, model):
    import requests
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=True
    )
    (rows, started) = ([], time.monotonic())
    for index, prompt in enumerate(prompts):
        active = dict(
            id=index,
            prompt_tokens=len(tokenizer(prompt).input_ids),
            sample_positions=[1, 1024, 2048, 4080],
        )
        temporary = out / "active.tmp"
        temporary.write_text(json.dumps(active))
        temporary.replace(out / "active.json")
        response = requests.post(
            base + "/generate",
            json=dict(
                text=prompt,
                sampling_params=dict(
                    temperature=0, top_p=1, max_new_tokens=4096, ignore_eos=True
                ),
            ),
            timeout=1800,
        )
        response.raise_for_status()
        result = response.json()
        (out / "active.json").unlink()
        tokens = result["meta_info"]["completion_tokens"]
        if tokens != 4096:
            raise RuntimeError("Long generation did not reach 4096 output tokens")
        rows.append(
            dict(
                request_id=index,
                completion_tokens=tokens,
                text_sha256=hashlib.sha256(result["text"].encode()).hexdigest(),
            )
        )
        (out / "generation.json").write_text(json.dumps(rows, indent=2))
        print(
            json.dumps(
                dict(
                    event="long_generation_progress",
                    completed=index + 1,
                    total=len(prompts),
                    elapsed_s=time.monotonic() - started,
                )
            ),
            flush=True,
        )
    paired = [
        json.loads(row) for row in (out / "paired.jsonl").read_text().splitlines()
    ]
    expected = {
        (i, t, v)
        for i in range(len(prompts))
        for t in [1, 1024, 2048, 4080]
        for v in ["serial", "twig"]
    }
    actual = {(r["request_id"], r["sample_position"], r["variant"]) for r in paired}
    if actual != expected or len(paired) != len(expected):
        raise RuntimeError("Incomplete or duplicated paired diagnostic coverage")
    variants = {}
    for name in ["serial", "twig"]:
        selected = [row for row in paired if row["variant"] == name]
        variants[name] = dict(
            rounds=len(selected),
            candidate_nodes=sum((r["candidate_nodes"] for r in selected)),
            maximum_logit_nrmse=max((r["error"]["nrmse"] for r in selected)),
            top1_vs_serial=sum((r["top1_vs_serial"] for r in selected)),
            identical_acceptance_rounds=sum(
                (r["decision"] == r["serial_decision"] for r in selected)
            ),
        )
    summary = dict(
        requests=len(prompts),
        output_tokens_per_request=4096,
        variants=variants,
        elapsed_s=time.monotonic() - started,
    )
    (out / "long-generation.json").write_text(json.dumps(summary, indent=2))
    return summary


def measure_numeric(a):
    if bool(a.counter_batch) != bool(a.counter_method) or a.counter_batch:
        raise ValueError("Counter-only mode requires core, batch and method")
    repo = a.sglang
    workspace = a.workspace
    output = a.output
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("Require a clean committed checkout")
    if subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            a.gpu,
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip():
        raise RuntimeError("Requested GPU is occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    sys.path.insert(0, str(repo / "python"))
    import torch

    torch.manual_seed(814)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="starting",
        task="numeric",
        label=a.label,
        rows=[],
        commit=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        runtime_tree=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD:python"], text=True
        ).strip(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        precision=a.precision,
        inputs={},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    started = time.monotonic()

    def save():
        (output / "diagnostics.json").write_text(json.dumps(report, indent=2))

    def clocks():
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                a.gpu,
                "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()

    def timing(fn, repeats=200):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        (t0, t1) = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        t0.record()
        for _ in range(repeats):
            graph.replay()
        t1.record()
        t1.synchronize()
        return t0.elapsed_time(t1) * 1000 / repeats

    def error(value, reference):
        delta = value.double() - reference
        return dict(
            nrmse=float(delta.norm() / reference.norm().clamp_min(1e-30)),
            max_abs=float(delta.abs().max()),
            nonfinite=int((~value.isfinite()).sum()),
        )

    def reference(d, parents):
        (q, k, v) = [d[name][0].double() for name in ["q", "k", "v"]]
        (hk, hv, dim) = (k.shape[1], v.shape[1], k.shape[-1])
        (q, k) = (q.repeat_interleave(hv // hk, 1), k.repeat_interleave(hv // hk, 1))
        q = q / (q.square().sum(-1, keepdim=True) + 1e-06).sqrt() / dim**0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-06).sqrt()
        gates = -d["A_log"].double().exp() * torch.nn.functional.softplus(
            d["a"].double() + d["dt_bias"].double(), beta=1, threshold=20
        )
        beta = torch.sigmoid(d["b"].double())
        initial = d["ssm_states"][0].double().transpose(-1, -2).contiguous()
        (states, values) = ([], [])
        for index, parent in enumerate(parents):
            state = initial if parent < 0 else states[parent]
            state = state * gates[index, :, None, None].exp()
            update = beta[index, :, None] * (
                v[index] - (k[index, :, :, None] * state).sum(-2)
            )
            state = state + k[index, :, :, None] * update[:, None, :]
            states.append(state)
            values.append((q[index, :, :, None] * state).sum(-2))
        return (torch.stack(values), torch.stack(states))

    try:
        from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update as serial,
        )
        from sglang.srt.twig.precision import uniform_solver

        solver = uniform_solver()
        captures = a.captures
        files = sorted(captures.glob("layer00-*.pt"))[:12]
        if not files:
            raise RuntimeError("Require declared real model-activation captures")
        for path in files:
            report["inputs"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        records = [
            torch.load(path, map_location="cuda", weights_only=False) for path in files
        ]

        def prepare(records, nodes):
            b = len(records)
            x = {
                name: torch.cat([d[name][:, :nodes] for d in records], 1).contiguous()
                for name in ["q", "k", "v"]
            }
            x.update(
                {
                    name: torch.cat([d[name][:nodes] for d in records], 0).contiguous()
                    for name in ["a", "b"]
                }
            )
            x.update(A_log=records[0]["A_log"], dt_bias=records[0]["dt_bias"])
            if not all(
                (
                    torch.equal(d["A_log"], x["A_log"])
                    and torch.equal(d["dt_bias"], x["dt_bias"])
                    for d in records
                )
            ):
                raise RuntimeError("Cannot batch activations from different layers")
            parents = torch.cat(
                [d["retrieve_parent_token"][:, :nodes] for d in records], 0
            ).contiguous()
            states = torch.cat([d["ssm_states"][:1] for d in records], 0).contiguous()
            (hk, hv, k, v) = (
                x["q"].shape[2],
                x["v"].shape[2],
                x["k"].shape[3],
                x["v"].shape[3],
            )
            idx = torch.arange(b, device="cuda", dtype=torch.int32)
            seq = torch.arange(b + 1, device="cuda", dtype=torch.int32) * nodes
            cache = torch.empty(b, nodes, hv, v, k, device="cuda", dtype=states.dtype)
            post = torch.cat(
                [x[name][0].flatten(1) for name in ["q", "k", "v"]], -1
            ).float()
            layer_key = 8000 + 32 * len(report["rows"]) + b
            native = dict(
                **x,
                initial_state_source=states,
                initial_state_indices=idx,
                cu_seqlens=seq,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                intermediate_states_buffer=cache,
                intermediate_state_indices=idx,
                cache_steps=nodes,
                retrieve_parent_token=parents,
            )

            def tree_call():
                return serial(**native)

            def twig_call():
                (_, _, _, g, beta) = solver.gdn_prep(
                    x["q"][0],
                    x["k"][0],
                    x["v"][0],
                    x["a"],
                    x["b"],
                    x["A_log"],
                    x["dt_bias"],
                    hk,
                    hv,
                    b * nodes,
                    "cuda",
                    gating_only=True,
                )
                (strict, inclusive, depth) = solver.build_round_mask(
                    parents, nodes, "cuda", b
                )
                source = solver.sp_gather_transpose(states, idx)
                return solver.wy_verify_batched(
                    post,
                    g,
                    beta,
                    source,
                    strict,
                    inclusive,
                    depth,
                    hk,
                    hv,
                    k,
                    v,
                    hk * k,
                    nodes,
                    b,
                    layer_key,
                )

            return (x, parents, states, idx, cache, tree_call, twig_call)

        if a.precision != "high":
            raise RuntimeError("Numerical table requires explicit high precision")
        for path, record in zip(files, records):
            if record.get("coverage"):
                os.environ["LTS_WY_DEPTH"] = str(record["coverage"]["depth"])
                os.environ["DYN_DEPTH"] = str(record["coverage"]["depth"])
                solver._WY_PIDX.clear()
            nodes = min(32, record["q"].shape[1])
            (x, parents, states, idx, cache, tree_call, twig_call) = prepare(
                [record], nodes
            )
            if (
                x["q"].dtype != torch.bfloat16
                or x["k"].dtype != torch.bfloat16
                or x["v"].dtype != torch.bfloat16
            ):
                raise RuntimeError("The numerical protocol requires BF16 qkv operands")
            d = {**x, "ssm_states": states}
            ps = [
                -1 if i == 0 or int(parent) < 0 or int(parent) == i else int(parent)
                for (i, parent) in enumerate(parents[0].tolist())
            ]
            (ref_output, ref_states) = reference(d, ps)
            tree_output = tree_call().clone().reshape_as(ref_output)
            tree_states = cache[0].transpose(-1, -2).clone()
            (out, u, lp, kn) = twig_call()
            (strict, inclusive, depth) = solver.build_round_mask(
                parents, nodes, "cuda", 1
            )
            source = solver.sp_gather_transpose(states, idx)
            destination = states.clone()
            active = torch.ones(1, device="cuda")
            reconstructed = []
            for node in range(nodes):
                leaf = torch.tensor([node], device="cuda", dtype=torch.int32)
                solver.commit_slot_compact(
                    u,
                    lp,
                    kn,
                    source[0],
                    destination,
                    idx,
                    active,
                    inclusive[0],
                    leaf,
                    destination.stride(0),
                    True,
                )
                reconstructed.append(destination[0].transpose(-1, -2).clone())
            row = dict(
                capture=path.name,
                nodes=nodes,
                coverage=record.get("coverage"),
                Tree=dict(
                    output=error(tree_output, ref_output),
                    state=error(tree_states, ref_states),
                ),
                Twig=dict(
                    output=error(out.reshape_as(ref_output).bfloat16(), ref_output),
                    state=error(torch.stack(reconstructed), ref_states),
                ),
            )
            if any(
                (
                    row[method][metric]["nonfinite"]
                    for method in ["Tree", "Twig"]
                    for metric in ["output", "state"]
                )
            ):
                report["failed_case"] = row
                save()
                raise RuntimeError("Nonfinite numerical result")
            report["rows"].append(row)
            save()
            print(json.dumps(row), flush=True)
        report["status"] = "completed"
    except BaseException as error_value:
        report.update(status="failed", error=repr(error_value))
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - started
        save()
        print(
            json.dumps(
                dict(
                    event="diagnostic_end",
                    task="numeric",
                    status=report["status"],
                    elapsed_s=report["elapsed_s"],
                )
            ),
            flush=True,
        )


def measure_coverage(a):
    if bool(a.counter_batch) != bool(a.counter_method) or a.counter_batch:
        raise ValueError("Counter-only mode requires core, batch and method")
    repo = a.sglang
    workspace = a.workspace
    output = a.output
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("Require a clean committed checkout")
    if subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            a.gpu,
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip():
        raise RuntimeError("Requested GPU is occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    sys.path.insert(0, str(repo / "python"))
    import torch

    torch.manual_seed(814)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="starting",
        task="coverage",
        label=a.label,
        rows=[],
        commit=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        runtime_tree=subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD:python"], text=True
        ).strip(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        precision=a.precision,
        inputs={},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    started = time.monotonic()

    def save():
        (output / "diagnostics.json").write_text(json.dumps(report, indent=2))

    def clocks():
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                a.gpu,
                "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()

    def timing(fn, repeats=200):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        (t0, t1) = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        t0.record()
        for _ in range(repeats):
            graph.replay()
        t1.record()
        t1.synchronize()
        return t0.elapsed_time(t1) * 1000 / repeats

    def error(value, reference):
        delta = value.double() - reference
        return dict(
            nrmse=float(delta.norm() / reference.norm().clamp_min(1e-30)),
            max_abs=float(delta.abs().max()),
            nonfinite=int((~value.isfinite()).sum()),
        )

    def reference(d, parents):
        (q, k, v) = [d[name][0].double() for name in ["q", "k", "v"]]
        (hk, hv, dim) = (k.shape[1], v.shape[1], k.shape[-1])
        (q, k) = (q.repeat_interleave(hv // hk, 1), k.repeat_interleave(hv // hk, 1))
        q = q / (q.square().sum(-1, keepdim=True) + 1e-06).sqrt() / dim**0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-06).sqrt()
        gates = -d["A_log"].double().exp() * torch.nn.functional.softplus(
            d["a"].double() + d["dt_bias"].double(), beta=1, threshold=20
        )
        beta = torch.sigmoid(d["b"].double())
        initial = d["ssm_states"][0].double().transpose(-1, -2).contiguous()
        (states, values) = ([], [])
        for index, parent in enumerate(parents):
            state = initial if parent < 0 else states[parent]
            state = state * gates[index, :, None, None].exp()
            update = beta[index, :, None] * (
                v[index] - (k[index, :, :, None] * state).sum(-2)
            )
            state = state + k[index, :, :, None] * update[:, None, :]
            states.append(state)
            values.append((q[index, :, :, None] * state).sum(-2))
        return (torch.stack(values), torch.stack(states))

    try:
        from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update as serial,
        )
        from sglang.srt.twig.precision import uniform_solver

        solver = uniform_solver()
        (files, records) = ([], [])
        configurations = {
            m: str(a.models_root / ("Qwen3.5-" + m) / "config.json")
            for m in ["4B", "9B", "27B"]
        }
        for model, filename in configurations.items():
            path = Path(filename)
            config = json.loads(path.read_text())
            config = config.get("text_config", config)
            report["inputs"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            (hk, hv) = (
                config["linear_num_key_heads"],
                config["linear_num_value_heads"],
            )
            (k, v) = (config["linear_key_head_dim"], config["linear_value_head_dim"])
            for depth in [4, 8, 16]:
                (parents, levels, children) = ([-1], [0], [0])
                for node in range(1, 32):
                    parent = (
                        node - 1
                        if node <= depth
                        else next(
                            (
                                i
                                for i in range(node)
                                if children[i] < 4 and levels[i] < depth
                            )
                        )
                    )
                    parents.append(parent)
                    levels.append(levels[parent] + 1)
                    children[parent] += 1
                    children.append(0)
                for gate_shift in [-8.0, 0.0, 8.0]:
                    rand = lambda *shape: (
                        torch.randn(*shape, device="cuda") * 0.1
                    ).bfloat16()
                    record = dict(
                        q=rand(1, 32, hk, k),
                        k=rand(1, 32, hk, k),
                        v=rand(1, 32, hv, v),
                        a=(rand(32, hv).float() + gate_shift).bfloat16(),
                        b=rand(32, hv),
                        A_log=torch.linspace(-2.0, 0.0, hv, device="cuda"),
                        dt_bias=torch.zeros(hv, device="cuda"),
                        ssm_states=torch.randn(1, hv, v, k, device="cuda") * 0.1,
                        retrieve_parent_token=torch.tensor(
                            [parents], dtype=torch.int32, device="cuda"
                        ),
                        coverage=dict(
                            model=model,
                            depth=depth,
                            gate_shift=gate_shift,
                            topk=4,
                            dimensions=dict(
                                key_heads=hk, value_heads=hv, key_dim=k, value_dim=v
                            ),
                        ),
                    )
                    files.append(Path(f"{model}-d{depth}-g{gate_shift:g}"))
                    records.append(record)

        def prepare(records, nodes):
            b = len(records)
            x = {
                name: torch.cat([d[name][:, :nodes] for d in records], 1).contiguous()
                for name in ["q", "k", "v"]
            }
            x.update(
                {
                    name: torch.cat([d[name][:nodes] for d in records], 0).contiguous()
                    for name in ["a", "b"]
                }
            )
            x.update(A_log=records[0]["A_log"], dt_bias=records[0]["dt_bias"])
            if not all(
                (
                    torch.equal(d["A_log"], x["A_log"])
                    and torch.equal(d["dt_bias"], x["dt_bias"])
                    for d in records
                )
            ):
                raise RuntimeError("Cannot batch activations from different layers")
            parents = torch.cat(
                [d["retrieve_parent_token"][:, :nodes] for d in records], 0
            ).contiguous()
            states = torch.cat([d["ssm_states"][:1] for d in records], 0).contiguous()
            (hk, hv, k, v) = (
                x["q"].shape[2],
                x["v"].shape[2],
                x["k"].shape[3],
                x["v"].shape[3],
            )
            idx = torch.arange(b, device="cuda", dtype=torch.int32)
            seq = torch.arange(b + 1, device="cuda", dtype=torch.int32) * nodes
            cache = torch.empty(b, nodes, hv, v, k, device="cuda", dtype=states.dtype)
            post = torch.cat(
                [x[name][0].flatten(1) for name in ["q", "k", "v"]], -1
            ).float()
            layer_key = 8000 + 32 * len(report["rows"]) + b
            native = dict(
                **x,
                initial_state_source=states,
                initial_state_indices=idx,
                cu_seqlens=seq,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                intermediate_states_buffer=cache,
                intermediate_state_indices=idx,
                cache_steps=nodes,
                retrieve_parent_token=parents,
            )

            def tree_call():
                return serial(**native)

            def twig_call():
                (_, _, _, g, beta) = solver.gdn_prep(
                    x["q"][0],
                    x["k"][0],
                    x["v"][0],
                    x["a"],
                    x["b"],
                    x["A_log"],
                    x["dt_bias"],
                    hk,
                    hv,
                    b * nodes,
                    "cuda",
                    gating_only=True,
                )
                (strict, inclusive, depth) = solver.build_round_mask(
                    parents, nodes, "cuda", b
                )
                source = solver.sp_gather_transpose(states, idx)
                return solver.wy_verify_batched(
                    post,
                    g,
                    beta,
                    source,
                    strict,
                    inclusive,
                    depth,
                    hk,
                    hv,
                    k,
                    v,
                    hk * k,
                    nodes,
                    b,
                    layer_key,
                )

            return (x, parents, states, idx, cache, tree_call, twig_call)

        if a.precision != "high":
            raise RuntimeError("Numerical table requires explicit high precision")
        for path, record in zip(files, records):
            if record.get("coverage"):
                os.environ["LTS_WY_DEPTH"] = str(record["coverage"]["depth"])
                os.environ["DYN_DEPTH"] = str(record["coverage"]["depth"])
                solver._WY_PIDX.clear()
            nodes = min(32, record["q"].shape[1])
            (x, parents, states, idx, cache, tree_call, twig_call) = prepare(
                [record], nodes
            )
            if (
                x["q"].dtype != torch.bfloat16
                or x["k"].dtype != torch.bfloat16
                or x["v"].dtype != torch.bfloat16
            ):
                raise RuntimeError("The numerical protocol requires BF16 qkv operands")
            d = {**x, "ssm_states": states}
            ps = [
                -1 if i == 0 or int(parent) < 0 or int(parent) == i else int(parent)
                for (i, parent) in enumerate(parents[0].tolist())
            ]
            (ref_output, ref_states) = reference(d, ps)
            tree_output = tree_call().clone().reshape_as(ref_output)
            tree_states = cache[0].transpose(-1, -2).clone()
            (out, u, lp, kn) = twig_call()
            (strict, inclusive, depth) = solver.build_round_mask(
                parents, nodes, "cuda", 1
            )
            source = solver.sp_gather_transpose(states, idx)
            destination = states.clone()
            active = torch.ones(1, device="cuda")
            reconstructed = []
            for node in range(nodes):
                leaf = torch.tensor([node], device="cuda", dtype=torch.int32)
                solver.commit_slot_compact(
                    u,
                    lp,
                    kn,
                    source[0],
                    destination,
                    idx,
                    active,
                    inclusive[0],
                    leaf,
                    destination.stride(0),
                    True,
                )
                reconstructed.append(destination[0].transpose(-1, -2).clone())
            row = dict(
                capture=path.name,
                nodes=nodes,
                coverage=record.get("coverage"),
                Tree=dict(
                    output=error(tree_output, ref_output),
                    state=error(tree_states, ref_states),
                ),
                Twig=dict(
                    output=error(out.reshape_as(ref_output).bfloat16(), ref_output),
                    state=error(torch.stack(reconstructed), ref_states),
                ),
            )
            if any(
                (
                    row[method][metric]["nonfinite"]
                    for method in ["Tree", "Twig"]
                    for metric in ["output", "state"]
                )
            ):
                report["failed_case"] = row
                save()
                raise RuntimeError("Nonfinite numerical result")
            report["rows"].append(row)
            save()
            print(json.dumps(row), flush=True)
        report["status"] = "completed"
    except BaseException as error_value:
        report.update(status="failed", error=repr(error_value))
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - started
        save()
        print(
            json.dumps(
                dict(
                    event="diagnostic_end",
                    task="coverage",
                    status=report["status"],
                    elapsed_s=report["elapsed_s"],
                )
            ),
            flush=True,
        )


def prepare_prompts(args, launch):
    from transformers import AutoTokenizer

    b = Path(launch.workspace)
    if args.dataset == "gsm8k":
        (source, order_file) = (b / "inputs/gsm8k-test.jsonl", None)
    elif args.dataset == "mbpp":
        (source, order_file) = (b / "inputs/mbpp.jsonl", b / "inputs/mbpp-order.json")
    else:
        data_root = args.data_root
        order_root = args.order_root
        source = data_root / f"{args.dataset}/{args.dataset}.jsonl"
        order_file = order_root / f"{args.dataset}.json"
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = read_jsonl(source)
    short = args.platform == "gb10" and args.method == "ar"
    count = 500
    if order_file:
        order_data = json.loads(order_file.read_text())
        if order_data.get("source_sha256", source_sha256) != source_sha256:
            raise RuntimeError("Dataset bytes do not match the recorded sample order")
        order = order_data["ordered_indices"]
    else:
        order = list(range(len(rows)))
    selected = [rows[i] for i in order[:count]]
    if len(selected) != count:
        raise ValueError("Insufficient input rows")
    tokenizer = AutoTokenizer.from_pretrained(
        launch.model, trust_remote_code=True, local_files_only=True
    )
    prompts = []
    for row in selected:
        if args.dataset == "gsm8k":
            text = (
                row["question"]
                + "\nSolve the problem. End with #### followed by the numerical answer."
            )
            prompts.append(
                tokenizer.apply_chat_template(
                    [dict(role="user", content=text)],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            continue
        text = row["prompt"]
        text += (
            "\nYour Python code must pass these tests:\n"
            + "\n".join(row["meta"]["test_list"])
            + "\nReturn only the Python implementation."
        )
        text = tokenizer.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(text)
    maximum = 256 if args.dataset == "cnn_dailymail" else 512
    if short:
        maximum //= 2
    maximum = 2048 if args.dataset == "gsm8k" else 512
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="quality"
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
    tasks = [
        {**row, "id": row.get("id", order[index])}
        for (index, row) in enumerate(selected)
    ]
    return (prompts, sampling, provenance, tasks)
    return (prompts, sampling, provenance)


def prepare_long_prompts(args, launch):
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
        text += (
            "\nYour Python code must pass these tests:\n"
            + "\n".join(row["meta"]["test_list"])
            + "\nReturn only the Python implementation."
        )
        text = tokenizer.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(text)
    maximum = 256 if args.dataset == "cnn_dailymail" else 512
    if short:
        maximum //= 2
    maximum = 4096
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="long-generation"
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


def measure_serving(a, point, base, out):
    b = copy.copy(a)
    b.method = point["configuration"]["method"]
    b.dataset = point["spec"]["dataset"]
    if point["measurement"] == "long":
        (prompts, sampling, provenance) = prepare_long_prompts(
            b, SimpleNamespace(**point["configuration"])
        )
        write_json(out / "input-provenance.json", provenance)
        return measure_long(base, prompts, out, point["configuration"]["model"])
    if b.dataset == "mbpp":
        validate_sandbox()
    (prompts, sampling, provenance, tasks) = prepare_prompts(
        b, SimpleNamespace(**point["configuration"])
    )
    write_json(out / "input-provenance.json", provenance)
    write_json(out / "quality-tasks.json", tasks)
    return measure_quality(
        base, prompts, sampling, tasks, point["configuration"]["batch"], b.dataset, out
    )


def prepare_public_inputs(a, points):
    from run_offline import prepare_public_inputs as prepare_mbpp
    from run_kernel import prepare_public_captures
    from server import public_rows, record_public_inputs

    if any(point["measurement"] == "serving" and point["spec"].get("dataset") == "mbpp" for point in points):
        validate_sandbox()
    prepare_mbpp(a)
    source = sha256(a.workspace.parent / "datasets/gsm8k/source.json")
    rows = public_rows(a.workspace, "gsm8k")
    target = a.workspace / "inputs/gsm8k-test.jsonl"
    target.write_text("".join(json.dumps(dict(question=row["question"], answer=row["answer"]), ensure_ascii=False) + "\n" for row in rows))
    paths = [a.workspace / "inputs/mbpp.jsonl", a.workspace / "inputs/mbpp-order.json", target]
    if any(point["measurement"] == "numeric" for point in points):
        paths += prepare_public_captures(a)
    record_public_inputs(a.workspace, "accuracy", a.platform, paths, dict(gsm8k_source=source,  ))


def main(argv=None):
    a = parse(argv)
    points = configurations(a)
    if a.measure_case:
        point = next((p for p in points if p["label"] == a.measure_case))
        worker = copy.copy(a)
        worker.output = a.output / point["label"]
        worker.label = point["label"]
        worker.run = point["label"]
        worker.precision = point["configuration"]["precision"]
        worker.nodes = point["configuration"]["nodes"]
        worker.gpu = point["configuration"]["gpus"]
        worker.counter_batch = None
        worker.counter_method = point["spec"].get("counter_method")
        worker.captures = a.workspace / "inputs/captures" / "gdn-9b"
        (measure_numeric if point["measurement"] == "numeric" else measure_coverage)(
            worker
        )
        return
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_inputs(a, points)
    checksum = verify_inputs(a.workspace, "accuracy", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="accuracy",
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
            if point["measurement"] not in ("serving", "long"):
                argv = [sys.executable, str(Path(__file__)), *sys.argv[1:]]
                if "--only" in argv:
                    pass
                argv += ["--measure-case", point["label"]]
                with (a.output / (point["label"] + ".log")).open("x") as log:
                    subprocess.run(
                        argv,
                        check=True,
                        env=environment(a.sglang, point["environment"]),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                report = json.loads((out / "diagnostics.json").read_text())
                if report["status"] != "completed" or (
                    len(report["rows"]) != 27
                    if point["measurement"] == "coverage"
                    else len(report["rows"]) < 4
                ):
                    raise ValueError("Incomplete accuracy diagnostic report")
                metadata.update(
                    status="completed", summary=dict(report="diagnostics.json")
                )
            else:
                out.mkdir()
                controls = dict(point["environment"])
                if point["measurement"] == "long":
                    controls["AE_SHADOW_OUTPUT"] = str(out)
                metadata["configuration"] = point["configuration"]
                metadata["implementation"]["flags"] = controls
                metadata["command"] = point["command"]
                write_json(out / "results.json", metadata)
                argv = point["command"]
                with running_server(
                    argv, controls, a.sglang, point["configuration"]["gpus"], out, provenance=metadata["implementation"]
                ) as (base, info):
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
