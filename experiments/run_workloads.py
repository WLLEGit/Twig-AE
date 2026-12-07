
import argparse
import copy
import json
import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import (
    select_runtime,
    memory_scope,
    memory_failure,
    running_server,
    sha256,
    source_commit,
    verify_inputs,
    write_json,
    read_jsonl,
)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=["a100", "gb10"], required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--models-root", type=Path)
    p.add_argument("--sglang", type=Path, default=Path(__file__).resolve().parents[1] / "sglang")
    p.add_argument("--gpus", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.sglang is None:
        p.error("Set --sglang to the patched checkout")
    a.output = a.output.resolve()
    a.sglang = a.sglang.resolve()
    a.workspace = a.workspace.resolve()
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
    if not gb and args.model == "27B":
        default_nodes = 32
    elif gb:
        default_nodes = 48
    else:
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
    if gb:
        (fraction, kv, ssm) = (0.82, 16384, 64)
    launch = SimpleNamespace(
        family="workloads",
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
        precision="fast",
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
        "TWIG_GDN_PRECISION": "fast",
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


def configurations(a):
    settings = []
    for dataset in ["mbpp", "gsm8k", "sharegpt", "cnn_dailymail"]:
        for method in ["ar", "tree", "adaserve", "twig"]:
            settings.append(
                (
                    f"workloads-27b-{dataset}-{method}-bs2",
                    "27B",
                    method,
                    2,
                    48 if a.platform == "gb10" else 32,
                    dataset,
                )
            )
    points = []
    for label, model, method, batch, nodes, dataset in settings:
        if a.only and label not in a.only:
            continue
        b = copy.copy(a)
        b.model, b.method, b.bs, b.nodes, b.dataset = (
            model,
            method,
            batch,
            nodes,
            dataset,
        )
        b.depth, b.topk = 8, 4
        b.model_path = str(a.models_root / ("Qwen3.5-" + model))
        count = 4 if model == "122B-A10B" and a.platform == "a100" else 1
        ids = a.gpus.split(",")[:count]
        if len(ids) != count or len(set(ids)) != count or any(int(v) < 0 for v in ids):
            raise ValueError("Insufficient, repeated or invalid GPU IDs")
        b.gpus = ",".join(ids)
        b.data_root, b.order_root = (
            a.workspace / "inputs/datasets",
            a.workspace / "inputs/orders",
        )
        launch = server_configuration(b)
        points.append(
            dict(
                label=label,
                command=launch.command,
                environment=launch.env,
                configuration=vars(launch),
                spec=dict(
                    model=model, method=method, bs=batch, nodes=nodes, dataset=dataset
                ),
            )
        )
    if a.only and set(a.only) - {p["label"] for p in points}:
        raise ValueError("Unknown case label")
    return [select_runtime(point) for point in points]


def prepare_prompts(args, launch):
    from transformers import AutoTokenizer

    b = Path(launch.workspace)
    if args.dataset == "mbpp":
        (source, order_file) = (b / "inputs/mbpp.jsonl", b / "inputs/mbpp-order.json")
    else:
        data_root = b / "inputs/datasets"
        order_root = b / "inputs/orders"
        source = data_root / f"{args.dataset}/{args.dataset}.jsonl"
        order_file = order_root / f"{args.dataset}.json"
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = read_jsonl(source)
    short = args.platform == "gb10" and args.method == "ar"
    count = 32 if short else 64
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
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="workloads"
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


def measure_phase(base, prompts, sampling, batch, out, phase):
    from client import concurrent_requests

    chosen = prompts[:batch] if phase == "warmup" else prompts
    outputs, elapsed = concurrent_requests(
        base, chosen, sampling["max_new_tokens"], batch, sampling["ignore_eos"]
    )
    if any(row["tpot_ms"] is None for row in outputs):
        raise ValueError("Missing per-request TPOT")
    mean = sum(row["tpot_ms"] for row in outputs) / len(outputs)
    result = dict(
        requests=len(outputs),
        mean_tpot_ms=mean,
        decode_tok_s=1000 * batch / mean,
        completion_tokens=sum(row["completion_tokens"] for row in outputs),
        elapsed_s=elapsed,
        phase=phase,
    )
    write_json(out / (phase + "-requests.json"), outputs)
    write_json(out / (phase + "-metrics.json"), result)
    return result



def prepare_public_inputs(a):
    from run_offline import prepare_public_inputs as prepare_mbpp
    from server import public_rows, record_public_inputs

    prepare_mbpp(a)
    paths = []
    sources = {}
    for name in ("gsm8k", "sharegpt", "cnn_dailymail"):
        rows = []
        for index, raw in enumerate(public_rows(a.workspace, name)):
            if name == "gsm8k":
                prompt, reference = raw["question"], raw["answer"]
            elif name == "cnn_dailymail":
                prompt, reference = "Summarize the following article:\n\n" + raw["article"] + "\n\nSummary:", raw["highlights"]
            else:
                messages = raw.get("conversations") or []
                human = next((i for i, message in enumerate(messages) if message.get("from") in ("human", "user") and message.get("value")), None)
                if human is None:
                    continue
                prompt = messages[human]["value"]
                reference = messages[human + 1].get("value", "") if human + 1 < len(messages) else ""
            rows.append(dict(id=name + "-" + str(index), dataset=name, prompt=prompt, reference=reference))
            if len(rows) == 64:
                break
        if len(rows) != 64:
            raise ValueError("Need 64 usable public examples for " + name)
        data = a.workspace / "inputs/datasets" / name / (name + ".jsonl")
        data.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if data.exists() and data.read_text() != content:
            raise ValueError("Dataset preparation differs; use a fresh workspace")
        data.write_text(content)
        order = a.workspace / "inputs/orders" / (name + ".json")
        order.parent.mkdir(parents=True, exist_ok=True)
        write_json(order, dict(ordered_indices=list(range(64)), source_sha256=sha256(data)))
        paths += [data, order]
        sources[name] = sha256(a.workspace.parent / "datasets" / name / "source.json")
    paths += [a.workspace / "inputs/mbpp.jsonl", a.workspace / "inputs/mbpp-order.json"]
    record_public_inputs(a.workspace, "workloads", a.platform, paths, dict( source_manifests_sha256=sources))


def main(argv=None):
    a = parse(argv)
    points = configurations(a)
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_inputs(a)
    checksum = verify_inputs(a.workspace, "workloads", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="workloads",
        platform=a.platform,
        commit=commit,
        input_manifest_sha256=checksum,
        measured_passes=1,
        status="running",
        cases=[],
    )
    for point in points:
        out = a.output / point["label"]
        out.mkdir()
        start = time.monotonic()
        metadata = dict(
            status="starting",
            configuration=point["configuration"],
            command=point["command"],
            implementation=dict(
                head=commit, source=str(a.sglang / "python"), flags=point["environment"]
            ),
        )
        print(
            json.dumps(dict(event="experiment_start", label=point["label"])), flush=True
        )
        error = failure = None
        try:
            if source_commit(a.sglang) != commit:
                raise RuntimeError("Serving commit changed during the sweep")
            b = copy.copy(a)
            b.method, b.dataset = (
                point["configuration"]["method"],
                point["spec"]["dataset"],
            )
            prompts, sampling, provenance = prepare_prompts(
                b, SimpleNamespace(**point["configuration"])
            )
            write_json(out / "input-provenance.json", provenance)
            with running_server(
                point["command"],
                point["environment"],
                a.sglang,
                point["configuration"]["gpus"],
                out, provenance=metadata["implementation"],
            ) as (base, info):
                metadata["server_info"] = info
                write_json(out / "results.json", metadata)
                measure_phase(
                    base,
                    prompts,
                    sampling,
                    point["configuration"]["batch"],
                    out,
                    "warmup",
                )
                summary = measure_phase(
                    base,
                    prompts,
                    sampling,
                    point["configuration"]["batch"],
                    out,
                    "measured",
                )
                metadata.update(status="completed", summary=summary)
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
        metadata["total_elapsed_s"] = time.monotonic() - start
        write_json(out / "results.json", metadata)
        experiment["cases"].append(
            dict(
                label=point["label"],
                spec=point["spec"],
                result=point["label"] + "/results.json",
                elapsed_s=metadata["total_elapsed_s"],
                returncode=int(error is not None),
                failure_kind=failure,
                sha256=sha256(out / "results.json"),
            )
        )
        experiment["status"] = "failed" if error and not failure else "running"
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
        if error and not failure:
            raise error
    experiment["status"] = "completed"
    write_json(a.output / "experiment.json", experiment)


if __name__ == "__main__":
    main()
