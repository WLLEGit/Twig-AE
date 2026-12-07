
import argparse
import copy
import json
import hashlib
import os
from pathlib import Path
import sys
import time
import threading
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
    b = args.bs or 1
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
    launch = SimpleNamespace(
        family="offline",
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
    if a.platform != "a100":
        raise ValueError("Energy is evaluated on A100 only")
    for model in ["9B", "122B-A10B"]:
        for method in ["tree", "twig"]:
            settings.append(
                (f"energy-{model.lower()}-{method}-bs1", model, method, 1, 64, "mbpp")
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
        data_root = args.data_root
        order_root = args.order_root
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
        ignore_eos="offline"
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


class PowerSampler:
    def __init__(self, gpus, interval=0.2):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handles = {
            index: pynvml.nvmlDeviceGetHandleByIndex(int(index))
            for index in gpus.split(",")
        }
        self.interval = interval
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _read(self):
        values = {}
        for index, handle in self.handles.items():
            values[index] = dict(
                watts=self.nvml.nvmlDeviceGetPowerUsage(handle) / 1000,
                sm_mhz=self.nvml.nvmlDeviceGetClockInfo(
                    handle, self.nvml.NVML_CLOCK_SM
                ),
                memory_mhz=self.nvml.nvmlDeviceGetClockInfo(
                    handle, self.nvml.NVML_CLOCK_MEM
                ),
            )
        self.samples.append(dict(t=time.monotonic(), devices=values))

    def _sample(self):
        try:
            self._read()
            while not self.stop_event.wait(self.interval):
                self._read()
        except BaseException as error:
            self.error = error

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        try:
            self._read()
        finally:
            self.nvml.nvmlShutdown()
        if self.error:
            raise RuntimeError("NVML sampling failed") from self.error

    def summary(self, throughput, completion_tokens):
        if len(self.samples) < 2:
            raise RuntimeError("Insufficient power samples")
        totals = [
            sum(device["watts"] for device in row["devices"].values())
            for row in self.samples
        ]
        elapsed = self.samples[-1]["t"] - self.samples[0]["t"]
        energy = sum(
            (b["t"] - a["t"]) * (pa + pb) / 2
            for a, b, pa, pb in zip(self.samples, self.samples[1:], totals, totals[1:])
        )
        mean = energy / elapsed
        return dict(
            samples=len(self.samples),
            elapsed_s=elapsed,
            mean_total_gpu_watts=mean,
            measured_gpu_joules=energy,
            estimated_j_per_decode_token=mean / throughput,
            measured_j_per_e2e_output_token=energy / completion_tokens,
            clocks={
                index: dict(
                    min_sm_mhz=min(
                        row["devices"][index]["sm_mhz"] for row in self.samples
                    ),
                    max_sm_mhz=max(
                        row["devices"][index]["sm_mhz"] for row in self.samples
                    ),
                )
                for index in self.handles
            },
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
    record_public_inputs(a.workspace, "energy", a.platform, [a.workspace / "inputs/mbpp.jsonl", a.workspace / "inputs/mbpp-order.json"], dict())
    checksum = verify_inputs(a.workspace, "energy", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="energy",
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
                with PowerSampler(point["configuration"]["gpus"]) as sampler:
                    summary = measure_phase(
                        base,
                        prompts,
                        sampling,
                        point["configuration"]["batch"],
                        out,
                        "measured",
                    )
                summary["power"] = sampler.summary(
                    summary["decode_tok_s"], summary["completion_tokens"]
                )
                write_json(out / "power-samples.json", sampler.samples)
                write_json(out / "measured-metrics.json", summary)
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
