
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))
from server import (
    environment,
    memory_failure,
    memory_scope,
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
    points.append(kernel_point(a, "kernel-gemm-9b", "gemm"))
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return points


def measure_gemm(a):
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
        task="gemm",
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

    try:
        config_file = a.models_root / "Qwen3.5-9B/config.json"
        config = json.loads(config_file.read_text())
        config = config.get("text_config", config)
        (hidden, intermediate) = (config["hidden_size"], config["intermediate_size"])
        report.update(
            shapes=dict(hidden=hidden, intermediate=intermediate),
            model_config_sha256=hashlib.sha256(config_file.read_bytes()).hexdigest(),
        )
        gate_weight = torch.randn(
            hidden, 2 * intermediate, device="cuda", dtype=torch.bfloat16
        )
        down_weight = torch.randn(
            intermediate, hidden, device="cuda", dtype=torch.bfloat16
        )
        for n in [
            1,
            8,
            16,
            32,
            48,
            64,
            80,
            96,
            112,
            128,
            144,
            160,
            176,
            192,
            208,
            224,
            240,
            256,
            320,
            384,
            512,
            768,
            1024,
            1536,
            2048,
        ]:
            x = torch.randn(n, hidden, device="cuda", dtype=torch.bfloat16)
            y = torch.randn(n, intermediate, device="cuda", dtype=torch.bfloat16)
            gate_out = torch.empty(
                n, 2 * intermediate, device="cuda", dtype=torch.bfloat16
            )
            down_out = torch.empty(n, hidden, device="cuda", dtype=torch.bfloat16)
            gate_us = timing(lambda: torch.mm(x, gate_weight, out=gate_out))
            down_us = timing(lambda: torch.mm(y, down_weight, out=down_out))
            row = dict(
                n=n,
                us_gateup=gate_us,
                us_down=down_us,
                us_mlp=gate_us + down_us,
                clocks=clocks(),
            )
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
                    task="gemm",
                    status=report["status"],
                    elapsed_s=report["elapsed_s"],
                )
            ),
            flush=True,
        )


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
        measure_gemm(worker)
        return
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    from server import record_public_inputs

    record_public_inputs(a.workspace, "motivation_gemm", a.platform, [], dict(input="Synthetic tensors", seed=814))
    checksum = verify_inputs(a.workspace, "motivation_gemm", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="motivation_gemm",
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
            argv = [sys.executable, str(Path(__file__)), *sys.argv[1:]]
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
            if report["status"] != "completed" or len(report["rows"]) != 25:
                raise ValueError("Incomplete GEMM sweep")
            metadata.update(status="completed", summary=dict(report="diagnostics.json"))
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
