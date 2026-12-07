
import argparse
import copy
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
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
    p.add_argument("--ncu")
    p.add_argument("--skip-counters", action="store_true")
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
    points.append(kernel_point(a, "kernel-core-9b", "core"))
    if not a.skip_counters:
        for batch in [1, 16]:
            for method in ["tree", "twig"]:
                points.append(
                    kernel_point(
                        a,
                        f"kernel-counter-b{batch}-{method}",
                        "core",
                        counter_batch=batch,
                        counter_method=method,
                    )
                )
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return points


def measure_core(a):
    if bool(a.counter_batch) != bool(a.counter_method):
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
        task="core",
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

        report.update(
        )
        nodes = a.nodes
        for batch in [a.counter_batch] if a.counter_batch else [1, 16]:
            group = [records[i % len(records)] for i in range(batch)]
            (x, parents, states, idx, cache, tree_call, twig_call) = prepare(
                group, nodes
            )
            if a.counter_method:
                selected = tree_call if a.counter_method == "tree" else twig_call
                for _ in range(5):
                    selected()
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range("ae.solve"):
                    selected()
                torch.cuda.synchronize()
                report["rows"].append(
                    dict(batch=batch, nodes=nodes, counter_method=a.counter_method)
                )
                save()
                continue
            tree_output = tree_call().clone()
            twig_output = twig_call()[0].clone().reshape_as(tree_output)
            if not torch.isfinite(twig_output).all():
                raise RuntimeError("Nonfinite verification output")
            row = dict(
                batch=batch,
                nodes=nodes,
                tree_us=timing(tree_call),
                twig_us=timing(twig_call),
                snapshot_bytes=cache.numel() * cache.element_size(),
                output_vs_tree=error(twig_output, tree_output.double()),
                clocks=clocks(),
            )
            row["speedup"] = row["tree_us"] / row["twig_us"]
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
                    task="core",
                    status=report["status"],
                    elapsed_s=report["elapsed_s"],
                )
            ),
            flush=True,
        )



def prepare_public_captures(a, *, depth=8, topk=4, nodes=64, batch=1, count=12, destination=None):
    from run_offline import parse as offline_args, configurations as offline_points, prepare_public_inputs as prepare_mbpp, prepare_prompts
    from client import common_boundary
    from server import running_server, record_public_inputs

    prepare_mbpp(a)
    target = destination or a.workspace / "inputs/captures/gdn-9b"
    target = Path(target)
    marker = target / "capture-provenance.json"
    if marker.exists():
        provenance = json.loads(marker.read_text())
        files = sorted(target.glob("layer00-*.pt"))
        if len(files) != count or any(sha256(file) != provenance["files"].get(file.name) for file in files):
            raise ValueError("Captured public inputs changed")
        return files + [marker]
    if target.exists() and any(target.iterdir()):
        raise ValueError("Incomplete capture directory exists: " + str(target))
    import tempfile

    final_target = target
    final_target.parent.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="." + final_target.name + "-", dir=final_target.parent))
    marker = target / "capture-provenance.json"
    arguments = offline_args(["--platform", a.platform, "--workspace", str(a.workspace), "--models-root", str(a.models_root), "--sglang", str(a.sglang), "--gpus", a.gpus, "--output", str(target / "server"), "--only", f"{a.platform}-9b-tree-bs{batch}"])
    point = offline_points(arguments)[0]
    command = list(point["command"])
    for option, value in [("--speculative-num-steps", depth), ("--speculative-eagle-topk", topk), ("--speculative-num-draft-tokens", nodes)]:
        command[command.index(option) + 1] = str(value)
    command.append("--disable-cuda-graph")
    start = command.index("--model-path")
    python = point["environment"]["AE_SERVER_PYTHON"]
    prefix = command[:3] if command[0] == "taskset" else []
    bootstrap = "import sys,runpy;sys.path.insert(0," + repr(str(Path(__file__).resolve().parents[1] / "support")) + ");runpy.run_module('diagnostics',run_name='__main__',alter_sys=True)"
    command = prefix + [python, "-I", "-c", bootstrap] + command[start:]
    controls = dict(point["environment"], AE_CAPTURE_GDN_DIR=str(target), AE_CAPTURE_GDN_COUNT=str(count), AE_CAPTURE_GDN_BATCH=str(batch), AE_CAPTURE_GDN_NODES=str(nodes))
    out = target / "server"
    out.mkdir()
    prompts, _, input_provenance = prepare_prompts(arguments, point)
    sampling = dict(temperature=0, top_p=1, max_new_tokens=max(256, 32 * count), ignore_eos=True)
    input_provenance.update(requests=batch, ordered_indices=input_provenance["ordered_indices"][:batch], sampling=sampling, prompt_sha256=hashlib.sha256(json.dumps(prompts[:batch], ensure_ascii=False).encode()).hexdigest())
    source = {}
    with running_server(command, controls, a.sglang, point["configuration"]["gpus"], out, provenance=source) as (base, info):
        (target / "armed").touch()
        common_boundary(base, prompts[:batch], sampling, batch)
    files = sorted(target.glob("layer00-*.pt"))
    if len(files) != count:
        raise RuntimeError("Expected %d real captures, got %d; inspect %s" % (count, len(files), out / "server.log"))
    write_json(marker, dict(preparation="public-datasets-v1", configuration=dict(depth=depth, topk=topk, nodes=nodes, batch=batch), input_provenance=input_provenance, implementation=source, files={file.name: sha256(file) for file in files}))
    target.chmod(0o755)
    target.rename(final_target)
    return [final_target / file.name for file in files] + [final_target / marker.name]


def prepare_public_inputs(a):
    from server import record_public_inputs

    paths = prepare_public_captures(a)
    record_public_inputs(a.workspace, "kernel", a.platform, paths, dict())


def validate_counter_report(path, kernel):
    lines = path.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if {"Metric Name", "Metric Value"} <= set(next(csv.reader([line])))), None)
    if start is None:
        raise ValueError("NCU captured no metrics: " + str(path))
    expected = {"sm__warps_active.avg.pct_of_peak_sustained_active", "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"}
    seen = set()
    for row in csv.DictReader(lines[start:]):
        metric = row.get("Metric Name")
        if metric not in expected:
            continue
        if not re.search(kernel, row.get("Kernel Name", "")) or metric in seen:
            raise ValueError("NCU must capture exactly one selected solve kernel")
        if row.get("Metric Unit") not in ("%", "pct") or not 0 <= float(row["Metric Value"].replace(",", "")) <= 100:
            raise ValueError("Invalid NCU percentage")
        seen.add(metric)
    if seen != expected:
        raise ValueError("Incomplete NCU metrics: " + str(path))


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
        worker.counter_batch = point["spec"].get("counter_batch")
        worker.counter_method = point["spec"].get("counter_method")
        worker.captures = a.workspace / "inputs/captures" / "gdn-9b"
        measure_core(worker)
        return
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_inputs(a)
    checksum = verify_inputs(a.workspace, "kernel", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="kernel",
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
            if point["spec"].get("counter_batch"):
                ncu = (
                    a.ncu
                    or shutil.which("ncu")
                    or str(
                        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/ncu"
                    )
                )
                kernel = (
                    "fused_sigmoid_gating_delta_rule_update_kernel"
                    if point["spec"]["counter_method"] == "tree"
                    else "_wy_solve3[cd]"
                )
                argv = [
                    ncu,
                    "--target-processes",
                    "all",
                    "--nvtx",
                    "--nvtx-include",
                    "ae.solve/",
                    "--clock-control",
                    "none",
                    "--kernel-name-base",
                    "demangled",
                    "--kernel-name",
                    "regex:.*" + kernel + ".*",
                    "--launch-count",
                    "1",
                    "--metrics",
                    "sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
                    "--page",
                    "details",
                    "--csv",
                    "--log-file",
                    str(a.output / (point["label"] + ".csv")),
                    "--export",
                    str(out),
                    *argv,
                ]
            with (a.output / (point["label"] + ".log")).open("x") as log:
                subprocess.run(
                    argv,
                    check=True,
                    env=environment(a.sglang, point["environment"]),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if point["spec"].get("counter_batch"):
                validate_counter_report(a.output / (point["label"] + ".csv"), kernel)
            report = json.loads((out / "diagnostics.json").read_text())
            if report["status"] != "completed" or len(report["rows"]) != (
                1 if point["spec"].get("counter_batch") else 2
            ):
                raise ValueError("Incomplete core/counter report")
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
