
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import (
    select_runtime,
    command,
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
    a = p.parse_args(argv)
    if a.sglang is None:
        p.error("Set --sglang to the patched checkout")
    a.output = a.output.resolve()
    a.sglang = a.sglang.resolve()
    a.workspace = a.workspace.resolve()
    a.models_root = (a.models_root or a.workspace / "models").resolve()
    return a


def configurations(a):
    rates = [
        ("r125-g10", 0.125),
        ("r09375-g10", 0.09375),
        ("r078125-g10", 0.078125),
        ("r0625-g10", 0.0625),
        ("r04375-g10", 0.04375),
        ("r025-g10", 0.025),
        ("r0125-g10", 0.0125),
    ]
    ids = a.gpus.split(",")[:4]
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError("122B requires four distinct GPUs")
    gpus = ",".join(ids)
    model = a.models_root / "Qwen3.5-122B-A10B"
    points = []
    for rate, arrival_rate in rates:
        for method in ["tree", "twig"]:
            label = f"online-load-{rate}-{method}"
            if a.only and label not in a.only:
                continue
            compact = method == "twig"
            kv, slots = (262144, 160) if compact else (79872, 48)
            options = [
                "--attention-backend",
                "triton",
                "--disable-custom-all-reduce",
                "--mamba-scheduler-strategy",
                "extra_buffer",
                "--mem-fraction-static",
                0.91,
                "--max-running-requests",
                2,
                "--max-mamba-cache-size",
                slots,
                "--cuda-graph-bs",
                1,
                2,
                "--disable-cuda-graph-padding",
                "--trust-remote-code",
                "--port",
                30300 + int(ids[0]),
                "--max-total-tokens",
                kv,
                "--context-length",
                65536,
                "--tp-size",
                4,
                "--disable-piecewise-cuda-graph",
                "--enable-metrics",
                "--dtype",
                "bfloat16",
                "--moe-runner-backend",
                "triton",
                "--random-seed",
                198327374,
                "--decode-log-interval",
                10,
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-draft-model-path",
                model,
                "--speculative-num-steps",
                8,
                "--speculative-eagle-topk",
                4,
                "--speculative-num-draft-tokens",
                32,
            ]
            controls = dict(
                CUDA_VISIBLE_DEVICES=gpus,
                OMP_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                PYTHONNOUSERSITE="1",
                LTS_WY=str(int(compact)),
                LTS_KDA="0",
                TWIG_MAMBA2="0",
                LTS_WY_DEPTH="8",
                TWIG_GDN_PRECISION="fast",
                SGLANG_ENABLE_SPEC_V2="1",
                LTS_SSM_PACKED=str(int(compact)),
                SGLANG_DFLASH_TREE="0",
            )
            controls["CUDA_HOME"] = os.environ.get("CUDA_HOME", "/usr/local/cuda")
            controls["PATH"] = os.pathsep.join(
                [
                    str(Path(sys.executable).parent),
                    str(Path(controls["CUDA_HOME"]) / "bin"),
                    os.environ.get("PATH", ""),
                ]
            )
            for flag in [
                "LTS_BUBBLE_OPT",
                "LTS_FBREUSE",
                "LTS_PREPCAP",
                "LTS_PRESERVE",
                "LTS_TOPKREUSE",
                "LTS_EXTMETA",
                "LTS_FUSED_SELECTTOPK",
                "LTS_FUSED_TOPKSOFTMAX",
                "LTS_FUSED_OUTERTOPK",
            ]:
                controls[flag] = str(int(compact))
            if compact:
                controls.update(
                    LTS_WY_FILLSSM="0",
                    LTS_WY_RAGGED="1",
                    LTS_WY_RAGGED_COMMIT="1",
                    LTS_WY_RAGGED_FUSE_G1_GQK="0",
                    LTS_TREE_PRUNE="freeq",
                    LTS_FREEQ_RAGGED="1",
                    LTS_FREEQ_RAGGED_V4="1",
                    LTS_FREEQ_SMART="0",
                    LTS_ADASERVE_GRAPH="1",
                    LTS_ADASERVE_MAX_Q="64",
                    LTS_ADASERVE_QCAP="64",
                    LTS_ADASERVE_MASK_CTX="65536",
                    LTS_SKIP_EMPTY="1",
                    LTS_SPLIT_MASK="0",
                )
            points.append(
                dict(
                    label=label,
                    command=command(a.sglang, model, options),
                    environment=controls,
                    trace=str(a.workspace / "inputs/online/a100" / rate),
                    arrival_rate=arrival_rate,
                    configuration=dict(
                        family="online",
                        platform="a100",
                        model=str(model),
                        method=method,
                        batch=2,
                        nodes=32,
                        depth=8,
                        topk=4,
                        precision="fast",
                        gpus=gpus,
                        fraction=0.91,
                        context=65536,
                        kv=kv,
                        ssm=slots,
                    ),
                    spec=dict(
                        model="122B-A10B",
                        method=method,
                        bs=2,
                        nodes=32,
                        trace_rate=rate,
                    ),
                )
            )
    if a.only and set(a.only) - {p["label"] for p in points}:
        raise ValueError("Unknown case label")
    return [select_runtime(point) for point in points]


def measure(base, point, out):
    import requests
    from client import replay_sessions

    trace = Path(point["trace"])
    sources = [trace / "sessions.jsonl", trace / "schedule.jsonl"]
    schedule = [
        json.loads(line) for line in sources[1].read_text().splitlines() if line.strip()
    ]
    expected = sum(len(row["turns"]) for row in schedule)
    if expected != 320:
        raise ValueError("The load-sweep trace must contain 320 requests")
    write_json(
        out / "online-provenance.json",
        dict(
            files={str(p): sha256(p) for p in sources},
            arrival_rate=point["arrival_rate"],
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
        method="T" if point["configuration"]["method"] == "tree" else "Ours",
        request_timeout=600,
        max_new_cap=512,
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
    commit = source_commit(a.sglang)
    from run_online import prepare_public_trace

    prepare_public_trace(a, "online_load", [("r125-g10", 0.125), ("r09375-g10", 0.09375), ("r078125-g10", 0.078125), ("r0625-g10", 0.0625), ("r04375-g10", 0.04375), ("r025-g10", 0.025), ("r0125-g10", 0.0125)])
    checksum = verify_inputs(a.workspace, "online_load", "a100")
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="online_load",
        platform="a100",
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
        error = None
        try:
            if source_commit(a.sglang) != commit:
                raise RuntimeError("Serving commit changed during the sweep")
            with running_server(
                point["command"],
                point["environment"],
                a.sglang,
                point["configuration"]["gpus"],
                out, provenance=metadata["implementation"],
            ) as (base, info):
                metadata["server_info"] = info
                write_json(out / "results.json", metadata)
                metadata.update(status="completed", summary=measure(base, point, out))
        except BaseException as exc:
            error = exc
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
                sha256=sha256(out / "results.json"),
                elapsed_s=metadata["total_elapsed_s"],
                returncode=int(error is not None),
                failure_kind=None,
            )
        )
        experiment["status"] = "failed" if error else "running"
        write_json(a.output / "experiment.json", experiment)
        print(
            json.dumps(
                dict(
                    event="experiment_end",
                    label=point["label"],
                    status=metadata["status"],
                    elapsed_s=metadata["total_elapsed_s"],
                )
            ),
            flush=True,
        )
        if error:
            raise error
    experiment["status"] = "completed"
    write_json(a.output / "experiment.json", experiment)


if __name__ == "__main__":
    main()
