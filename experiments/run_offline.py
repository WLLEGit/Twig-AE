
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import (
    select_runtime,
    command,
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
    if len(set(a.gpus.split(","))) != len(a.gpus.split(",")) or any(
        int(v) < 0 for v in a.gpus.split(",")
    ):
        raise ValueError("GPU IDs must be distinct and nonnegative")
    gb = a.platform == "gb10"
    models = ["4B", "9B", "27B"] if gb else ["4B", "9B", "27B", "122B-A10B"]
    method_groups = (
        [("ar", "adaserve"), ("tree", "twig")]
        if gb
        else [("ar", "tree", "adaserve", "twig")]
    )
    points = []
    for methods in method_groups:
        for model in models:
            for batch in [1, 2, 4, 8]:
                for method in methods:
                    label = f"{a.platform}-{model.lower()}-{method}-bs{batch}"
                    if a.only and label not in a.only:
                        continue
                    ids = a.gpus.split(",")[: 4 if model == "122B-A10B" else 1]
                    if len(ids) != (4 if model == "122B-A10B" else 1):
                        raise ValueError("122B requires four GPUs")
                    gpus = ",".join(ids)
                    nodes = (
                        48
                        if gb
                        else 32
                        if model == "27B"
                        else {1: 64, 2: 64, 4: 32, 8: 16}[batch]
                    )
                    fraction = (
                        (0.82 if model == "27B" else 0.8)
                        if gb
                        else 0.85
                        if model == "122B-A10B"
                        else 0.90
                        if model == "27B"
                        else 0.78
                        if batch < 4
                        else 0.84
                    )
                    kv = 16384 if not gb or model == "27B" else 49152
                    slots = (
                        None
                        if gb and model == "27B" and batch >= 4
                        else 64
                        if gb
                        else max(16, batch + 8)
                        if model == "122B-A10B"
                        else batch + 8
                        if model == "27B"
                        else max(64, 8 * batch)
                    )
                    path = a.models_root / ("Qwen3.5-" + model)
                    options = [
                        "--attention-backend",
                        "triton",
                        "--disable-custom-all-reduce",
                        "--mamba-scheduler-strategy",
                        "no_buffer",
                        "--mem-fraction-static",
                        fraction,
                        "--max-running-requests",
                        batch,
                        *(["--max-mamba-cache-size", slots] if slots is not None else []),
                        "--cuda-graph-bs",
                        *range(1, batch + 1),
                        "--disable-cuda-graph-padding",
                        "--trust-remote-code",
                        "--port",
                        30300 + int(ids[0]),
                        "--max-total-tokens",
                        kv,
                    ]
                    if len(ids) > 1:
                        options += ["--tp-size", len(ids)]
                    options += [
                        "--disable-piecewise-cuda-graph",
                        "--disable-radix-cache",
                        "--decode-log-interval",
                        50,
                    ]
                    if method != "ar":
                        options += [
                            "--speculative-algorithm",
                            "EAGLE",
                            "--speculative-draft-model-path",
                            path,
                            "--speculative-num-steps",
                            8,
                            "--speculative-eagle-topk",
                            4,
                            "--speculative-num-draft-tokens",
                            nodes,
                        ]
                    compact, dynamic = method == "twig", method in ("twig", "adaserve")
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
                        SGLANG_ENABLE_SPEC_V2=str(int(dynamic)),
                        LTS_SSM_PACKED=str(int(dynamic)),
                        SGLANG_DFLASH_TREE="0",
                    )
                    controls["CUDA_HOME"] = os.environ.get(
                        "CUDA_HOME", "/usr/local/cuda"
                    )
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
                        )
                    if dynamic:
                        cap = 64 if gb else 128
                        controls.update(
                            LTS_TREE_PRUNE="freeq",
                            LTS_FREEQ_RAGGED="1",
                            LTS_FREEQ_RAGGED_V4="1",
                            LTS_FREEQ_SMART="0",
                            LTS_ADASERVE_GRAPH="1",
                            LTS_ADASERVE_MAX_Q=str(cap),
                            LTS_ADASERVE_QCAP=str(cap),
                            LTS_ADASERVE_MASK_CTX=str(kv),
                            LTS_SKIP_EMPTY="1",
                            LTS_SPLIT_MASK="1",
                        )
                    if gb and (a.workspace / "deps/python3.12").is_dir():
                        controls["CPATH"] = str(a.workspace / "deps/python3.12")
                    cpu = (
                        None
                        if gb or model == "122B-A10B"
                        else f"{int(ids[0]) * 8}-{int(ids[0]) * 8 + 7}"
                    )
                    points.append(
                        dict(
                            label=label,
                            command=command(a.sglang, path, options, cpu),
                            environment=controls,
                            configuration=dict(
                                family="offline",
                                platform=a.platform,
                                model=str(path),
                                method=method,
                                batch=batch,
                                nodes=nodes,
                                depth=8,
                                topk=4,
                                precision="fast",
                                gpus=gpus,
                                fraction=fraction,
                                kv=kv,
                                ssm=slots,
                            ),
                            spec=dict(
                                model=model, method=method, bs=batch, nodes=nodes
                            ),
                        )
                    )
    if a.only and set(a.only) - {point["label"] for point in points}:
        raise ValueError("Unknown case label")
    return [select_runtime(point) for point in points]


def prepare_prompts(a, point):
    from transformers import AutoTokenizer

    source, order = (
        a.workspace / "inputs/mbpp.jsonl",
        a.workspace / "inputs/mbpp-order.json",
    )
    with source.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    indices = json.loads(order.read_text())
    if indices.get("source_sha256", sha256(source)) != sha256(source):
        raise ValueError("Sample order and dataset do not match")
    short = a.platform == "gb10" and point["configuration"]["method"] == "ar"
    selected = indices["ordered_indices"][: 32 if short else 64]
    if len(selected) != (32 if short else 64):
        raise ValueError("Insufficient MBPP inputs")
    tokenizer = AutoTokenizer.from_pretrained(
        point["configuration"]["model"], trust_remote_code=True, local_files_only=True
    )
    prompts = []
    for index in selected:
        text = rows[index]["prompt"]
        ids = tokenizer(text, add_special_tokens=True).input_ids
        prompts.append(
            tokenizer.decode(ids[:2048], skip_special_tokens=True)
            if len(ids) > 2048
            else text
        )
    sampling = dict(
        temperature=0, top_p=1, max_new_tokens=256 if short else 512, ignore_eos=False
    )
    import hashlib

    provenance = dict(
        source=str(source),
        source_sha256=sha256(source),
        ordered_indices=selected,
        prompt_sha256=hashlib.sha256(
            json.dumps(prompts, ensure_ascii=False).encode()
        ).hexdigest(),
        sampling=sampling,
        requests=len(prompts),
        gb10_short_ar=short,
    )
    return prompts, sampling, provenance


def measure(base, prompts, sampling, batch, out, phase):
    from client import stream_gen

    chosen = prompts[:batch] if phase == "warmup" else prompts
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=batch) as pool:
        outputs = list(
            pool.map(
                lambda prompt: stream_gen(
                    int(base.rsplit(":", 1)[1]),
                    prompt,
                    sampling["max_new_tokens"],
                    timeout=1800,
                    ignore_eos=False,
                ),
                chosen,
            )
        )
    if any(row["tpot_ms"] is None for row in outputs):
        raise ValueError("Missing per-request TPOT")
    mean = sum(row["tpot_ms"] for row in outputs) / len(outputs)
    result = dict(
        requests=len(outputs),
        mean_tpot_ms=mean,
        decode_tok_s=1000 * batch / mean,
        completion_tokens=sum(row["completion_tokens"] for row in outputs),
        elapsed_s=time.monotonic() - start,
        phase=phase,
    )
    write_json(out / (phase + "-requests.json"), outputs)
    write_json(out / (phase + "-metrics.json"), result)
    return result



def prepare_public_inputs(a):
    from server import public_rows, record_public_inputs

    inputs = a.workspace / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    source = inputs / "mbpp.jsonl"
    order = inputs / "mbpp-order.json"
    import fcntl

    with (inputs / ".mbpp.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = list(public_rows(a.workspace, "mbpp"))
        if len(rows) < 64:
            raise ValueError("The public MBPP test split must contain at least 64 examples")
        formatted = [dict(id="mbpp-" + str(i), dataset="mbpp", prompt=row["text"], reference=row["code"], meta={key: value for key, value in row.items() if key not in ("text", "code")}) for i, row in enumerate(rows)]
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in formatted)
        if source.exists():
            if source.read_text() != content:
                raise ValueError("Different MBPP preparation already exists; use a fresh workspace")
        else:
            source.write_text(content)
        expected_order = dict(ordered_indices=list(range(len(rows))), source_sha256=sha256(source))
        if order.exists():
            if json.loads(order.read_text()) != expected_order:
                raise ValueError("The prepared MBPP order changed")
        else:
            write_json(order, expected_order)
        metadata = a.workspace.parent / "datasets/mbpp/source.json"
        record_public_inputs(a.workspace, "offline", a.platform, [source, order], dict(dataset="google-research-datasets/mbpp", split="full/test",  source_manifest_sha256=sha256(metadata)))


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
    checksum = verify_inputs(a.workspace, "offline", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="offline",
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
        metadata = dict(
            status="starting",
            configuration=point["configuration"],
            command=point["command"],
            implementation=dict(
                head=commit, source=str(a.sglang / "python"), flags=point["environment"]
            ),
        )
        start = time.monotonic()
        print(
            json.dumps(dict(event="experiment_start", label=point["label"])), flush=True
        )
        failure = error = None
        try:
            if source_commit(a.sglang) != commit:
                raise RuntimeError("Serving commit changed during the sweep")
            prompts, sampling, provenance = prepare_prompts(a, point)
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
                batch = point["configuration"]["batch"]
                measure(base, prompts, sampling, batch, out, "warmup")
                metadata.update(
                    status="completed",
                    summary=measure(base, prompts, sampling, batch, out, "measured"),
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
