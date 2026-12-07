
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import (
    select_runtime,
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
    (kv, ssm) = (
        (79872, 48)
        if method in ("tree", "adaserve")
        else (262144, 160)
    )
    if gb:
        kv, ssm = None, None
    launch = SimpleNamespace(
        family="online",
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
        env[flag] = str(int(compact))
    if compact:
        env.update(
            LTS_WY_FILLSSM="0",
            LTS_WY_RAGGED=str(int(dynamic)),
            LTS_WY_RAGGED_COMMIT=str(int(dynamic)),
            LTS_WY_RAGGED_FUSE_G1_GQK="0",
        )
    if gb:
        env["TWIG_RETAIN_SPEC_STATE"] = "0"
    if dynamic:
        cap = 256 if gb else 64
        qcap = cap
        if gb:
            (cap, qcap) = (125 if method == "adaserve" else 256, 64)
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


def configurations(a):
    settings = []
    for method in ["ar", "tree", "adaserve", "twig"]:
        settings.append(
            (
                f"online-main-{method}",
                "27B" if a.platform == "gb10" else "122B-A10B",
                method,
                2,
                32,
                "Open-SWE-Traces",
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
    for point in points:
        point["trace"] = str(
            a.workspace
            / "inputs/online"
            / a.platform
            / ("main" if a.platform == "gb10" else "r125-g10")
        )
    return [select_runtime(point) for point in points]


def measure(base, point, out):
    import requests
    from client import replay_sessions

    platform = point["configuration"]["platform"]
    trace = Path(point["trace"])
    sources = [trace / "sessions.jsonl", trace / "schedule.jsonl"]
    schedule = [
        json.loads(line) for line in sources[1].read_text().splitlines() if line.strip()
    ]
    expected = sum(len(row["turns"]) for row in schedule)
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
            gap_scale=2 if platform == "gb10" else 1,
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
        gap_scale=2 if platform == "gb10" else 1,
    )
    if summary["errors"] or summary["successful_requests"] != expected:
        raise RuntimeError("Incomplete online replay")
    write_json(out / "online-summary.json", summary)
    return summary



def prepare_public_trace(a, experiment="online", rates=None):
    import random
    import statistics
    from transformers import AutoTokenizer
    from server import public_rows, record_public_inputs

    gb = a.platform == "gb10"
    count, turns = (8, 40) if gb else (16, 20)
    model = a.models_root / ("Qwen3.5-27B" if gb else "Qwen3.5-122B-A10B")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    source = a.workspace.parent / "datasets/online/source.json"
    source_hash = sha256(source)
    root = a.workspace / "inputs/online" / a.platform
    root.mkdir(parents=True, exist_ok=True)
    chosen_file = root / "selected-sessions.jsonl"
    selection_file = root / "selection.json"
    if selection_file.exists():
        selection = json.loads(selection_file.read_text())
        if selection.get("preparation") != "public-datasets-v1" or selection["source_manifest_sha256"] != source_hash or selection["turns_per_session"] != turns:
            raise ValueError("Different online preparation exists; use a fresh workspace")
        if sha256(chosen_file) != selection["sessions_sha256"]:
            raise ValueError("Selected public sessions changed")
        selected = [json.loads(line) for line in chosen_file.read_text().splitlines()]
    else:
        candidates = []
        inspected, invalid = 0, 0
        for row in public_rows(a.workspace, "online"):
            inspected += 1
            messages = copy.deepcopy(row.get("messages") or row.get("trajectory"))
            if not messages:
                continue
            positions = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
            if len(positions) < 40:
                continue
            try:
                for message in messages:
                    for call in message.get("tool_calls") or []:
                        fn = call["function"]
                        if isinstance(fn.get("arguments"), str):
                            fn["arguments"] = json.loads(fn["arguments"])
                            if not isinstance(fn["arguments"], dict):
                                raise ValueError("Tool arguments are not an object")
                tools = row.get("tools") or None
                text = tokenizer.apply_chat_template(messages[:positions[39]], tools=tools, add_generation_prompt=True, tokenize=False)
                if len(tokenizer(text)["input_ids"]) + 512 > 65536:
                    continue
                lengths, budgets = [], []
                for index in positions[:40]:
                    prefix = tokenizer.apply_chat_template(messages[:index], tools=tools, add_generation_prompt=True, tokenize=False)
                    complete = tokenizer.apply_chat_template(messages[:index + 1], tools=tools, add_generation_prompt=False, tokenize=False)
                    length = len(tokenizer(prefix)["input_ids"])
                    lengths.append(length)
                    budgets.append(min(512, max(16, len(tokenizer(complete)["input_ids"]) - length)))
                if max(lengths) + 512 > 65536:
                    continue
            except (TypeError, ValueError, KeyError):
                invalid += 1
                continue
            sid = str(row.get("trajectory_id") or row.get("instance_id") or inspected)
            session = dict(session_id=sid, messages=messages, tools=tools, turns=[dict(msg_idx=index, max_new=budget) for index, budget in zip(positions[:turns], budgets[:turns])])
            candidates.append((statistics.mean(lengths[:turns]), max(lengths[:turns]), sid, session, lengths[:turns]))
            if len(candidates) == 52:
                break
        if len(candidates) < count:
            raise ValueError("Too few 40-turn public sessions fitting 64K: " + str(len(candidates)))
        candidates.sort(key=lambda item: item[:3])
        selected = [item[3] for item in candidates[:count]]
        all_lengths = [length for item in candidates[:count] for length in item[4]]
        chosen_file.write_text("".join(json.dumps(session, ensure_ascii=False) + "\n" for session in selected))
        selection = dict(preparation="public-datasets-v1", source_manifest_sha256=source_hash,   source_rows_inspected=inspected, invalid_rows=invalid, eligible_candidates=len(candidates), sessions=count, turns_per_session=turns, requests=count * turns, mean_input_tokens=statistics.mean(all_lengths), max_input_tokens=max(all_lengths), selected_ids=[session["session_id"] for session in selected], sessions_sha256=sha256(chosen_file), teacher_forced_history=True, model=str(model))
        write_json(selection_file, selection)
        print(json.dumps(dict(event="online_inputs_prepared", **selection)), flush=True)
    rates = rates or [("main" if gb else "r125-g10", 0.125)]
    paths = [chosen_file, selection_file]
    for label, rate in rates:
        target = root / label
        target.mkdir(parents=True, exist_ok=True)
        (target / "sessions.jsonl").write_bytes(chosen_file.read_bytes())
        rng, start, schedule = random.Random(198327374), 0.0, []
        for session in selected:
            start += rng.expovariate(rate)
            schedule.append(dict(session_id=session["session_id"], start_ts=start, turns=[dict(turn, gap=10) for turn in session["turns"]]))
        (target / "schedule.jsonl").write_text("".join(json.dumps(item) + "\n" for item in schedule))
        write_json(target / "schedule.manifest.json", dict(lambda_sessions_per_s=rate, seed=198327374, sessions=count, requests=count * turns, turn_gap_s=10, source_manifest_sha256=source_hash))
        paths += [target / name for name in ["sessions.jsonl", "schedule.jsonl", "schedule.manifest.json"]]
    record_public_inputs(a.workspace, experiment, a.platform, paths, selection)


def main(argv=None):
    a = parse(argv)
    points = configurations(a)
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_trace(a)
    checksum = verify_inputs(a.workspace, "online", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="online",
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
