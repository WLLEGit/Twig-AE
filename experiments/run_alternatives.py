
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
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
    dynamic = method == "adaserve"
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
        family="alternatives",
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
    if method.startswith("ls") or method.startswith("am"):
        env["TWIG_GDN_ALTERNATIVE"] = (
            "layer_sync" if method.startswith("ls") else "ancestor_masked"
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
    for method in ["tree", "ls", "am", "ls-compact", "am-compact", "twig"]:
        points.append(serving_point(a, "alternatives-" + method, "9B", method, 4, 32))
    points.append(kernel_point(a, "kernel-alternatives-9b", "alternatives"))
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return [select_runtime(point) for point in points]


def measure_alternatives(a):
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import time

    base = a.workspace
    repo = a.sglang
    sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    assert (
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        == sha
    )
    assert not subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip()
    assert a.gpu >= 0
    assert not subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(a.gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    for key in list(os.environ):
        if key.startswith(("LTS_", "TWIG_", "LEVELSYNC_")):
            del os.environ[key]
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(a.gpu),
        LTS_WY_DEPTH="8",
        DYN_DEPTH="8",
        TWIG_GDN_PRECISION=a.precision,
    )
    sys.path.insert(0, str(repo / "python"))
    import torch
    from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update as serial,
    )
    from sglang.srt.layers.attention.fla import lts_wy_kernel as common
    from sglang.srt.twig.precision import uniform_solver

    high = uniform_solver()
    from sglang.srt.twig.alternatives import level_compact, prefill_compact
    from sglang.srt.twig.alternatives.level_full import levelsync
    from sglang.srt.twig.alternatives.snapshot import verify_snapshot, _BANKS
    from sglang.srt.twig.alternatives.replay import launch

    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    (B, N) = (4, 32)
    capture_root = a.captures
    files = sorted(capture_root.glob("layer00-*.pt"))[:B]
    assert len(files) == B
    raw = [torch.load(f, map_location="cuda", weights_only=False) for f in files]
    x = {
        name: torch.cat([d[name][:, :N] for d in raw], 1).contiguous()
        for name in ["q", "k", "v"]
    }
    x.update(
        {
            name: torch.cat([d[name][:N] for d in raw], 0).contiguous()
            for name in ["a", "b"]
        }
    )
    x.update(A_log=raw[0]["A_log"], dt_bias=raw[0]["dt_bias"])
    assert all(
        (
            torch.equal(d["A_log"], x["A_log"])
            and torch.equal(d["dt_bias"], x["dt_bias"])
            for d in raw
        )
    )
    parent = torch.cat([d["retrieve_parent_token"][:, :N] for d in raw], 0).contiguous()
    states = torch.cat([d["ssm_states"] for d in raw], 0).contiguous()
    (Hk, Hv, K, V) = (
        x["q"].shape[2],
        x["v"].shape[2],
        x["k"].shape[3],
        x["v"].shape[3],
    )
    idx = torch.arange(B, device="cuda", dtype=torch.int32)
    seq = torch.arange(B + 1, device="cuda", dtype=torch.int32) * N
    cache = torch.empty(B, N, Hv, V, K, device="cuda", dtype=states.dtype)
    dst = states.clone()
    leaves = []
    for row in parent.cpu().tolist():
        depths = [0]
        for node in range(1, N):
            assert 0 <= row[node] < node
            depths.append(depths[row[node]] + 1)
        leaves.append(max(range(N), key=depths.__getitem__))
    leaf = idx.new_tensor(leaves)
    flat = (idx * N + leaf).long()
    kw = dict(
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
        cache_steps=N,
        retrieve_parent_token=parent,
    )
    post = torch.cat([x[name][0].flatten(1) for name in ["q", "k", "v"]], -1).float()
    one = torch.ones(1, device="cuda")

    def gather():
        torch.index_select(cache.reshape(B * N, Hv, V, K), 0, flat, out=dst)

    def tree():
        output = serial(**kw)
        gather()
        return output

    def level():
        output = levelsync(**kw, _layer_id=0)
        gather()
        return output

    def compact(solver):
        (_, _, _, g, beta) = common.gdn_prep(
            x["q"][0],
            x["k"][0],
            x["v"][0],
            x["a"],
            x["b"],
            x["A_log"],
            x["dt_bias"],
            Hk,
            Hv,
            B * N,
            "cuda",
            gating_only=True,
        )
        (strict, inclusive, depth) = common.build_round_mask(parent, N, "cuda", B)
        sp = common.sp_gather_transpose(states, idx)
        (output, u, lp, kn) = solver(
            post, g, beta, sp, strict, inclusive, depth, Hk, Hv, K, V, Hk * K, N, B, 900
        )
        for b in range(B):
            common.commit_slot_compact(
                u[b * N : (b + 1) * N],
                lp[b * N : (b + 1) * N],
                kn[b * N : (b + 1) * N],
                sp[b],
                dst,
                idx[b : b + 1],
                one,
                inclusive[b],
                leaf[b : b + 1],
                dst.stride(0),
                True,
            )
        return output

    def masked():
        os.environ["TWIG_GDN_ALTERNATIVE"] = "ancestor_masked"
        output = verify_snapshot(
            x["A_log"],
            x["dt_bias"],
            x["q"],
            x["k"],
            x["v"],
            x["a"],
            x["b"],
            ssm_states=states,
            cache_indices=idx,
            query_start_loc=seq,
            intermediate_states_buffer=cache,
            intermediate_state_indices=idx,
            cache_steps=N,
            retrieve_parent_token=parent,
            layer_id=0,
        )
        launch(_BANKS[states.data_ptr(), B], dst, idx, leaf)
        return output

    functions = dict(
        tree=tree,
        levelsync=level,
        prefill_replay=masked,
        levelsync_compact=lambda: compact(level_compact.solve),
        prefill_compact=lambda: compact(prefill_compact.solve),
        twig_compact=lambda: compact(high.wy_verify_batched),
    )
    reference = tree().clone()
    reference_state = dst.clone()
    rows = {}
    for name, fn in functions.items():
        output = fn().clone()
        diff = output.reshape_as(reference).float() - reference.float()
        state_diff = dst - reference_state
        assert torch.isfinite(output).all() and torch.isfinite(dst).all()
        error = (diff.square().mean() / reference.float().square().mean()).sqrt().item()
        state_error = (
            (state_diff.square().mean() / reference_state.square().mean()).sqrt().item()
        )
        assert error < 0.03 and state_error < 0.03, (name, error, state_error)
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
        for _ in range(200):
            graph.replay()
        t1.record()
        t1.synchronize()
        rows[name] = dict(
            kernel_us=t0.elapsed_time(t1) * 1000 / 200,
            output_vs_tree_nrmse=error,
            state_vs_tree_nrmse=state_error,
        )
        print(json.dumps(dict(method=name, **rows[name])), flush=True)
    report = dict(
        commit=sha,
        captures={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        methods=rows,
        elapsed_s=time.monotonic() - start,
    )
    (out / "kernel-results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(event="end", elapsed_s=report["elapsed_s"])), flush=True)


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
    count = 32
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
    maximum = 256
    if short:
        maximum //= 2
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="alternatives"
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
    from client import common_boundary

    b = copy.copy(a)
    b.method = point["configuration"]["method"]
    b.dataset = point["spec"]["dataset"]
    (prompts, sampling, provenance) = prepare_prompts(
        b, SimpleNamespace(**point["configuration"])
    )
    write_json(out / "input-provenance.json", provenance)
    summary = None
    for phase in ["warmup", "measured"]:
        summary = common_boundary(
            base, prompts, sampling, point["configuration"]["batch"]
        )
        summary["phase"] = phase
        write_json(out / (phase + "-metrics.json"), summary)
    return summary


def prepare_public_inputs(a, points):
    from run_offline import prepare_public_inputs as prepare_mbpp
    from run_kernel import prepare_public_captures
    from server import record_public_inputs

    prepare_mbpp(a)
    paths = [a.workspace / "inputs/mbpp.jsonl", a.workspace / "inputs/mbpp-order.json"]
    if any(point["measurement"] != "serving" for point in points):
        paths += prepare_public_captures(a)
    record_public_inputs(a.workspace, "alternatives", a.platform, paths, dict())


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
        worker.gpu = int(point["configuration"]["gpus"])
        worker.counter_batch = None
        worker.counter_method = point["spec"].get("counter_method")
        worker.captures = a.workspace / "inputs/captures" / "gdn-9b"
        measure_alternatives(worker)
        return
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_inputs(a, points)
    checksum = verify_inputs(a.workspace, "alternatives", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="alternatives",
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
                report = json.loads((out / "kernel-results.json").read_text())
                if len(report["methods"]) != 6:
                    raise ValueError("Incomplete alternative-kernel report")
                metadata.update(
                    status="completed", summary=dict(report="kernel-results.json")
                )
            else:
                out.mkdir()
                controls = dict(point["environment"])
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
