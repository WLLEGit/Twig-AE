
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
    dynamic = False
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
    (fraction, kv, ssm, context) = (0.85, 4096, 16, 4096)
    if args.model == "kimi":
        fraction = 0.8
    (seed, log, watchdog) = (814, 10, 120)
    cpu = (
        "16-31"
        if args.model == "kimi"
        else "32-47"
        if args.model == "nemotron"
        else "32-63"
    )
    launch = SimpleNamespace(
        family="models",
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
    backend = (
        "kda"
        if args.model in ("kimi", "ling")
        else "mamba2"
        if args.model == "nemotron"
        else "gdn"
    )
    env = {
        "CUDA_VISIBLE_DEVICES": gpus,
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "LTS_WY": str(int(compact and backend == "gdn")),
        "LTS_KDA": str(int(compact and backend == "kda")),
        "TWIG_MAMBA2": str(int(compact and backend == "mamba2")),
        "LTS_WY_DEPTH": str(d),
        "TWIG_GDN_PRECISION": args.precision,
        "SGLANG_ENABLE_SPEC_V2": str(int(args.model != "kimi")),
        "LTS_SSM_PACKED": str(int(dynamic)),
        "SGLANG_DFLASH_TREE": str(int(args.model == "kimi" and method != "ar")),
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
        env[flag] = str(int(False))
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
    if args.model == "kimi":
        env["TWIG_KDA_SOLVE_WARPS"] = "8"
        env["TWIG_KDA_VALUE_TILE"] = "32"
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
        *map(str, range(1, b + 1) if args.model == "ling" else sorted({1, b})),
        *[],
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
    command += ["--dtype", "bfloat16", "--moe-runner-backend", "triton"]
    command += [
        "--chunked-prefill-size",
        "1024",
        "--linear-attn-prefill-backend",
        "triton",
        "--linear-attn-decode-backend",
        "triton",
    ]
    if seed is not None:
        command += ["--random-seed", str(seed)]
    if log != 40:
        command += ["--decode-log-interval", str(log)]
    if watchdog != 300:
        command += ["--watchdog-timeout", str(watchdog)]
    if method != "ar":
        if args.model == "kimi":
            draft = None or str(Path(model).parent / "Kimi-Linear-48B-A3B-DFlash-240k")
            command += [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                draft,
                "--speculative-dflash-block-size",
                "9",
                "--speculative-draft-attention-backend",
                "triton",
            ]
        else:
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
            nodes=dict(kimi=32, ling=16, nemotron=32),
            depth=8,
            topk=4,
            precision=precision,
            gpus=gpu,
        ),
        spec=dict(counter_batch=counter_batch, counter_method=counter_method),
    )


def configurations(a):
    points = []
    for model in ["kimi", "ling", "nemotron"]:
        for method in ["ar", "tree", "twig"]:
            label = f"model-{model}-{method}"
            if a.only and label not in a.only:
                continue
            points.append(
                serving_point(
                    a, label, model, method, 4,
                    16 if model == "ling" else 32,
                )
            )
    points.append(kernel_point(a, "kernel-models", "models"))
    if a.only:
        if set(a.only) - {p["label"] for p in points}:
            raise ValueError("Unknown case label")
        points = [p for p in points if p["label"] in a.only]
    return points


def measure_models(a):
    import datetime
    import hashlib
    import importlib.util
    import json
    import os
    from pathlib import Path
    import statistics
    import subprocess
    import sys

    args = a
    R = a.workspace
    repo = a.sglang
    P = a.output
    P.mkdir(parents=True, exist_ok=False)
    output = P / (args.run + ".json")
    assert not output.exists(), "Do not overwrite an independent run"

    def cmd(*argv):
        return subprocess.check_output(argv, text=True).strip()

    inventory = cmd(
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory",
        "--format=csv,noheader",
    )
    processes = cmd(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader",
    )
    selected = next(
        (
            line.split(", ")
            for line in inventory.splitlines()
            if line.split(",")[0] == args.gpu
        )
    )
    assert (
        selected[1] not in processes
        and int(selected[3].split()[0]) < 256
    ), selected
    assert not cmd("git", "-C", str(repo), "status", "--porcelain")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TWIG_KDA_SOLVE_WARPS"] = "8"
    os.environ["TWIG_KDA_VALUE_TILE"] = "32"
    sys.path.insert(0, str(repo / "python"))
    import torch

    torch.manual_seed(814)
    report = dict(
        run=args.run,
        timing_order=args.order,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        head=cmd("git", "-C", str(repo), "rev-parse", "HEAD"),
        attention_tree=cmd(
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "HEAD:python/sglang/srt/layers/attention",
        ),
        python=sys.executable,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        gpu_inventory_before=inventory,
        compute_processes_before=processes,
        sources={},
        rows=[],
    )
    report["sources"][str(Path(__file__))] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    def module(name, path):
        report["sources"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location(name, path)
        obj = importlib.util.module_from_spec(spec)
        sys.modules[name] = obj
        spec.loader.exec_module(obj)
        return obj

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    def tensor_hash(x):
        y = x.detach().cpu().contiguous().view(torch.uint8)
        return hashlib.sha256(y.numpy().tobytes()).hexdigest()

    def fixture(name, tensors):
        path = P / (args.run + "-" + name.replace(" ", "-") + "-inputs.pt")
        assert not path.exists()
        torch.save(
            {key: value.detach().cpu() for (key, value) in tensors.items()}, path
        )
        return dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            tensors={
                key: dict(
                    shape=list(value.shape),
                    stride=list(value.stride()),
                    dtype=str(value.dtype),
                )
                for (key, value) in tensors.items()
            },
        )

    def timed_pair(row, tree_call, twig_call):
        methods = [("Tree", tree_call), ("Twig", twig_call)]
        if args.order == "Twig-first":
            methods.reverse()
        for name, call in methods:
            row[name] = timing(call)

    def error(out, ref, state=False):
        delta = out.double().reshape_as(ref) - ref
        nrms = (
            (delta.square().mean() / ref.square().mean().clamp_min(1e-30)).sqrt().item()
        )
        maximum = delta.abs().max().item()
        finite = bool(torch.isfinite(out).all())
        return dict(
            nrms=nrms,
            max_abs=maximum,
            finite=finite,
            passed=finite
            and nrms <= (0.001 if state else 0.01)
            and (maximum <= (0.002 if state else 0.02)),
        )

    def timing(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = fn()
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        (raw, clocks) = ([], [])
        for _ in range(1):
            clocks.append(
                cmd(
                    "nvidia-smi",
                    "-i",
                    args.gpu,
                    "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw",
                    "--format=csv,noheader",
                )
            )
            (start, end) = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(500):
                graph.replay()
            end.record()
            end.synchronize()
            raw.append(start.elapsed_time(end) * 1000 / 500)
        return dict(raw_us=raw, mean_us=statistics.mean(raw), clock_samples=clocks)

    (B, N) = (4, 32)
    parents_list = [0] + [0 if i <= 4 else i - 4 for i in range(1, N)]
    accepted_list = [29, 30, 31, 28]
    parents = torch.tensor([parents_list] * B, device="cuda", dtype=torch.int32)
    accepted = torch.tensor(accepted_list, device="cuda", dtype=torch.int32)
    slots = torch.arange(B, device="cuda", dtype=torch.int32)
    destinations = slots + B
    seq = slots.new_tensor([i * N for i in range(B + 1)])
    report["topology"] = dict(
        B=B,
        N_per_request={"Kimi Linear": N, "Ling": 16, "Nemotron": N},
        total_nodes={"Kimi Linear": B * N, "Ling": B * 16, "Nemotron": B * N},
        topk=4,
        max_edge_depth=8,
        default_parents=parents_list,
        default_accepted_nodes=accepted_list,
        default_parent_sha256=tensor_hash(parents),
    )

    def rand(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, device="cuda", dtype=torch.float32) * scale).to(
            dtype
        )

    def kda(name, tp, upstream_folder, lower_bound):
        N = 16 if name == "Ling" else 32
        parents_list = [0] + [0 if i <= 4 else i - 4 for i in range(1, N)]
        accepted_list = [N - 3, N - 2, N - 1, N - 4]
        parents = torch.tensor([parents_list] * B, device="cuda", dtype=torch.int32)
        accepted = torch.tensor(accepted_list, device="cuda", dtype=torch.int32)
        seq = slots.new_tensor([i * N for i in range(B + 1)])
        (H, K, V) = (32 // tp, 128, 128)
        serial = module(
            "serial_" + name,
            repo
            / "python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py",
        )
        import sglang.srt.layers.attention.fla as fla_package

        current_fla = repo / "python/sglang/srt/layers/attention/fla"
        if str(current_fla) not in fla_package.__path__:
            fla_package.__path__ = [str(current_fla), *list(fla_package.__path__)]
        for dependency in current_fla.glob("kda_*kernel.py"):
            report["sources"][str(dependency)] = hashlib.sha256(
                dependency.read_bytes()
            ).hexdigest()
        twig = module(
            "sglang.srt.layers.attention.fla._ae_kda_" + name.replace(" ", "_"),
            current_fla / "kda_factorized_kernel.py",
        )
        mixed = rand(1, B * N, 3 * H * K)
        (q, k, v) = [x.view(1, B * N, H, K) for x in mixed.split(H * K, -1)]
        (a, b) = (rand(B * N, H * K), rand(B * N, H))
        alog = torch.full((H,), -2.0, device="cuda")
        bias = rand(H * K, scale=0.1, dtype=torch.float32)
        states = rand(2 * B, H, V, K, scale=0.1, dtype=torch.float32)
        original = states.clone()
        snapshots = torch.empty(B, N, H, V, K, device="cuda", dtype=torch.float32)
        kw = dict(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=alog,
            dt_bias=bias,
            initial_state_source=states,
            initial_state_indices=slots,
            cu_seqlens=seq,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            use_qk_l2norm_in_kernel=True,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=slots,
            cache_steps=N,
            retrieve_parent_token=parents,
        )
        if lower_bound is not None:
            kw["lower_bound"] = lower_bound

        def tree_call():
            return serial.fused_sigmoid_gating_delta_rule_update(**kw)

        def twig_call():
            return twig.target_verify(
                q,
                k,
                v,
                a,
                b,
                A_log=alog,
                dt_bias=bias,
                states=states,
                slots=slots,
                batch_size=B,
                layer_id=814,
                parents=parents,
                lower_bound=lower_bound,
            )

        (so, to) = (tree_call().clone(), twig_call().clone())
        (qq, kk) = (q[0].double(), k[0].double())
        qq = qq / (qq.square().sum(-1, keepdim=True) + 1e-06).sqrt()
        kk = kk / (kk.square().sum(-1, keepdim=True) + 1e-06).sqrt()
        raw = a.double().view(B * N, H, K) + bias.double().view(H, K)
        gates = (
            -alog.double().exp()[None, :, None] * torch.nn.functional.softplus(raw)
            if lower_bound is None
            else lower_bound * torch.sigmoid(alog.double().exp()[None, :, None] * raw)
        )
        beta = torch.sigmoid(b.double())
        (refs, final) = ([], [])
        for bi in range(B):
            bank = []
            for i in range(N):
                j = bi * N + i
                ss = original[bi].double() if i == 0 else bank[parents_list[i]]
                ss = ss * gates[j].exp()[:, None, :]
                dv = (v[0, j].double() - torch.einsum("hvk,hk->hv", ss, kk[j])) * beta[
                    j, :, None
                ]
                ss = ss + dv[:, :, None] * kk[j, :, None, :]
                bank.append(ss)
                refs.append(torch.einsum("hvk,hk->hv", ss, qq[j]) * K ** (-0.5))
            final.append(bank[accepted_list[bi]])
        (ref, final) = (torch.stack(refs), torch.stack(final))
        tree_final = snapshots[slots, accepted].clone()
        twig.commit(
            states, twig.FACTORS[814, B][1], accepted, destinations=destinations
        )
        correctness = dict(
            Tree_output=error(so, ref),
            Twig_output=error(to, ref),
            Tree_accepted_state=error(tree_final, final, True),
            Twig_accepted_state=error(states[B:], final, True),
            source_state_unchanged=bool(torch.equal(states[:B], original[:B])),
        )
        row = dict(
            model=name,
            topology=dict(
                batch=B, nodes_per_request=N, parents=parents_list,
                accepted_nodes=accepted_list, parent_sha256=tensor_hash(parents),
            ),
            TP=tp,
            local_heads=H,
            K=K,
            V=V,
            activation_dtype="BF16",
            state_dtype="FP32",
            lower_bound=lower_bound,
            input_hashes={
                n: tensor_hash(t)
                for (n, t) in dict(
                    q=q, k=k, v=v, a=a, b=b, alog=alog, bias=bias, state=original
                ).items()
            },
            correctness=correctness,
            snapshot_bytes=snapshots.numel() * snapshots.element_size(),
        )
        assert all(
            (c["passed"] for c in correctness.values() if isinstance(c, dict))
        ), correctness
        assert correctness["source_state_unchanged"]
        row["fixture"] = fixture(
            name,
            dict(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=alog,
                dt_bias=bias,
                states=original,
                parents=parents,
                accepted=accepted,
            ),
        )
        timed_pair(row, tree_call, twig_call)
        row["speedup"] = row["Tree"]["mean_us"] / row["Twig"]["mean_us"]
        report["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)

    def mamba():
        (H, D, S, G) = (32, 64, 128, 4)
        serial = module(
            "serial_mamba",
            repo / "python/sglang/srt/layers/attention/mamba/ops/mamba_ssm.py",
        )
        twig = module(
            "twig_mamba",
            repo / "python/sglang/srt/layers/attention/mamba/ops/mamba_factorized.py",
        )
        x = rand(B, N, H, D, scale=0.2)
        dt0 = rand(B, N, H, scale=0.3) - 2
        dt = dt0.unsqueeze(-1).expand_as(x)
        (bb, cc) = (rand(B, N, G, S, scale=0.1), rand(B, N, G, S, scale=0.1))
        aa = -torch.ones(H, device="cuda")
        bias0 = rand(H, scale=0.1, dtype=torch.float32)
        aa_full = aa[:, None, None].expand(H, D, S)
        bias = bias0[:, None].expand(H, D)
        skip = torch.ones(H, D, device="cuda") * 0.5
        state = rand(2 * B, H, D, S, scale=0.1, dtype=torch.float32)
        original = state.clone()
        snapshots = torch.empty(B, N, H, D, S, device="cuda", dtype=torch.float32)
        (so, to) = (torch.empty_like(x), torch.empty_like(x))
        (px, pdt, pb, pc) = (x.clone(), dt0.clone(), bb.clone(), cc.clone())
        (pa, pbias, pp) = (aa.clone(), bias0.clone(), parents.clone())

        def tree_call():
            serial.selective_state_update(
                state,
                x,
                dt,
                aa_full,
                bb,
                cc,
                D=skip,
                dt_bias=bias,
                dt_softplus=True,
                state_batch_indices=slots,
                out=so,
                disable_state_update=True,
                intermediate_states_buffer=snapshots,
                cache_steps=N,
                retrieve_parent_token=parents,
                intermediate_state_indices=slots,
            )
            return so

        def twig_call():
            twig.pack_factors(
                x, dt, bb, cc, aa_full, bias, parents, px, pdt, pb, pc, pa, pbias, pp
            )
            twig.verify_chain(
                state,
                px,
                pdt.unsqueeze(-1).expand_as(px),
                aa_full,
                pb,
                pc,
                skip,
                bias,
                slots,
                to,
                parents=pp,
            )
            return to

        tree_call()
        twig_call()
        (so_saved, to_saved) = (so.clone(), to.clone())
        deltas = torch.nn.functional.softplus(dt0.double() + bias0.double())
        (ref, final) = ([], [])
        group = torch.arange(H, device="cuda") // (H // G)
        for bi in range(B):
            bank = []
            for i in range(N):
                ss = original[bi].double() if i == 0 else bank[parents_list[i]]
                d = deltas[bi, i]
                ss = (
                    ss * torch.exp(aa.double() * d)[:, None, None]
                    + (bb[bi, i, group].double() * d[:, None])[:, None, :]
                    * x[bi, i].double()[:, :, None]
                )
                bank.append(ss)
                ref.append(
                    (ss * cc[bi, i, group].double()[:, None, :]).sum(-1)
                    + x[bi, i].double() * skip.double()
                )
            final.append(bank[accepted_list[bi]])
        (ref, final) = (torch.stack(ref), torch.stack(final))
        tree_final = snapshots[slots, accepted].clone()
        commit_state = state.clone()
        twig.commit_factors(
            commit_state.unsqueeze(0),
            px.unsqueeze(0),
            pdt.unsqueeze(0),
            pb.unsqueeze(0),
            pa.unsqueeze(0),
            pbias.unsqueeze(0),
            slots,
            pp.unsqueeze(0),
            accepted,
        )
        correctness = dict(
            Tree_output=error(so_saved, ref),
            Twig_output=error(to_saved, ref),
            Tree_accepted_state=error(tree_final, final, True),
            Twig_accepted_state=error(commit_state[:B], final, True),
            source_state_unchanged=bool(torch.equal(state, original)),
        )
        row = dict(
            model="Nemotron",
            TP=2,
            local_heads=H,
            local_groups=G,
            head_dim=D,
            state_dim=S,
            activation_dtype="BF16",
            state_dtype="FP32",
            dt_dtype="BF16",
            correctness=correctness,
            input_hashes={
                n: tensor_hash(t)
                for (n, t) in dict(
                    x=x, dt=dt0, B=bb, C=cc, A=aa, bias=bias0, D=skip, state=original
                ).items()
            },
            snapshot_bytes=snapshots.numel() * snapshots.element_size(),
        )
        assert all(
            (c["passed"] for c in correctness.values() if isinstance(c, dict))
        ), correctness
        assert correctness["source_state_unchanged"]
        row["fixture"] = fixture(
            "Nemotron",
            dict(
                x=x,
                dt=dt0,
                B=bb,
                C=cc,
                A=aa,
                dt_bias=bias0,
                D=skip,
                states=original,
                parents=parents,
                accepted=accepted,
            ),
        )
        timed_pair(row, tree_call, twig_call)
        row["speedup"] = row["Tree"]["mean_us"] / row["Twig"]["mean_us"]
        report["rows"].append(row)
        save()
        print(json.dumps(row), flush=True)

    try:
        kda("Kimi Linear", 2, "upstream-tree-baseline-stage4", None)
        kda("Ling", 4, "upstream-ling-baseline-stage2", -5.0)
        mamba()
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        raise
    finally:
        report["gpu_after"] = cmd(
            "nvidia-smi",
            "-i",
            args.gpu,
            "--query-gpu=uuid,memory.used,clocks.current.sm,clocks.current.memory",
            "--format=csv,noheader",
        )
        save()


def prepare_prompts(args, launch):
    from transformers import AutoTokenizer

    b = Path(launch.workspace)
    (source, order_file) = (b / "inputs/math500.jsonl", None)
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
        text = row["problem"]
        text = tokenizer.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(text)
    maximum = 128
    if short:
        maximum //= 2
    sampling = dict(
        temperature=0,
        top_p=1,
        max_new_tokens=maximum,
        ignore_eos="models"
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



def prepare_public_inputs(a):
    from server import public_rows, record_public_inputs

    source = a.workspace / "inputs/math500.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    rows = list(public_rows(a.workspace, "math500"))
    if len(rows) != 500:
        raise ValueError("Expected the complete public MATH-500 dataset")
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if source.exists() and source.read_text() != content:
        raise ValueError("Different MATH-500 source already exists")
    source.write_text(content)
    record_public_inputs(a.workspace, "models", a.platform, [source], dict(dataset="HuggingFaceH4/MATH-500", source_manifest_sha256=sha256(a.workspace.parent / "datasets/math500/source.json")))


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
        worker.order = "Tree-first"
        measure_models(worker)
        return
    if a.dry_run:
        for point in points:
            print(json.dumps(point))
        return
    memory_scope(a.platform, a.dry_run)
    commit = source_commit(a.sglang)
    prepare_public_inputs(a)
    checksum = verify_inputs(a.workspace, "models", a.platform)
    a.output.mkdir(parents=True, exist_ok=False)
    experiment = dict(
        experiment="models",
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
                report = json.loads((out / (point["label"] + ".json")).read_text())
                if report["status"] != "complete" or len(report["rows"]) != 3:
                    raise ValueError("Incomplete model-kernel report")
                metadata.update(
                    status="completed", summary=dict(report=point["label"] + ".json")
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
                    argv, controls, a.sglang, point["configuration"]["gpus"], out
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
