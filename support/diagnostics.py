
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import weakref


class StorageCatalog:
    def __init__(self, is_tensor):
        self.is_tensor = is_tensor
        self.rows = {}

    def collect(self, value, path, category, depth=0):
        if self.is_tensor(value):
            if value.device.type != "cuda" or value.numel() == 0:
                return
            storage = value.untyped_storage()
            size = storage.nbytes()
            key = (str(value.device), storage.data_ptr())
            row = self.rows.setdefault(
                key,
                dict(
                    device=str(value.device),
                    bytes=size,
                    shape=list(value.shape),
                    dtype=str(value.dtype),
                    categories=[],
                    paths=[],
                    aliases=0,
                ),
            )
            if row["bytes"] != size:
                raise RuntimeError("Aliased storage has inconsistent capacities")
            if category not in row["categories"]:
                row["categories"].append(category)
            if len(row["paths"]) < 12:
                row["paths"].append(path)
            row["aliases"] += 1
        elif depth < 8 and isinstance(value, dict):
            for key, child in value.items():
                self.collect(child, path + "." + str(key), category, depth + 1)
        elif depth < 8 and isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                self.collect(child, path + "." + str(index), category, depth + 1)

    def union_bytes(self, categories):
        return sum(
            row["bytes"]
            for row in self.rows.values()
            if set(row["categories"]) & set(categories)
        )


def collect(runners, torch):
    catalog = StorageCatalog(torch.is_tensor)
    roles = []
    for role, runner in runners.items():
        roles.append(
            dict(
                role=role,
                model=type(runner.model).__name__,
                kv_pool=type(runner.token_to_kv_pool).__name__,
            )
        )
        for name, parameter in runner.model.named_parameters():
            catalog.collect(parameter, role + ".parameters." + name, "weights")
        for name, buffer in runner.model.named_buffers():
            catalog.collect(buffer, role + ".buffers." + name, "model_buffers")
        pool = runner.token_to_kv_pool
        for child_name in ["full_kv_pool", "swa_kv_pool"]:
            child = getattr(pool, child_name, None)
            if child is not None:
                for name in ["k_buffer", "v_buffer", "kv_buffer"]:
                    catalog.collect(
                        getattr(child, name, None),
                        role + ".kv." + child_name + "." + name,
                        "kv_cache",
                    )
        for name in ["k_buffer", "v_buffer", "kv_buffer"]:
            catalog.collect(getattr(pool, name, None), role + ".kv." + name, "kv_cache")
        mamba = getattr(runner.req_to_token_pool, "mamba_pool", None)
        cache = getattr(mamba, "mamba_cache", None)
        if cache is not None:
            for name in ["conv", "temporal"]:
                catalog.collect(
                    getattr(cache, name), role + ".mamba." + name, "persistent_ssm"
                )
            catalog.collect(
                getattr(cache, "intermediate_ssm", None),
                role + ".mamba.intermediate_ssm",
                "snapshot_states",
            )
            catalog.collect(
                getattr(cache, "intermediate_conv_window", None),
                role + ".mamba.intermediate_conv_window",
                "speculative_conv",
            )
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith(
            ("sglang.srt.layers.attention.fla.lts_wy", "sglang.srt.twig.")
        ):
            continue
        for key, value in list(vars(module).items()):
            if not key.startswith("__"):
                catalog.collect(value, name + "." + key, "solver_storage")
    weights = catalog.union_bytes(["weights"])
    persistent = catalog.union_bytes(["kv_cache", "persistent_ssm"])
    if any(
        "weights" in row["categories"]
        and set(row["categories"]) & {"kv_cache", "persistent_ssm"}
        for row in catalog.rows.values()
    ):
        raise RuntimeError(
            "Weight storage unexpectedly aliases persistent cache storage"
        )
    if not weights or not persistent or not catalog.union_bytes(["kv_cache"]):
        raise RuntimeError("Incomplete weight/cache storage accounting")
    return dict(
        roles=roles,
        weight_storage_bytes=weights,
        persistent_cache_bytes=persistent,
        kv_cache_bytes=catalog.union_bytes(["kv_cache"]),
        persistent_ssm_bytes=catalog.union_bytes(["persistent_ssm"]),
        snapshot_state_bytes=catalog.union_bytes(["snapshot_states"]),
        speculative_conv_bytes=catalog.union_bytes(["speculative_conv"]),
        solver_reachable_storage_bytes=catalog.union_bytes(["solver_storage"]),
        storages=list(catalog.rows.values()),
    )


def install_memory():
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.managers.scheduler_profiler_mixin import SchedulerProfilerMixin

    if getattr(ModelRunner.forward, "_ae_memory", False):
        return
    root = Path(os.environ["AE_MEMORY_OUTPUT"])
    runners = weakref.WeakValueDictionary()
    old_forward, old_stop = ModelRunner.forward, SchedulerProfilerMixin.stop_profile

    @functools.wraps(old_forward)
    def forward(self, *args, **kwargs):
        runners["draft" if self.is_draft_worker else "target"] = self
        return old_forward(self, *args, **kwargs)

    @functools.wraps(old_stop)
    def stop_profile(self, *args, **kwargs):
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        report = collect(runners, torch)
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        residual = (
            reserved - report["weight_storage_bytes"] - report["persistent_cache_bytes"]
        )
        if residual < 0 or reserved < allocated:
            raise RuntimeError("Allocator/storage accounting does not reconcile")
        report.update(
            rank=self.tp_rank,
            device=torch.cuda.current_device(),
            allocated_before_release=allocated_before,
            reserved_before_release=reserved_before,
            allocated_after_release=allocated,
            reserved_after_release=reserved,
            nonweight_noncache_resident_bytes=residual,
            units="bytes",
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            launch_commit=json.loads((root / "results.json").read_text())[
                "implementation"
            ]["head"],
        )
        (root / f"memory-rank{self.tp_rank}.json").write_text(
            json.dumps(report, indent=2)
        )
        return old_stop(self, *args, **kwargs)

    forward._ae_memory = True
    ModelRunner.forward = forward
    SchedulerProfilerMixin.stop_profile = stop_profile


def install_paired():
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
    from sglang.srt.layers.attention.linear import gdn_backend
    from sglang.srt.speculative.eagle_utils import verify_tree_greedy_func

    if getattr(ModelRunner.forward, "_ae_paired", False):
        return
    root = Path(os.environ["AE_SHADOW_OUTPUT"])
    original_forward, original_verify = (
        ModelRunner.forward,
        TritonGDNKernel.target_verify,
    )
    signature = inspect.signature(original_verify)
    phase, seen, scratch = None, set(), {}

    def error(value, ref):
        delta = value.double() - ref.double()
        if not torch.isfinite(delta).all():
            raise RuntimeError("Nonfinite paired logits")
        return dict(
            nrmse=float(delta.norm() / ref.double().norm().clamp_min(1e-30)),
            max_abs=float(delta.abs().max()),
        )

    def reference(x):
        q, k, v = (x[name][0].double() for name in ("q", "k", "v"))
        hk, hv, dk = k.shape[1], v.shape[1], k.shape[-1]
        q, k = q.repeat_interleave(hv // hk, 1), k.repeat_interleave(hv // hk, 1)
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / dk**0.5
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        gates = -x["A_log"].double().exp() * torch.nn.functional.softplus(
            x["a"].double() + x["dt_bias"].double(), beta=1, threshold=20
        )
        beta = x["b"].double().sigmoid()
        initial = (
            x["ssm_states"][x["cache_indices"].long()][0].double().transpose(-1, -2)
        )
        parents = x["retrieve_parent_token"].flatten().tolist()[: len(q)]
        states, outputs = [], []
        for index, parent in enumerate(parents):
            if not (index == 0 or parent < 0 or parent == index or parent < index):
                raise RuntimeError("Expected topological proposal ordering")
            state = (
                initial
                if index == 0 or parent < 0 or parent == index
                else states[parent]
            )
            state = state * gates[index, :, None, None].exp()
            update = beta[index, :, None] * (
                v[index] - (k[index, :, :, None] * state).sum(-2)
            )
            state = state + k[index, :, :, None] * update[:, None, :]
            states.append(state)
            outputs.append((q[index, :, :, None] * state).sum(-2))
        return torch.stack(outputs)

    def verify(self, *args, **kwargs):
        if phase not in ("fp64", "serial", "serial_repeat"):
            return original_verify(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        x = dict(bound.arguments)
        x.pop("self")
        x.update(x.pop("kwargs", {}))
        n, hv, dv, dk = (
            x["q"].shape[1],
            x["v"].shape[2],
            x["v"].shape[3],
            x["k"].shape[3],
        )
        key = (n, hv, dv, dk)
        if key not in scratch:
            scratch[key] = torch.empty(
                1, n, hv, dv, dk, device=x["v"].device, dtype=x["ssm_states"].dtype
            )
        kw = dict(
            x,
            intermediate_states_buffer=scratch[key],
            intermediate_state_indices=torch.zeros(
                1, device=x["v"].device, dtype=torch.int32
            ),
        )
        previous = os.environ["LTS_WY"]
        os.environ["LTS_WY"] = "0"
        try:
            output = original_verify(self, **kw)
        finally:
            os.environ["LTS_WY"] = previous
        return (
            reference(x).to(output.dtype).reshape_as(output)
            if phase == "fp64"
            else output
        )

    def decision(fb, logits):
        s, batch = fb.spec_info, fb.batch_size
        nodes = s.draft_token_num
        predicts, accepted, counts = verify_tree_greedy_func(
            predicts=torch.zeros(
                batch * nodes, device=logits.device, dtype=torch.int32
            ),
            accept_index=torch.full(
                (batch, s.spec_steps + 1), -1, device=logits.device, dtype=torch.int32
            ),
            accept_token_num=torch.empty(
                batch, device=logits.device, dtype=torch.int32
            ),
            candidates=s.draft_token.reshape(batch, nodes),
            retrieve_index=s.retrieve_index,
            retrieve_next_token=s.retrieve_next_token,
            retrieve_next_sibling=s.retrieve_next_sibling,
            target_predict=logits.argmax(-1).reshape(batch, nodes),
            topk=s.topk,
        )
        return dict(
            indices=accepted.cpu().tolist(),
            counts=counts.cpu().tolist(),
            predictions=[predicts[row[row >= 0]].cpu().tolist() for row in accepted],
        )

    def paired(self, fb, *args, **kwargs):
        nonlocal phase
        active_path = root / "active.json"
        if (
            self.is_draft_worker
            or not fb.forward_mode.is_target_verify()
            or not active_path.exists()
        ):
            return original_forward(self, fb, *args, **kwargs)
        active = json.loads(active_path.read_text())
        position = int(fb.seq_lens[0]) - active["prompt_tokens"]
        target = next(
            (
                t
                for t in active["sample_positions"]
                if position >= t and (active["id"], t) not in seen
            ),
            None,
        )
        if target is None:
            return original_forward(self, fb, *args, **kwargs)
        if fb.batch_size != 1 or fb.spec_info.draft_token_num != 32:
            raise RuntimeError("Paired diagnostic requires B1/N32")
        seen.add((active["id"], target))
        cache = self.req_to_token_pool.mamba_pool.mamba_cache
        temporal, conv = cache.temporal.clone(), [x.clone() for x in cache.conv]
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        logits, old_flag, previous = {}, gdn_backend._LTS_WY, os.environ["LTS_WY"]
        try:
            for name in ("fp64", "serial", "serial_repeat", "twig"):
                cache.temporal.copy_(temporal)
                for dest, source in zip(cache.conv, conv):
                    dest.copy_(source)
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng)
                phase = name
                os.environ["LTS_WY"] = "1" if name == "twig" else "0"


                gdn_backend._LTS_WY = True
                result = original_forward(self, fb, *args, **kwargs)
                logits[name] = result.logits_output.next_token_logits.detach().clone()
            if not torch.equal(logits["serial"], logits["serial_repeat"]):
                raise RuntimeError("Serial shadow replay is not idempotent")
            context = dict(
                request_id=active["id"],
                generated_position=position,
                sample_position=target,
                candidate_nodes=32,
            )
            for name in ("serial", "twig"):
                row = dict(
                    **context,
                    variant=name,
                    error=error(logits[name], logits["fp64"]),
                    pair_error=error(logits[name], logits["serial"]),
                    top1_vs_reference=int(
                        (logits[name].argmax(-1) != logits["fp64"].argmax(-1)).sum()
                    ),
                    top1_vs_serial=int(
                        (logits[name].argmax(-1) != logits["serial"].argmax(-1)).sum()
                    ),
                    decision=decision(fb, logits[name]),
                    serial_decision=decision(fb, logits["serial"]),
                )
                with (root / "paired.jsonl").open("a") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            torch.save(
                dict(context=context, logits={k: v.cpu() for k, v in logits.items()}),
                root / f"logits-{active['id']}-{target}.pt",
            )
        finally:
            phase = None
            os.environ["LTS_WY"] = previous
            gdn_backend._LTS_WY = old_flag
        return result

    paired._ae_paired = True
    TritonGDNKernel.target_verify = verify
    ModelRunner.forward = paired
    (root / f"installed-{os.getpid()}.json").write_text(
        json.dumps(
            dict(
                pid=os.getpid(),
                model_runner=inspect.getfile(ModelRunner),
                kernel=inspect.getfile(TritonGDNKernel),
            )
        )
    )


def install_profile():
    if os.environ.get("AE_SERVER_PROVIDER") != "pypi":
        os.environ["LTS_NVTX"] = "1"
    import functools
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner

    if not getattr(ModelRunner.forward, "_ae_profile", False):
        original = ModelRunner.forward

        @functools.wraps(original)
        def forward(self, batch, *args, **kwargs):
            role = "draft" if self.is_draft_worker else "target"
            mode = batch.forward_mode.name.lower()
            with torch.cuda.nvtx.range("ae." + role + "." + mode):
                return original(self, batch, *args, **kwargs)

        forward._ae_profile = True
        ModelRunner.forward = forward
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )

    if not getattr(EAGLEDraftCudaGraphRunner.replay, "_ae_profile", False):
        original_replay = EAGLEDraftCudaGraphRunner.replay

        @functools.wraps(original_replay)
        def replay(self, *args, **kwargs):
            with torch.cuda.nvtx.range("ae.draft.tree_round"):
                return original_replay(self, *args, **kwargs)

        replay._ae_profile = True
        EAGLEDraftCudaGraphRunner.replay = replay
    if os.environ.get("AE_SERVER_PROVIDER") == "pypi":
        return
    from sglang.srt.twig import state_commit
    from sglang.srt.speculative import eagle_info_v2

    def annotate(module, name, label):
        function = getattr(module, name)
        if getattr(function, "_ae_profile", False):
            return

        @functools.wraps(function)
        def measured(*args, **kwargs):
            with torch.cuda.nvtx.range(label):
                return function(*args, **kwargs)

        measured._ae_profile = True
        setattr(module, name, measured)

    annotate(state_commit, "commit_gdn_prefix_states", "ae.prefix_state_commit")
    annotate(eagle_info_v2, "_seqpin_consume", "ae.seqpin_consume")



def install_capture():
    import torch
    from sglang.srt.layers.attention.fla import fused_sigmoid_gating_recurrent as recurrent
    from sglang.srt.layers.attention.linear.kernels import gdn_triton

    root = Path(os.environ["AE_CAPTURE_GDN_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    original = recurrent.fused_sigmoid_gating_delta_rule_update
    signature = inspect.signature(original)
    first_layer, count = None, 0
    wanted = int(os.environ.get("AE_CAPTURE_GDN_COUNT", "12"))
    batch = int(os.environ.get("AE_CAPTURE_GDN_BATCH", "1"))
    nodes = int(os.environ.get("AE_CAPTURE_GDN_NODES", "64"))

    @functools.wraps(original)
    def observed(*args, **kwargs):
        nonlocal first_layer, count
        values = signature.bind_partial(*args, **kwargs).arguments
        if count < wanted and (root / "armed").is_file() and values.get("disable_state_update") and not torch.cuda.is_current_stream_capturing():
            seq = values.get("cu_seqlens")
            q = values["q"]
            ptr = values["A_log"].data_ptr()
            if seq is not None and seq.numel() == batch + 1 and q.shape[1] == batch * nodes and (first_layer is None or ptr == first_layer):
                first_layer = ptr
                data = {key: values[key].detach().cpu().clone() for key in ["q", "k", "v", "a", "b", "A_log", "dt_bias", "retrieve_parent_token"]}
                indices = values["initial_state_indices"].long()
                data["ssm_states"] = values["initial_state_source"].index_select(0, indices).detach().cpu().clone()
                data["query_start_loc"] = seq.detach().cpu().clone()
                torch.save(data, root / ("layer00-%04d.pt" % count))
                count += 1
                print(json.dumps(dict(event="activation_capture", batch=batch, nodes=nodes, captured=count, expected=wanted)), flush=True)
        return original(*args, **kwargs)

    recurrent.fused_sigmoid_gating_delta_rule_update = observed
    gdn_triton.fused_sigmoid_gating_delta_rule_update = observed


if __name__ == "__main__" or os.environ.get("AE_CAPTURE_GDN_DIR") or os.environ.get("AE_MEMORY_OUTPUT") or any(
    os.environ.get(k) == "1" for k in ["AE_PROFILE_FORWARD", "AE_PAIRED_DIAGNOSTIC"]
):
    if os.environ.get("AE_SERVER_PROVIDER") == "pypi":
        import sglang

        if not Path(sglang.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError("Diagnostics imported SGLang outside the official environment")
    else:
        source = Path(os.environ["TWIG_SGLANG_REPO"]).resolve() / "python"
        sys.path.insert(0, str(source))
        import sglang

        if not Path(sglang.__file__).resolve().is_relative_to(source):
            raise RuntimeError(
                "Diagnostics must use the explicitly selected patched source"
            )
    if os.environ.get("AE_CAPTURE_GDN_DIR"):
        install_capture()
    if os.environ.get("AE_PROFILE_FORWARD") == "1":
        install_profile()
    if os.environ.get("AE_MEMORY_OUTPUT"):
        install_memory()
    if os.environ.get("AE_PAIRED_DIAGNOSTIC") == "1":
        install_paired()

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
