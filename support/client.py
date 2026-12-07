
import hashlib
import json
import re
import time
import urllib.request
import requests


def stream_gen(port, prompt, max_new, timeout=None, ignore_eos=False):
    body = {
        "text": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_new_tokens": max_new,
            "ignore_eos": ignore_eos,
        },
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    last = None
    text = ""
    stamps = []
    output_ids = []
    if timeout is None:
        resp_ctx = urllib.request.urlopen(req)
    else:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    with resp_ctx as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "ignore").strip()
            if not ln.startswith("data:"):
                continue
            pl = ln[5:].strip()
            if pl == "[DONE]":
                break
            try:
                o = json.loads(pl)
            except Exception:
                continue
            now = time.time()
            if o.get("text") and t_first is None:
                t_first = now
            if o.get("text"):
                stamps.append(now)
            chunk_ids = o.get("output_ids") or []
            if chunk_ids:



                if (
                    len(chunk_ids) >= len(output_ids)
                    and chunk_ids[: len(output_ids)] == output_ids
                ):
                    output_ids = list(chunk_ids)
                else:
                    output_ids.extend(chunk_ids)
            text = o.get("text", text)
            last = o
    t_end = time.time()
    meta = (last or {}).get("meta_info", {}) or {}
    ct = int(meta.get("completion_tokens", 0))

    itl = [(stamps[i] - stamps[i - 1]) * 1000 for i in range(1, len(stamps))]
    return {
        "text": text,
        "output_ids": output_ids,
        "completion_tokens": ct,
        "spec_verify_ct": int(meta.get("spec_verify_ct", 0)),
        "finish_reason": meta.get("finish_reason"),
        "ttft_ms": (t_first - t0) * 1000 if t_first else None,
        "e2e_ms": (t_end - t0) * 1000,
        "tpot_ms": ((t_end - t_first) * 1000 / max(ct - 1, 1))
        if (t_first and ct > 1)
        else None,
        "itl_ms_mean": (sum(itl) / len(itl)) if itl else None,
        "meta_info": meta,
    }


def common_boundary(base, prompts, sampling, batch_size, record_first_text=False):
    batches = []
    for off in range(0, len(prompts), batch_size):
        start = time.perf_counter()
        latest, first, final, events, first_text = {}, {}, {}, [], {}
        boundary = baseline = None
        last_increase = 0.0
        with requests.post(
            base + "/generate",
            json=dict(
                text=prompts[off : off + batch_size],
                sampling_params=sampling,
                stream=True,
            ),
            stream=True,
            timeout=150,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                if line[6:] == b"[DONE]":
                    break
                item = json.loads(line[6:])
                if "error" in item:
                    raise RuntimeError(item)
                elapsed = time.perf_counter() - start
                if record_first_text and item.get("text"):
                    first_text.setdefault(item["index"], elapsed)
                idx = item["index"]
                meta = item["meta_info"]
                count = meta["completion_tokens"]
                assert count >= latest.get(idx, 0)
                if count > latest.get(idx, 0):
                    last_increase = elapsed
                latest[idx] = count
                final[idx] = item
                if count > 0:
                    first.setdefault(idx, elapsed)
                events.append(dict(index=idx, t=elapsed, tokens=count))
                if boundary is None and len(first) == len(
                    prompts[off : off + batch_size]
                ):
                    boundary = elapsed
                    baseline = dict(latest)
        assert len(final) == len(prompts[off : off + batch_size]), latest
        if sampling.get("ignore_eos"):
            assert all(v == sampling["max_new_tokens"] for v in latest.values()), latest
        assert baseline is not None
        decoded = sum(latest.values()) - sum(baseline.values())
        duration = last_increase - boundary
        batches.append(
            dict(
                offset=off,
                decoded_tokens=decoded,
                decode_s=duration,
                excluded_tokens=baseline,
                events=events,
                final_meta={i: v["meta_info"] for i, v in final.items()},
                output_sha256={
                    i: hashlib.sha256(v.get("text", "").encode()).hexdigest()
                    for i, v in final.items()
                },
            )
        )
        if record_first_text:
            batches[-1]["first_nonempty_text_ms"] = {
                i: t * 1000 for i, t in first_text.items()
            }
    tokens = sum(b["decoded_tokens"] for b in batches)
    duration = sum(b["decode_s"] for b in batches)
    return dict(
        batches=batches,
        decoded_tokens=tokens,
        decode_s=duration,
        decode_tok_s=tokens / duration,
    )


import copy
import math
import statistics
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace


def select_replay_sessions(schedule, session_id=None, max_turns=None, gap_scale=1):
    if not math.isfinite(gap_scale) or gap_scale <= 0:
        raise ValueError("Gap scale must be finite and positive")
    if session_id is None and max_turns is None and gap_scale == 1:
        return schedule
    selected = schedule if session_id is None else [row for row in schedule if row["session_id"] == session_id]
    if session_id is not None and len(selected) != 1:
        raise ValueError("Diagnostic session must occur exactly once in the schedule")
    selected = copy.deepcopy(selected)
    if max_turns is not None:
        if max_turns <= 0 or any(max_turns > len(row["turns"]) for row in selected):
            raise ValueError("Turn limit is outside the original sessions")
        for row in selected:
            row["turns"] = row["turns"][:max_turns]
    if gap_scale != 1:
        for row in selected:
            for turn in row["turns"]:
                turn["gap"] = float(turn.get("gap", 0)) * gap_scale
    return selected


def reschedule_arrivals(schedule, rate, seed):
    import random

    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Arrival rate must be finite and positive")
    selected = copy.deepcopy(schedule)
    rng, start = random.Random(seed), 0.0
    for row in selected:
        start += rng.expovariate(rate)
        row["start_ts"] = start
    return selected


def percentiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None}

    def pct(p):
        x = (len(values) - 1) * p / 100
        a, b = int(math.floor(x)), int(math.ceil(x))
        return values[a] + (values[b] - values[a]) * (x - a)

    return {
        "n": len(values),
        "mean": statistics.mean(values),
        **{f"p{p}": pct(p) for p in (50, 90, 99)},
        "min": values[0],
        "max": values[-1],
    }


def replay_sessions(
    *,
    base_url,
    dataset,
    schedule,
    model,
    output_dir,
    method,
    request_timeout,
    max_new_cap=None,
    session_id=None,
    max_turns=None,
    gap_scale=1,
    arrival_seed=None,
):
    from transformers import AutoTokenizer

    args = SimpleNamespace(
        base_url=base_url,
        dataset=dataset,
        schedule=schedule,
        model=model,
        output_dir=output_dir,
        method=method,
        request_timeout=request_timeout,
        max_new_cap=max_new_cap,
        session_id=session_id,
        max_turns=max_turns,
        gap_scale=gap_scale,
        arrival_seed=arrival_seed,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    schedule = [json.loads(l) for l in Path(args.schedule).read_text().splitlines()]
    schedule = select_replay_sessions(schedule, args.session_id, args.max_turns, args.gap_scale)
    schedule_metadata_path = Path(args.schedule).with_suffix(".manifest.json")
    schedule_metadata = (
        json.loads(schedule_metadata_path.read_text())
        if schedule_metadata_path.exists()
        else {}
    )
    if args.arrival_seed is not None:
        schedule = reschedule_arrivals(
            schedule, float(schedule_metadata["lambda_sessions_per_s"]), args.arrival_seed
        )
    (output / "schedule.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in schedule)
    )
    if args.max_new_cap is not None:
        for sc in schedule:
            for turn in sc["turns"]:
                turn["max_new"] = min(int(turn["max_new"]), args.max_new_cap)
    sessions = {
        s["session_id"]: s
        for s in map(json.loads, Path(args.dataset).read_text().splitlines())
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    prepared = {}
    normalizations = 0
    for sc in schedule:
        session = copy.deepcopy(sessions[sc["session_id"]])
        for msg in session["messages"]:
            for call in msg.get("tool_calls", []) or []:
                fn = call.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                    if not isinstance(fn["arguments"], dict):
                        raise TypeError("Tool arguments must decode to a JSON object")
                    normalizations += 1
        prepared[sc["session_id"]] = []
        for turn_index, turn in enumerate(sc["turns"], 1):
            text = tokenizer.apply_chat_template(
                session["messages"][: turn["msg_idx"]],
                tools=session.get("tools") or None,
                add_generation_prompt=True,
                tokenize=False,
            )
            prepared[sc["session_id"]].append(
                (turn_index, turn, text, len(tokenizer(text)["input_ids"]))
            )

    manifest = {
        "method": args.method,
        "dataset": args.dataset,
        "schedule": args.schedule,
        "model": args.model,
        "sessions": len(schedule),
        "requests": sum(len(s["turns"]) for s in schedule),
        "seed": args.arrival_seed if args.arrival_seed is not None else schedule_metadata.get("seed", 198327374),
        "session_arrival_lambda_per_s": schedule_metadata.get(
            "lambda_sessions_per_s", 1.0
        ),
        "turns_per_session": max(len(sc["turns"]) for sc in schedule),
        "max_turns_per_session": args.max_turns,
        "max_new_cap": max(t["max_new"] for sc in schedule for t in sc["turns"]),
        "gap_scale": args.gap_scale,
        "turn_gap_values_s": sorted(
            {float(t.get("gap", 0)) for sc in schedule for t in sc["turns"]}
        ),
        "teacher_forcing": True,
        "normalized_tool_argument_objects": normalizations,
    }
    if args.session_id:
        manifest.update(
            diagnostic_selection=dict(
                session_id=args.session_id, max_turns=args.max_turns
            ),
        )
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"PROMPTS_READY sessions={len(schedule)} requests={manifest['requests']}",
        flush=True,
    )
    base = args.base_url.rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    records, sessions_done = [], []
    lock, stop_metrics = threading.Lock(), threading.Event()
    request_file = open(output / "per_request.jsonl", "w", buffering=1)
    metrics_file = open(output / "metrics.jsonl", "w", buffering=1)
    raw_file = open(output / "metrics-raw.prom", "w", buffering=1)
    origin_epoch = time.time()
    origin = time.perf_counter()
    manifest["origin_epoch"] = origin_epoch
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )

    def capture_metrics():
        ts = time.perf_counter() - origin
        try:
            with opener.open(base + "/metrics", timeout=3) as resp:
                text = resp.read().decode("utf-8", "replace")
            raw_file.write(f"# smoke_sample t_s={ts:.6f}\n{text}\n")
            selected = []
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                key, _, value = line.rpartition(" ")
                name = key.split("{", 1)[0]
                if not re.search(
                    r"queue|running|kv|mamba|cache|retract|evict|used_tokens|token_usage|memory|total_tokens",
                    name,
                    re.I,
                ):
                    continue
                try:
                    selected.append({"key": key, "value": float(value)})
                except ValueError:
                    pass
            metrics_file.write(json.dumps({"t_s": ts, "metrics": selected}) + "\n")
        except Exception as exc:
            metrics_file.write(
                json.dumps({"t_s": ts, "error": type(exc).__name__ + ": " + str(exc)})
                + "\n"
            )

    def sample_metrics():
        while not stop_metrics.is_set():
            capture_metrics()
            stop_metrics.wait(1)
        capture_metrics()

    def request(sc, turn_index, turn, text, expected_input):
        body = json.dumps(
            {
                "text": text,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": int(turn["max_new"]),
                },
                "stream": True,
            }
        ).encode()
        req = urllib.request.Request(
            base + "/generate", body, {"Content-Type": "application/json"}
        )
        t0 = time.perf_counter()
        first_text = None
        meta, usage, text_chars, error = {}, None, 0, None
        last_text = ""
        try:
            with opener.open(req, timeout=args.request_timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if isinstance(event.get("meta_info"), dict):
                        meta.update(event["meta_info"])
                    usage = event.get("usage", meta.get("usage", usage))
                    generated = event.get("text")
                    if isinstance(generated, str) and generated:
                        text_chars = len(generated)
                        if args.session_id:
                            last_text = generated
                        if first_text is None:
                            first_text = time.perf_counter()
                    if event.get("error"):
                        error = str(event["error"])
            finish = meta.get("finish_reason")
            if isinstance(finish, dict) and finish.get("type") in ("abort", "error"):
                error = str(finish)
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
        end = time.perf_counter()
        completion = int(meta.get("completion_tokens") or 0)
        ttft = first_text - t0 if first_text is not None else None
        e2e = end - t0
        row = {
            "method": args.method,
            "session_id": sc["session_id"],
            "turn": turn_index,
            "msg_idx": turn["msg_idx"],
            "scheduled_session_start_s": sc["start_ts"],
            "t_start_s": t0 - origin,
            "t_end_s": end - origin,
            "ttft_ms": ttft * 1000 if ttft is not None else None,
            "e2e_ms": e2e * 1000,
            "tpot_ms": ((e2e - ttft) / (completion - 1) * 1000)
            if ttft is not None and completion > 1
            else None,
            "completion_tokens": completion,
            "max_new_tokens": int(turn["max_new"]),
            "cached_tokens": int(meta.get("cached_tokens") or 0),
            "prompt_tokens": int(meta.get("prompt_tokens") or expected_input),
            "expected_prompt_tokens": expected_input,
            "spec_verify_ct": int(meta.get("spec_verify_ct") or 0),
            "generated_text_characters": text_chars,
            "error": error,
            "usage": usage,
            "meta_info": meta,
        }
        if args.session_id:
            row.update(
                prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                output_sha256=hashlib.sha256(last_text.encode()).hexdigest(),
            )
        with lock:
            records.append(row)
            request_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = len(records)
        if n % 20 == 0:
            print(
                f"REQUESTS_DONE {n}/{manifest['requests']} elapsed={end - origin:.1f}s errors={sum(bool(r['error']) for r in records)}",
                flush=True,
            )

    def run_session(sc):
        time.sleep(max(0, sc["start_ts"] - (time.perf_counter() - origin)))
        session_started = time.perf_counter()
        for pos, (index, turn, text, expected) in enumerate(prepared[sc["session_id"]]):
            request(sc, index, turn, text, expected)
            if pos + 1 < len(prepared[sc["session_id"]]):
                time.sleep(max(0.0, float(turn.get("gap", 0.0))))
        with lock:
            sessions_done.append(
                {
                    "session_id": sc["session_id"],
                    "jct_s": time.perf_counter() - session_started,
                }
            )

    metrics_thread = threading.Thread(target=sample_metrics, daemon=True)
    metrics_thread.start()
    threads = [threading.Thread(target=run_session, args=(sc,)) for sc in schedule]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    span = time.perf_counter() - origin
    stop_metrics.set()
    metrics_thread.join(timeout=8)
    request_file.close()
    metrics_file.close()
    raw_file.close()
    ok = [r for r in records if not r["error"]]
    completion = sum(r["completion_tokens"] for r in ok)
    verify = sum(r["spec_verify_ct"] for r in ok)
    prompts = sum(r["prompt_tokens"] for r in ok)
    cached = sum(r["cached_tokens"] for r in ok)
    summary = {
        **manifest,
        "recorded_requests": len(records),
        "successful_requests": len(ok),
        "errors": len(records) - len(ok),
        "missing_first_text_event": sum(r["ttft_ms"] is None for r in ok),
        "span_s": span,
        "successful_requests_per_s": len(ok) / span,
        "output_tokens_per_s": completion / span,
        "completion_tokens": completion,
        "prompt_tokens": prompts,
        "cached_tokens": cached,
        "cache_hit_token_ratio": cached / prompts if prompts else None,
        "spec_verify_ct": verify,
        "accepted_tokens_per_verify": completion / verify if verify else None,
        "ttft_ms": percentiles([r["ttft_ms"] for r in ok]),
        "e2e_ms": percentiles([r["e2e_ms"] for r in ok]),
        "tpot_ms": percentiles([r["tpot_ms"] for r in ok]),
        "jct_s": percentiles([s["jct_s"] for s in sessions_done]),
        "sessions_completed": sessions_done,
    }
    first_submit = min(r["t_start_s"] for r in records)
    last_complete = max(r["t_end_s"] for r in records)
    last_arrival = max(sc["start_ts"] for sc in schedule)
    summary.update(
        {
            "planned_requests": manifest["requests"],
            "first_submit_s": first_submit,
            "last_complete_s": last_complete,
            "last_session_arrival_s": last_arrival,
            "arrival_horizon_s": last_arrival,
            "drain_after_last_session_arrival_s": last_complete - last_arrival,
            "active_window_s": last_complete - first_submit,
            "observed_completed_requests_per_active_s": len(ok)
            / (last_complete - first_submit),
            "output_tokens_per_active_s": completion / (last_complete - first_submit),
            "failed_or_missing": manifest["requests"] - len(ok),
            "timeouts": sum(
                "timeout" in str(r["error"]).lower()
                or "timed out" in str(r["error"]).lower()
                for r in records
            ),
        }
    )
    summary["slo"] = {}
    for label, tf, tp in [("5s_50ms", 5000.0, 50.0), ("2s_30ms", 2000.0, 30.0)]:
        good = sum(
            not r["error"]
            and r["ttft_ms"] is not None
            and r["ttft_ms"] <= tf
            and (
                r["tpot_ms"] is None
                and r["completion_tokens"] <= 1
                or r["tpot_ms"] is not None
                and r["tpot_ms"] <= tp
            )
            for r in records
        )
        summary["slo"][label] = {
            "ttft_ms_limit": tf,
            "request_tpot_ms_limit": tp,
            "qualified_requests": good,
            "planned_denominator": manifest["requests"],
            "attainment": good / manifest["requests"],
            "goodput_requests_per_s": good / span,
        }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if len(records) != manifest["requests"] or len(ok) != manifest["requests"]:
        raise SystemExit(1)

    return summary


def concurrent_requests(base, prompts, max_new_tokens, batch_size, ignore_eos=False):
    from concurrent.futures import ThreadPoolExecutor

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=batch_size) as pool:
        rows = list(
            pool.map(
                lambda prompt: stream_gen(
                    int(base.rsplit(":", 1)[1]),
                    prompt,
                    max_new_tokens,
                    timeout=1800,
                    ignore_eos=ignore_eos,
                ),
                prompts,
            )
        )
    return rows, time.monotonic() - started
