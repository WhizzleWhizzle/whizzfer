"""Shared HTTP execution layer for continuous-batched `/v1/chat/completions` and `/v1/responses`
across all 4 Whizzfer servers (`serve_mg2.py`, `serve_mg.py`, `serve_m5.py`, `serve.py`).

Each HTTP request thread submits its prompt to `ContinuousBatchScheduler` (never holding a global model lock
across generation!) and streams tokens directly to its socket as soon as the scheduler emits them.
"""
import json
import time
import uuid

import chat_parse as cparse
import responses_api as rapi

JSON_TAIL = 16


def send_sse_chunk(wfile, obj, event=None):
    data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")) + b"\n\n"
    if event:
        data = b"event: " + event.encode("utf-8") + b"\n" + data
    wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
    wfile.flush()


def end_chunked(wfile):
    wfile.write(b"0\r\n\r\n")
    wfile.flush()


def serve_batched_generation(
    handler,
    scheduler,
    decode_fn,
    prompt_ids,
    max_tokens,
    eos_ids,
    *,
    fmt,
    model_id,
    stream,
    body,
    want_spans=False,
    resp=None,
    rstore=None,
    thinking=False,
    temperature=0.0,
    top_p=0.95,
    top_k=64,
    seed=None,
    record_fn=None,
    extra_headers=None,
):
    """Execute one `/v1/chat/completions` or `/v1/responses` request on `scheduler` concurrently."""
    endpoint = "/v1/responses" if resp is not None else "/v1/chat/completions"
    cid = resp.id if resp is not None else ("chatcmpl-" + uuid.uuid4().hex[:12])
    created = int(time.time())
    t_submit = time.perf_counter()

    try:
        handle = scheduler.submit(
            prompt_ids,
            max_tokens=max_tokens,
            eos_ids=eos_ids,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )
    except ValueError as e:
        return handler._err(400, str(e))
    except Exception as e:
        return handler._err(500, str(e), "server_error")

    if stream:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Transfer-Encoding", "chunked")
        for k, v in (extra_headers or {}).items():
            handler.send_header(k, v)
        handler.end_headers()

    rstream = None
    parser = None
    if resp is not None:
        send_ev = (lambda typ, payload: send_sse_chunk(handler.wfile, payload, typ)) if stream else (lambda typ, payload: None)
        rstream = rapi.Stream(
            resp,
            send_ev,
            thinking=thinking,
            model_id=model_id,
            fmt=fmt,
            tools=body.get("tools"),
            stop=body.get("stop"),
        )
        rstream.begin()
    else:
        parser = cparse.ChatStreamParser(
            "mg" if fmt == "mg2" else fmt,
            in_think=thinking,
            tools=body.get("tools"),
            stop=body.get("stop"),
        )

    out = []
    origin = []
    pass_of = []
    prev_decoded = ""
    emitted_n = 0
    closed_at = None

    def json_stop():
        nonlocal closed_at
        if not (rstream and rstream.done):
            return False
        if closed_at is None:
            closed_at = len(out)
        return len(out) - closed_at >= JSON_TAIL

    def send_parsed_events(events, sp=None):
        if not stream:
            return
        used_sp = False
        for ev in events:
            if ev["kind"] == "reasoning":
                delta = {"reasoning_content": ev["text"]}
            elif ev["kind"] == "content":
                delta = {"content": ev["text"]}
            elif ev["kind"] == "tool_call":
                delta = {"tool_calls": [ev["tool_call"]]}
            else:
                continue
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                "n_tokens": len(out),
            }
            if sp is not None and not used_sp and ev["kind"] in ("reasoning", "content"):
                chunk["x_spans"] = sp
                used_sp = True
            send_sse_chunk(handler.wfile, chunk)

    def emit_delta(force=False):
        nonlocal prev_decoded, emitted_n
        if len(out) <= emitted_n:
            return
        need_inc = stream or (rstream is not None) or (parser is not None and (parser.stops or parser.fmt == "mg"))
        if not need_inc:
            return
        cur_text = decode_fn(out)
        if len(cur_text) > len(prev_decoded) and (force or not cur_text.endswith("\ufffd")):
            piece = cur_text[len(prev_decoded):]
            n_new_toks = len(out) - emitted_n
            sp = None
            if want_spans and stream and rstream is None:
                spans = []
                p_prev = prev_decoded
                for j in range(emitted_n, len(out)):
                    s_cur = decode_fn(out[:j + 1])
                    if s_cur.endswith("\ufffd") and j < len(out) - 1:
                        spans.append(["", origin[j], pass_of[j]])
                        continue
                    seg = s_cur[len(p_prev):] if s_cur.startswith(p_prev) else ""
                    spans.append([seg, origin[j], pass_of[j]])
                    p_prev = s_cur
                if "".join(s[0] for s in spans) != piece:
                    spans = [[piece, origin[-1], pass_of[-1]]]
                sp = spans
            prev_decoded = cur_text
            emitted_n = len(out)
            if rstream is not None:
                rstream.piece(piece, n_tokens=n_new_toks)
            else:
                events = parser.feed(piece)
                send_parsed_events(events, sp=sp)

    stopped_early = False
    try:
        for tid, is_drafted, pass_no in handle.iter_tokens():
            out.append(tid)
            origin.append("d" if is_drafted else ("m" if pass_no > 0 else "p"))
            pass_of.append(pass_no)
            emit_delta()
            if rstream is not None:
                if rstream.stopped or rstream.mg_eot or json_stop():
                    stopped_early = True
                    handle.cancel()
                    break
            elif parser is not None:
                if parser.stopped or getattr(parser, "mg_eot", False):
                    stopped_early = True
                    handle.cancel()
                    break
        emit_delta(force=True)
    except OSError:
        handle.cancel()
        return
    except Exception as e:
        handle.cancel()
        if not stream:
            return handler._err(500, str(e), "server_error")
        return

    t_end = time.perf_counter()
    st = handle.stats or {}
    reused = int(st.get("cached_tokens", 0))
    pf_ms = float(st.get("prefill_ms", 0.0))
    dec_ms = float(st.get("decode_ms", 0.0))
    if dec_ms <= 0.0 and len(out) > 0:
        dec_ms = max(0.001, (t_end - t_submit) * 1e3 - pf_ms)
    raw_finish = "stop" if stopped_early else st.get("finish_reason", "stop")
    if raw_finish == "cancelled":
        raw_finish = "stop"

    new_prompt = max(0, len(prompt_ids) - reused)
    timings = {
        "prompt_ms": pf_ms,
        "predicted_ms": dec_ms,
        "queue_ms": float(st.get("queue_ms", 0.0)),
        "prompt_per_second": new_prompt / max(pf_ms * 1e-3, 1e-9),
        "predicted_per_second": len(out) / max(dec_ms * 1e-3, 1e-9),
        "mode": "batched" if st.get("batch_passes", 0) > 0 else "spec",
        "drafting": st.get("drafting"),
        "batch_passes": int(st.get("batch_passes", 0)),
        "spec_passes": int(st.get("spec_passes", 0)),
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k},
    }

    if resp is not None:
        done = (raw_finish == "stop") or rstream.done
        status = "completed" if done else "incomplete"
        incomplete = None if done else "max_output_tokens"
        u = rapi.usage(len(prompt_ids), reused, len(out), min(len(out), rstream.reasoning_tokens))
        r, reasoning, answer = rstream.finish(status, u, incomplete)
        if record_fn is not None:
            record_fn(dict(
                timings,
                t=time.time(),
                endpoint=endpoint,
                prompt_tokens=len(prompt_ids),
                reused_tokens=reused,
                matched_tokens=reused,
                prev_seq_tokens=0,
                completion_tokens=len(out),
                finish=status,
                stream=stream,
                pass_hist=st.get("pass_hist") or {},
                rates=[],
            ))
        if resp.store and rstore is not None:
            rstore.put(resp.id, r, resp.messages + [rstream.assistant_message()])
        if stream:
            try:
                end_chunked(handler.wfile)
            except OSError:
                return
        else:
            handler._json(200, dict(r, timings=timings), extra_headers=extra_headers)
        return

    # Chat Completions completion path
    if not stream and not parser.stops and parser.fmt != "mg":
        parser.feed(decode_fn(out))
    tail_events = parser.finish()
    if stream and tail_events:
        try:
            send_parsed_events(tail_events)
        except OSError:
            return
    final_finish = parser.finish_reason(raw_finish)
    usage = {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(out),
        "total_tokens": len(prompt_ids) + len(out),
        "prompt_tokens_details": {"cached_tokens": reused},
    }
    if record_fn is not None:
        record_fn(dict(
            timings,
            t=time.time(),
            endpoint=endpoint,
            prompt_tokens=len(prompt_ids),
            reused_tokens=reused,
            matched_tokens=reused,
            prev_seq_tokens=0,
            completion_tokens=len(out),
            finish=final_finish,
            stream=stream,
            pass_hist=st.get("pass_hist") or {},
            rates=[],
        ))

    if stream:
        last = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish}],
            "usage": usage,
            "timings": timings,
        }
        if want_spans:
            last["x_origins"] = {k: origin.count(k) for k in ("m", "d", "p")}
        try:
            send_sse_chunk(handler.wfile, last)
            send_sse_chunk(handler.wfile, b"[DONE]")
            end_chunked(handler.wfile)
        except OSError:
            return
    else:
        handler._json(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": parser.openai_message(), "finish_reason": final_finish}],
                "usage": usage,
                "timings": timings,
            },
            extra_headers=extra_headers,
        )
