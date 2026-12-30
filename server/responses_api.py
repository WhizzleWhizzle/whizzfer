"""OpenAI Responses API (POST /v1/responses, GET /v1/responses/ID) across all Whizzfer backends
(Qwen4, Mistral 5 Nano, Muse Glimmer 1.5 NVFP4 / mg, Muse Glimmer 1.5 EXL3 / mg2).

A Responses request becomes a chat request (instructions -> system message, input items -> messages, the stored
conversation of previous_response_id in front), runs through the engine's prompt rendering and generation (either
single-stream or continuous batching), and reshapes the streamed output into OpenAI Responses output items:
  - "reasoning" items (Qwen4 <think>...</think>, Mistral 5 [THINK]...[/THINK], Muse Glimmer to=self)
  - "message" items (visible assistant text)
  - "function_call" items (Qwen4 <tool_call>, Mistral 5 [TOOL_CALLS], Muse Glimmer <atem:function_calls>)

Streaming emits the full OpenAI Responses SSE event sequence (response.created ... response.completed/incomplete/failed).

JSON mode (text.format {"type": "json_object"} or {"type": "json_schema"}): extracts the first JSON object the model
writes (ignoring surrounding prose or ```json fences) and validates it as JSON. Invalid JSON ends with status "failed"
(error code "invalid_json"); truncation by max_output_tokens ends with status "incomplete".
"""
import collections
import json
import threading
import time
import uuid

import chat_parse as cparse

THINK_END = "</think>"
# OpenAI Responses reasoning.effort -> Qwen4 reasoning_effort
EFFORTS = {
    "none": "off",
    "minimal": "off",
    "off": "off",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
STORE_MAX = 128  # responses kept for previous_response_id / GET (in memory, most recent)


class BadRequest(ValueError):
    pass


class NotFound(LookupError):
    pass


def new_id(prefix):
    return prefix + "_" + uuid.uuid4().hex


class Store:
    """Thread-safe LRU store of recent responses: id -> (response object, conversation as chat messages after it)."""

    def __init__(self, cap=STORE_MAX):
        self.cap, self.items, self.lock = cap, collections.OrderedDict(), threading.Lock()

    def put(self, rid, response, messages):
        with self.lock:
            self.items[rid] = (response, messages)
            self.items.move_to_end(rid)
            while len(self.items) > self.cap:
                self.items.popitem(last=False)

    def get(self, rid):
        with self.lock:
            v = self.items.get(rid)
        if v is None:
            raise NotFound(
                f"response {rid!r} not found (the server keeps the last {self.cap} stored responses, in memory)"
            )
        return v


class JsonGate:
    """Passes the text of the first JSON object in a stream (from '{' to matching '}'), tracking strings and escapes."""

    def __init__(self):
        self.started = self.done = self.in_str = self.esc = self.array = False
        self.prev = ""  # last non-whitespace character before the object
        self.depth = 0
        self.text = ""

    def feed(self, s):
        out = []
        for ch in s:
            if self.done:
                break
            if not self.started:
                if ch == "{" and self.prev == "[":
                    self.array = self.done = True
                    break
                if ch == "{":
                    self.started, self.depth = True, 1
                    out.append(ch)
                elif not ch.isspace():
                    self.prev = ch
                continue
            out.append(ch)
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
            elif ch == '"':
                self.in_str = True
            elif ch in "{[":
                self.depth += 1
            elif ch in "}]":
                self.depth -= 1
                if self.depth == 0:
                    self.done = True
        t = "".join(out)
        self.text += t
        return t

    def problem(self):
        """None if the text is one valid JSON object, else an error description."""
        if self.array:
            return "the reply is a JSON array, not an object"
        if not self.started:
            return "the reply holds no JSON object"
        if not self.done:
            return "the JSON object is not closed"
        try:
            v = json.loads(self.text)
        except ValueError as e:
            return f"not valid JSON: {e}"
        return None if isinstance(v, dict) else "not a JSON object"


def _mentions_json(msgs):
    for m in msgs:
        c = m.get("content")
        texts = [c] if isinstance(c, str) else [p.get("text", "") for p in c or [] if isinstance(p, dict)]
        if any("json" in (t or "").lower() for t in texts):
            return True
    return False


def _text_of(part):
    t = part.get("text")
    if not isinstance(t, str):
        raise BadRequest(f"a {part.get('type')} part needs a text string")
    return t


def _content(content, role):
    """Responses message content (a string or a list of parts) -> chat content."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        raise BadRequest(f"{role} message content must be a string or a list of parts")
    out = []
    for p in content:
        if not isinstance(p, dict):
            raise BadRequest("content parts must be objects")
        t = p.get("type")
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            out.append({"type": "text", "text": _text_of(p)})
        elif t == "refusal":
            out.append({"type": "text", "text": p.get("refusal") or ""})
        elif t == "input_image":
            url = p.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str) or not url:
                if p.get("file_id"):
                    raise BadRequest(
                        'input_image with file_id is not supported: send the image as a data URL '
                        '(image_url: "data:image/png;base64,...")'
                    )
                raise BadRequest("input_image needs image_url")
            out.append({"type": "image_url", "image_url": {"url": url}})
        elif t in ("input_file", "input_audio"):
            raise BadRequest(f"{t} parts are not supported (text and images only)")
        else:
            raise BadRequest(f"unknown content part type {t!r}")
    if all(p["type"] == "text" for p in out):  # plain text: one string
        return "".join(p["text"] for p in out)
    return out


def _reasoning_text(item):
    parts = item.get("content") or item.get("summary") or []
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict))


def _call_args(raw):
    """function_call.arguments (JSON string or dict) -> dict for chat templates."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            v = json.loads(s)
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
    return {}


def input_messages(inp):
    """The Responses `input` field (a string or a list of items) -> chat messages."""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        raise BadRequest("input must be a string or a list of items")
    msgs, reasoning = [], None

    def assistant():
        """The assistant message the next output item belongs to (new unless the last is an open one)."""
        nonlocal reasoning
        if not msgs or msgs[-1]["role"] != "assistant" or msgs[-1].get("_closed"):
            msgs.append({"role": "assistant", "content": ""})
        m = msgs[-1]
        if reasoning is not None:
            m["reasoning_content"] = reasoning
            reasoning = None
        return m

    for it in inp:
        if not isinstance(it, dict):
            raise BadRequest("input items must be objects")
        t = it.get("type", "message" if "role" in it else None)
        if t == "message":
            role = it.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise BadRequest(f"unknown message role {role!r}")
            content = _content(it.get("content"), role)
            if role == "assistant":
                m = assistant()
                if m["content"]:
                    m["content"] = (m["content"] if isinstance(m["content"], str) else "") + (
                        content if isinstance(content, str) else ""
                    )
                else:
                    m["content"] = content
            else:
                if msgs and msgs[-1]["role"] == "assistant":
                    msgs[-1]["_closed"] = True
                msgs.append({"role": role, "content": content})
        elif t == "reasoning":
            reasoning = _reasoning_text(it)
        elif t == "function_call":
            m = assistant()
            m.setdefault("tool_calls", []).append({
                "id": it.get("call_id") or it.get("id") or new_id("call"),
                "type": "function",
                "function": {
                    "name": it.get("name"),
                    "arguments": _call_args(it.get("arguments")),
                },
            })
        elif t == "function_call_output":
            if msgs and msgs[-1]["role"] == "assistant":
                msgs[-1]["_closed"] = True
            out = it.get("output")
            msgs.append({
                "role": "tool",
                "tool_call_id": it.get("call_id"),
                "content": out if isinstance(out, str) else json.dumps(out, ensure_ascii=False),
            })
        else:
            raise BadRequest(f"input items of type {t!r} are not supported")
    for m in msgs:
        m.pop("_closed", None)
    return msgs


def _tools(tools):
    """Responses tool definitions (flat or nested) -> chat-completions function tool definitions."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or t.get("type") != "function":
            raise BadRequest("only function tools are supported")
        if "function" in t:
            out.append(t)
        else:
            out.append({
                "type": "function",
                "function": {k: t[k] for k in ("name", "description", "parameters", "strict") if k in t},
            })
    return out or None


def _map_effort(eff, backend):
    if eff is None:
        return None
    e = str(eff).strip().lower()
    if e not in EFFORTS:
        raise BadRequest(f"reasoning.effort must be one of {', '.join(EFFORTS)}")
    if backend == "m5":
        return cparse.normalize_m5_effort(e)
    if backend in ("mg", "mg2"):
        return cparse.normalize_mg_effort(e)
    return EFFORTS[e]


class Request:
    """A Responses request turned into a chat request (`self.chat`) plus reply metadata."""

    def __init__(self, body, store, default_max_tokens, backend="qwen4"):
        if not isinstance(body, dict):
            raise BadRequest("the body must be a JSON object")
        if body.get("background"):
            raise BadRequest("background mode is not supported")
        raw_fmt = (body.get("text") or {}).get("format") or {"type": "text"}
        if not isinstance(raw_fmt, dict):
            raise BadRequest("text.format must be an object")
        fmt = raw_fmt.get("type", "text")
        if fmt not in ("text", "json_object", "json_schema"):
            raise BadRequest(f"text.format {fmt!r} is not supported (text, json_object, or json_schema)")
        self.fmt = fmt
        self.text_format = dict(raw_fmt)
        self.json = fmt in ("json_object", "json_schema")
        self.backend = backend
        self.body, self.id, self.created = body, new_id("resp"), int(time.time())
        self.prev = body.get("previous_response_id")
        self.store = body.get("store", True) is not False
        msgs = []
        if self.prev:
            msgs = json.loads(json.dumps(store.get(self.prev)[1]))  # copy: templates may mutate parts
        msgs = [m for m in msgs if not m.get("_instructions")]  # previous instructions do not carry over
        if body.get("instructions"):
            msgs.insert(0, {"role": "system", "content": str(body["instructions"]), "_instructions": True})
        if "input" not in body:
            raise BadRequest("input is required")
        msgs += input_messages(body["input"])
        self.messages = msgs  # conversation after this request's input
        if fmt == "json_object" and not _mentions_json(msgs):
            raise BadRequest("text.format json_object needs the word JSON in the instructions or the input (as OpenAI)")
        chat = {"messages": [{k: v for k, v in m.items() if k != "_instructions"} for m in msgs]}
        eff = (body.get("reasoning") or {}).get("effort")
        if eff is not None:
            mapped = _map_effort(eff, backend)
            chat["reasoning_effort"] = mapped
            chat["chat_template_kwargs"] = {"reasoning_effort": mapped}
        self.effort = eff
        tools = _tools(body.get("tools"))
        if tools:
            chat["tools"] = tools
        if fmt == "json_object":
            chat["response_format"] = {"type": "json_object"}
        elif fmt == "json_schema":
            chat["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    k: raw_fmt[k] for k in ("name", "description", "schema", "strict") if k in raw_fmt
                },
            }
        if body.get("stop") is not None:
            chat["stop"] = body["stop"]
        for k in ("temperature", "top_p", "top_k", "seed"):
            if body.get(k) is not None:
                chat[k] = body[k]
        chat["max_tokens"] = int(body.get("max_output_tokens") or default_max_tokens)
        chat["stream"] = bool(body.get("stream"))
        self.chat = chat

    def response(self, status, output, usage=None, incomplete=None, model_id="", error=None):
        b = self.body
        return {
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "background": False,
            "error": error,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "instructions": b.get("instructions"),
            "max_output_tokens": self.chat["max_tokens"],
            "model": model_id,
            "output": output,
            "parallel_tool_calls": bool(b.get("parallel_tool_calls", True)) if b.get("tools") else False,
            "previous_response_id": self.prev,
            "reasoning": {"effort": self.effort, "summary": None},
            "store": self.store,
            "temperature": self.chat.get("temperature", 0.0),
            "text": {"format": self.text_format},
            "tool_choice": b.get("tool_choice", "auto"),
            "tools": b.get("tools") or [],
            "top_p": self.chat.get("top_p", 1.0),
            "truncation": "disabled",
            "usage": usage,
            "user": b.get("user"),
            "metadata": b.get("metadata") or {},
        }


def usage(n_in, cached, n_out, n_reasoning):
    return {
        "input_tokens": n_in,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": n_out,
        "output_tokens_details": {"reasoning_tokens": n_reasoning},
        "total_tokens": n_in + n_out,
    }


class Stream:
    """Emits OpenAI Responses streaming events and builds the final output items for any backend format
    (`qwen4`, `m5`, `mg`, `mg2`, `ds41`)."""

    def __init__(self, req, send, thinking=False, model_id="", fmt="qwen4", tools=None, stop=()):
        self.req, self.send_raw, self.model_id = req, send, model_id
        self.fmt = "mg" if fmt == "mg2" else fmt
        self.seq = 0
        self.had_thinking = bool(thinking)
        self.parser = cparse.ChatStreamParser(
            self.fmt,
            in_think=bool(thinking),
            tools=tools if tools is not None else req.chat.get("tools"),
            stop=stop if stop else req.chat.get("stop"),
        )
        self.gate = JsonGate() if req.json else None

        self.output_items = []     # finalized output item dicts in exact output_index order
        self.r_open = False
        self.r_idx = -1
        self.r_id = None
        self.r_buf = []
        self.reasoning_parts = []

        self.m_open = False
        self.m_idx = -1
        self.m_id = None
        self.m_buf = []
        self.answer_parts = []     # filtered visible answer sent to client
        self.raw_answer_parts = [] # unfiltered visible answer (for previous_response_id caching)
        self.tool_calls = []       # OpenAI chat-format tool_calls collected during this reply
        self.reasoning_tokens = 0
        self.raw_answer = ""

    def send(self, typ, **payload):
        payload = dict(type=typ, sequence_number=self.seq, **payload)
        self.seq += 1
        self.send_raw(typ, payload)

    def begin(self):
        r = self.req.response("in_progress", [], model_id=self.model_id)
        self.send("response.created", response=r)
        self.send("response.in_progress", response=r)

    def _open_reasoning(self):
        self.r_idx = len(self.output_items)
        self.r_id = new_id("rs")
        self.r_buf = []
        self.output_items.append(None)  # placeholder filled on close
        self.send(
            "response.output_item.added",
            output_index=self.r_idx,
            item={"type": "reasoning", "id": self.r_id, "summary": [], "content": [], "status": "in_progress"},
        )
        self.send(
            "response.content_part.added",
            item_id=self.r_id,
            output_index=self.r_idx,
            content_index=0,
            part={"type": "reasoning_text", "text": ""},
        )
        self.r_open = True
        self.had_thinking = True

    def _close_reasoning(self):
        if not self.r_open:
            return
        text = "".join(self.r_buf).strip()
        self.reasoning_parts.append(text)
        item = {
            "type": "reasoning",
            "id": self.r_id,
            "summary": [],
            "content": [{"type": "reasoning_text", "text": text}],
            "status": "completed",
        }
        self.output_items[self.r_idx] = item
        self.send(
            "response.reasoning_text.done",
            item_id=self.r_id,
            output_index=self.r_idx,
            content_index=0,
            text=text,
        )
        self.send(
            "response.content_part.done",
            item_id=self.r_id,
            output_index=self.r_idx,
            content_index=0,
            part={"type": "reasoning_text", "text": text},
        )
        self.send("response.output_item.done", output_index=self.r_idx, item=item)
        self.r_open = False

    def _open_message(self):
        if self.r_open:
            self._close_reasoning()
        self.m_idx = len(self.output_items)
        self.m_id = new_id("msg")
        self.m_buf = []
        self.output_items.append(None)
        self.send(
            "response.output_item.added",
            output_index=self.m_idx,
            item={"type": "message", "id": self.m_id, "status": "in_progress", "role": "assistant", "content": []},
        )
        self.send(
            "response.content_part.added",
            item_id=self.m_id,
            output_index=self.m_idx,
            content_index=0,
            part={"type": "output_text", "text": "", "annotations": [], "logprobs": []},
        )
        self.m_open = True

    def _close_message(self, item_status="completed"):
        if not self.m_open:
            return
        text = "".join(self.m_buf)
        part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
        item = {
            "type": "message",
            "id": self.m_id,
            "status": item_status,
            "role": "assistant",
            "content": [part],
        }
        self.output_items[self.m_idx] = item
        self.send(
            "response.output_text.done",
            item_id=self.m_id,
            output_index=self.m_idx,
            content_index=0,
            text=text,
            logprobs=[],
        )
        self.send(
            "response.content_part.done",
            item_id=self.m_id,
            output_index=self.m_idx,
            content_index=0,
            part=part,
        )
        self.send("response.output_item.done", output_index=self.m_idx, item=item)
        self.m_open = False

    def _emit_function_call(self, tc):
        if self.r_open:
            self._close_reasoning()
        if self.m_open:
            self._close_message("completed")
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args_json = fn.get("arguments")
        if not isinstance(args_json, str):
            args_json = json.dumps(args_json if args_json is not None else {}, ensure_ascii=False)
        call_id = str(tc.get("id") or new_id("call"))
        fc_id = new_id("fc")
        idx = len(self.output_items)
        item_in_prog = {
            "type": "function_call",
            "id": fc_id,
            "call_id": call_id,
            "name": name,
            "arguments": "",
            "status": "in_progress",
        }
        item_done = {
            "type": "function_call",
            "id": fc_id,
            "call_id": call_id,
            "name": name,
            "arguments": args_json,
            "status": "completed",
        }
        self.output_items.append(item_done)
        self.tool_calls.append({
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args_json},
        })
        self.send("response.output_item.added", output_index=idx, item=item_in_prog)
        if args_json:
            self.send("response.function_call_arguments.delta", item_id=fc_id, output_index=idx, delta=args_json)
        self.send(
            "response.function_call_arguments.done",
            item_id=fc_id,
            output_index=idx,
            name=name,
            arguments=args_json,
        )
        self.send("response.output_item.done", output_index=idx, item=item_done)

    def _handle_events(self, events, n_tokens=0):
        emitted_reasoning = False
        for ev in events:
            kind = ev["kind"]
            if kind == "reasoning":
                emitted_reasoning = True
                if self.m_open:
                    self._close_message("completed")
                if not self.r_open:
                    self._open_reasoning()
                txt = ev["text"]
                self.r_buf.append(txt)
                self.send(
                    "response.reasoning_text.delta",
                    item_id=self.r_id,
                    output_index=self.r_idx,
                    content_index=0,
                    delta=txt,
                )
            elif kind == "content":
                if self.r_open:
                    self._close_reasoning()
                new = ev["text"]
                self.raw_answer_parts.append(new)
                if self.gate is not None:
                    delta = self.gate.feed(new)
                else:
                    delta = new if self.m_buf else new.lstrip()
                if delta:
                    if not self.m_open:
                        self._open_message()
                    self.m_buf.append(delta)
                    self.answer_parts.append(delta)
                    self.send(
                        "response.output_text.delta",
                        item_id=self.m_id,
                        output_index=self.m_idx,
                        content_index=0,
                        delta=delta,
                        logprobs=[],
                    )
            elif kind == "tool_call":
                self._emit_function_call(ev["tool_call"])
        if n_tokens > 0 and (
            emitted_reasoning
            or self.parser.state == "think"
            or (self.fmt == "mg" and self.parser.state == "mg_body" and self.parser.mg_recipient == "self")
        ):
            self.reasoning_tokens += n_tokens

    def piece(self, text, n_tokens=0):
        events = self.parser.feed(text)
        self._handle_events(events, n_tokens=n_tokens)

    @property
    def done(self):
        """JSON mode: the object has closed, generation can stop."""
        return self.gate is not None and self.gate.done

    @property
    def stopped(self):
        return bool(self.parser.stopped)

    @property
    def mg_eot(self):
        return bool(getattr(self.parser, "mg_eot", False))

    @property
    def answer(self):
        return "".join(self.answer_parts)

    @property
    def reasoning_text(self):
        parts = [p for p in self.reasoning_parts if p]
        return "\n\n".join(parts) if parts else None

    def assistant_message(self):
        """Chat-format assistant message suitable for storing in `Store` for `previous_response_id`."""
        msg = {"role": "assistant"}
        if self.tool_calls:
            msg["content"] = self.raw_answer if self.raw_answer else None
            msg["tool_calls"] = [dict(tc) for tc in self.tool_calls]
        else:
            msg["content"] = self.raw_answer
        r = self.reasoning_text
        if r:
            msg["reasoning_content"] = r
        return msg

    def finish(self, status, usage_obj, incomplete=None):
        """Flushes parser, closes open items, emits response.<status>, returns (response_obj, reasoning, answer)."""
        tail = self.parser.finish()
        if tail:
            self._handle_events(tail)
        if self.r_open:
            self._close_reasoning()
        self.raw_answer = "".join(self.raw_answer_parts).strip()
        answer = self.answer
        error = None
        if self.gate is not None and status == "completed" and not self.tool_calls:
            bad = self.gate.problem()
            if bad:
                status, error = "failed", {"code": "invalid_json", "message": "JSON mode: " + bad}
        has_any_msg = any(it and it.get("type") == "message" for it in self.output_items)
        has_any_fc = bool(self.tool_calls)
        if not self.m_open and not has_any_msg and not has_any_fc and (status == "completed" or not self.had_thinking):
            self._open_message()
        item_status = "completed" if status == "completed" else "incomplete"
        if self.m_open:
            self._close_message(item_status)
        items = [it for it in self.output_items if it is not None]
        r = self.req.response(status, items, usage_obj, incomplete, self.model_id, error)
        self.send("response." + status, response=r)
        return r, self.reasoning_text, answer
