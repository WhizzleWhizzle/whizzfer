"""OpenAI Responses API (POST /v1/responses, GET /v1/responses/ID) on top of the chat-completions machinery.

A Responses request becomes a chat request (instructions -> system message, input items -> messages, the stored
conversation of previous_response_id in front), runs through the same prompt rendering and generation, and its output
is reshaped: the model's thinking (the text before </think>) becomes a "reasoning" item, the rest a "message" item.
Streaming sends the Responses event sequence (response.created ... response.completed).

JSON mode (text.format {"type": "json_object"}): as OpenAI's, the input must mention JSON. The answer is the first JSON
object the model writes (text around it, such as a ```json fence, is left out); generation stops at the end of the
reply or 16 tokens after the object closes. This is not grammar-constrained
decoding: a reply that still is not a valid JSON object ends with status "failed" (error code "invalid_json"), one
cut off by max_output_tokens with status "incomplete", as OpenAI's.

Not supported: tool calls in the output (the model's text is returned as it is, as by /v1/chat/completions),
text.format json_schema, file inputs and file ids, background mode.
"""
import collections
import json
import threading
import time
import uuid

THINK_END = "</think>"
# Responses reasoning.effort -> the chat template's reasoning_effort (xhigh, high, low, off)
EFFORTS = {"none": "off", "minimal": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}
STORE_MAX = 64  # responses kept for previous_response_id / GET (in memory, most recent)


class BadRequest(ValueError):
    pass


class NotFound(LookupError):
    pass


def new_id(prefix):
    return prefix + "_" + uuid.uuid4().hex


class Store:
    """the most recent stored responses: id -> (response object, conversation as chat messages after it)"""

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
            raise NotFound(f"response {rid!r} not found (the server keeps the last {self.cap} stored responses, "
                           f"in memory)")
        return v


class JsonGate:
    """passes the text of the first JSON object in a stream of text (from its "{" to the matching "}"), tracking
    strings and escapes; done once the object has closed, or at once if the reply is a JSON array of objects (a "{"
    right after a "[": the array is no answer, and its first element must not pass for it)"""

    def __init__(self):
        self.started = self.done = self.in_str = self.esc = self.array = False
        self.prev = ""  # the last character other than white space before the object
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
        """None if the text is one valid JSON object, else what is wrong"""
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
    """Responses message content (a string or a list of parts) -> chat content"""
    if isinstance(content, str):
        return content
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
                    raise BadRequest("input_image with file_id is not supported: send the image as a data URL "
                                     "(image_url: \"data:image/png;base64,...\")")
                raise BadRequest("input_image needs image_url")
            out.append({"type": "image_url", "image_url": {"url": url}})
        elif t in ("input_file", "input_audio"):
            raise BadRequest(f"{t} parts are not supported (text and images only)")
        else:
            raise BadRequest(f"unknown content part type {t!r}")
    if all(p["type"] == "text" for p in out):  # plain text: one string, as the chat endpoint gets it
        return "".join(p["text"] for p in out)
    return out


def _reasoning_text(item):
    parts = item.get("content") or item.get("summary") or []
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict))


def _call_args(raw):
    """function_call.arguments (JSON string or dict) -> dict for chat_template.jinja"""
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
    """the input field (a string or a list of items) -> chat messages"""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        raise BadRequest("input must be a string or a list of items")
    msgs, reasoning = [], None

    def assistant():
        """the assistant message the next output item belongs to (a new one unless the last is an open one)"""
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
                        content if isinstance(content, str) else "")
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
            m.setdefault("tool_calls", []).append({"id": it.get("call_id") or it.get("id") or new_id("call"),
                                                   "type": "function",
                                                   "function": {"name": it.get("name"),
                                                                "arguments": _call_args(it.get("arguments"))}})
        elif t == "function_call_output":
            if msgs and msgs[-1]["role"] == "assistant":
                msgs[-1]["_closed"] = True
            out = it.get("output")
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"),
                         "content": out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)})
        else:
            raise BadRequest(f"input items of type {t!r} are not supported")
    for m in msgs:
        m.pop("_closed", None)
    return msgs


def _tools(tools):
    """Responses tool definitions (flat) -> chat-completions ones (the chat template renders those)"""
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or t.get("type") != "function":
            raise BadRequest("only function tools are supported")
        if "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")
                                                          if k in t}})
    return out or None


class Request:
    """a Responses request turned into a chat request (self.chat) plus what the reply needs"""

    def __init__(self, body, store, default_max_tokens):
        if not isinstance(body, dict):
            raise BadRequest("the body must be a JSON object")
        if body.get("background"):
            raise BadRequest("background mode is not supported")
        fmt = ((body.get("text") or {}).get("format") or {}).get("type", "text")
        if fmt not in ("text", "json_object"):
            raise BadRequest(f"text.format {fmt!r} is not supported (text or json_object)")
        self.fmt = fmt
        self.json = fmt == "json_object"
        self.body, self.id, self.created = body, new_id("resp"), int(time.time())
        self.prev = body.get("previous_response_id")
        self.store = body.get("store", True) is not False
        msgs = []
        if self.prev:
            msgs = json.loads(json.dumps(store.get(self.prev)[1]))  # a copy: the template may edit parts
        msgs = [m for m in msgs if not m.get("_instructions")]  # a previous response's instructions do not carry over
        if body.get("instructions"):
            msgs.insert(0, {"role": "system", "content": str(body["instructions"]), "_instructions": True})
        if "input" not in body:
            raise BadRequest("input is required")
        msgs += input_messages(body["input"])
        self.messages = msgs  # what the conversation is after this request's input
        if self.json and not _mentions_json(msgs):
            raise BadRequest("text.format json_object needs the word JSON in the instructions or the input (as OpenAI)")
        chat = {"messages": [{k: v for k, v in m.items() if k != "_instructions"} for m in msgs]}
        eff = (body.get("reasoning") or {}).get("effort")
        if eff is not None:
            if eff not in EFFORTS:
                raise BadRequest(f"reasoning.effort must be one of {', '.join(EFFORTS)}")
            chat["chat_template_kwargs"] = {"reasoning_effort": EFFORTS[eff]}
        self.effort = eff
        tools = _tools(body.get("tools"))
        if tools:
            chat["tools"] = tools
        for k in ("temperature", "top_p", "top_k", "seed"):
            if body.get(k) is not None:
                chat[k] = body[k]
        chat["max_tokens"] = int(body.get("max_output_tokens") or default_max_tokens)
        chat["stream"] = bool(body.get("stream"))
        self.chat = chat

    def response(self, status, output, usage=None, incomplete=None, model_id="", error=None):
        b = self.body
        return {"id": self.id, "object": "response", "created_at": self.created, "status": status,
                "background": False, "error": error,
                "incomplete_details": {"reason": incomplete} if incomplete else None,
                "instructions": b.get("instructions"), "max_output_tokens": self.chat["max_tokens"],
                "model": model_id, "output": output, "parallel_tool_calls": False,
                "previous_response_id": self.prev, "reasoning": {"effort": self.effort, "summary": None},
                "store": self.store, "temperature": self.chat.get("temperature", 0.0),
                "text": {"format": {"type": self.fmt}}, "tool_choice": b.get("tool_choice", "auto"),
                "tools": b.get("tools") or [], "top_p": self.chat.get("top_p", 1.0), "truncation": "disabled",
                "usage": usage, "user": b.get("user"), "metadata": b.get("metadata") or {}}


def usage(n_in, cached, n_out, n_reasoning):
    return {"input_tokens": n_in, "input_tokens_details": {"cached_tokens": cached}, "output_tokens": n_out,
            "output_tokens_details": {"reasoning_tokens": n_reasoning}, "total_tokens": n_in + n_out}


class Stream:
    """the Responses streaming events for one reply. send(event_type, payload) writes one SSE event."""

    def __init__(self, req, send, thinking, model_id):
        self.req, self.send_raw, self.model_id = req, send, model_id
        self.seq = 0
        self.thinking = thinking   # still inside the model's thinking
        self.had_thinking = thinking
        self.acc = ""              # all reply text so far
        self.r_sent = 0            # reasoning chars sent
        self.ans_from = None if thinking else 0  # index in acc after </think>
        self.a_raw = 0             # answer chars (from ans_from) looked at
        self.answer = ""           # answer text sent
        self.gate = JsonGate() if req.json else None
        self.ids = {"rs": new_id("rs"), "msg": new_id("msg")}
        self.items = []            # open / closed output items, in order: ("rs" | "msg", output_index)
        self.r_open = self.m_open = False

    def send(self, typ, **payload):
        payload = dict(type=typ, sequence_number=self.seq, **payload)
        self.seq += 1
        self.send_raw(typ, payload)

    def begin(self):
        r = self.req.response("in_progress", [], model_id=self.model_id)
        self.send("response.created", response=r)
        self.send("response.in_progress", response=r)

    def _open_reasoning(self):
        self.r_idx = len(self.items)
        self.items.append("rs")
        self.send("response.output_item.added", output_index=self.r_idx,
                  item={"type": "reasoning", "id": self.ids["rs"], "summary": [], "content": [],
                        "status": "in_progress"})
        self.send("response.content_part.added", item_id=self.ids["rs"], output_index=self.r_idx, content_index=0,
                  part={"type": "reasoning_text", "text": ""})
        self.r_open = True

    def _close_reasoning(self):
        text = self.acc[:self.r_sent].strip()
        self.send("response.reasoning_text.done", item_id=self.ids["rs"], output_index=self.r_idx, content_index=0,
                  text=text)
        self.send("response.content_part.done", item_id=self.ids["rs"], output_index=self.r_idx, content_index=0,
                  part={"type": "reasoning_text", "text": text})
        self.send("response.output_item.done", output_index=self.r_idx,
                  item={"type": "reasoning", "id": self.ids["rs"], "summary": [],
                        "content": [{"type": "reasoning_text", "text": text}], "status": "completed"})
        self.r_open = False

    def _open_message(self):
        self.m_idx = len(self.items)
        self.items.append("msg")
        self.send("response.output_item.added", output_index=self.m_idx,
                  item={"type": "message", "id": self.ids["msg"], "status": "in_progress", "role": "assistant",
                        "content": []})
        self.send("response.content_part.added", item_id=self.ids["msg"], output_index=self.m_idx, content_index=0,
                  part={"type": "output_text", "text": "", "annotations": [], "logprobs": []})
        self.m_open = True

    def piece(self, text):
        self.acc += text
        if self.thinking:
            i = self.acc.find(THINK_END)
            end = i if i >= 0 else len(self.acc)
            if i < 0:  # hold back what could be the start of </think>
                for k in range(len(THINK_END) - 1, 0, -1):
                    if self.acc.endswith(THINK_END[:k]):
                        end -= k
                        break
            if end > self.r_sent:
                if not self.r_open:
                    self._open_reasoning()
                self.send("response.reasoning_text.delta", item_id=self.ids["rs"], output_index=self.r_idx,
                          content_index=0, delta=self.acc[self.r_sent:end])
                self.r_sent = end
            if i < 0:
                return
            if not self.r_open:
                self._open_reasoning()
            self._close_reasoning()
            self.thinking = False
            self.ans_from = i + len(THINK_END)
        new = self.acc[self.ans_from + self.a_raw:]
        self.a_raw += len(new)
        if self.gate is not None:
            delta = self.gate.feed(new)
        else:
            delta = new if self.answer else new.lstrip()  # the answer's leading white space is left out
        if delta:
            if not self.m_open:
                self._open_message()
            self.send("response.output_text.delta", item_id=self.ids["msg"], output_index=self.m_idx,
                      content_index=0, delta=delta, logprobs=[])
            self.answer += delta

    @property
    def done(self):
        """JSON mode: the object has closed, generation can stop"""
        return self.gate is not None and self.gate.done

    def finish(self, status, usage_obj, incomplete=None):
        """closes the open items and sends response.completed / incomplete / failed; returns (the response object,
        reasoning, answer)"""
        if self.r_open:
            self.r_sent = len(self.acc)
            self._close_reasoning()
        answer = self.answer
        # what the model wrote after its thinking: the conversation continues from it (previous_response_id), so a
        # follow-up prompt repeats the tokens fed and reuses the cache, also when JSON mode cut text around the object
        self.raw_answer = self.acc[self.ans_from:].strip() if self.ans_from is not None else ""
        error = None
        if self.gate is not None and status == "completed":
            bad = self.gate.problem()
            if bad:
                status, error = "failed", {"code": "invalid_json", "message": "JSON mode: " + bad}
        if not self.m_open and (status == "completed" or not self.had_thinking):
            self._open_message()
        item_status = "completed" if status == "completed" else "incomplete"  # failed: no item status of its own
        if self.m_open:
            part = {"type": "output_text", "text": answer, "annotations": [], "logprobs": []}
            self.send("response.output_text.done", item_id=self.ids["msg"], output_index=self.m_idx, content_index=0,
                      text=answer, logprobs=[])
            self.send("response.content_part.done", item_id=self.ids["msg"], output_index=self.m_idx,
                      content_index=0, part=part)
            self.send("response.output_item.done", output_index=self.m_idx,
                      item={"type": "message", "id": self.ids["msg"], "status": item_status, "role": "assistant",
                            "content": [part]})
        reasoning = self.acc[:self.r_sent].strip() if self.had_thinking else None
        items = []
        if reasoning is not None:
            items.append({"type": "reasoning", "id": self.ids["rs"], "summary": [],
                          "content": [{"type": "reasoning_text", "text": reasoning}], "status": "completed"})
        if self.m_open:
            items.append({"type": "message", "id": self.ids["msg"], "status": item_status, "role": "assistant",
                          "content": [{"type": "output_text", "text": answer, "annotations": [], "logprobs": []}]})
        r = self.req.response(status, items, usage_obj, incomplete, self.model_id, error)
        self.send("response." + status, response=r)
        return r, reasoning, answer
