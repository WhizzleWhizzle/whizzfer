"""Streaming and non-streaming parser for model reasoning (<think>/[THINK]), OpenAI tool calls
(Qwen4 XML <tool_call><function=...><parameter=...> and Mistral v15 [TOOL_CALLS]name[ARGS]{...}),
stop sequences, and OpenAI Chat Completions request normalization.
"""
import hashlib
import json
import re
import uuid


# ------------------------------------------------------------------ request normalizers
def normalize_stop(raw):
    """OpenAI `stop` field (None, str, or list[str]) -> tuple of non-empty stop strings."""
    if not raw:
        return ()
    if isinstance(raw, str):
        return (raw,) if raw else ()
    if isinstance(raw, list):
        return tuple(s for s in raw if isinstance(s, str) and s)
    return ()


def normalize_qwen4_effort(effort):
    """Map OpenAI/common reasoning_effort spellings to Qwen4's ('xhigh', 'high', 'low', 'off')."""
    if effort is None:
        return None
    e = str(effort).strip().lower()
    mapping = {
        "none": "off",
        "minimal": "off",
        "off": "off",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "xhigh",
        "max": "xhigh",
    }
    return mapping.get(e, e)


def normalize_m5_effort(effort, enable_thinking=None):
    """Map OpenAI/common reasoning_effort spellings to Mistral 5's ('low', 'high', 'max')."""
    if enable_thinking is False:
        return "low"
    if not effort:
        return None
    e = str(effort).strip().lower()
    mapping = {
        "none": "low",
        "minimal": "low",
        "off": "low",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "max",
        "max": "max",
    }
    return mapping.get(e, "low")


def normalize_mg_effort(effort, enable_thinking=None):
    """Map OpenAI/common reasoning_effort spellings to Muse Glimmer 1.5's ('low', 'medium', 'high', 'xhigh')."""
    if enable_thinking is False:
        return "low"
    if not effort:
        return None
    e = str(effort).strip().lower()
    mapping = {
        "none": "low",
        "minimal": "low",
        "off": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "xhigh",
    }
    return mapping.get(e, "medium")


def normalize_ds41_effort(effort, enable_thinking=None):
    """Map OpenAI reasoning_effort + enable_thinking to DeepSeek-V4.1 (thinking_mode, reasoning_effort)."""
    if enable_thinking is False:
        return "chat", "high"
    if effort is None:
        return ("thinking" if enable_thinking is not False else "chat"), "high"
    if isinstance(effort, int) and not isinstance(effort, bool):
        return "thinking", max(1, min(100, effort))
    e = str(effort).strip().lower()
    if e in ("off", "none"):
        return ("thinking" if enable_thinking is True else "chat"), "high"
    if e.isdigit():
        return "thinking", max(1, min(100, int(e)))
    valid = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
    return "thinking", valid.get(e, "high")


def _parse_args_to_dict(raw):
    """OpenAI tool_calls[].function.arguments (JSON string or dict) -> dict for Qwen4 jinja template."""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            v = json.loads(s)
            if isinstance(v, dict):
                return v
            return {"value": v}
        except ValueError:
            return {"_raw": s}
    return {"value": raw}


def normalize_qwen4_messages(messages):
    """Return a template-safe shallow copy of OpenAI Chat Completions messages for Qwen4's chat_template.jinja.

    Fixes real-world OpenAI client incompatibilities:
    - tool_calls[].function.arguments sent as JSON strings -> dict (Qwen4 jinja throws on non-dict!)
    - content part types 'input_text' / 'output_text' -> 'text'
    - content=None on assistant/tool messages -> ''
    - non-string/non-list tool output -> JSON string
    """
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            out.append(m)
            continue
        nm = dict(m)
        c = nm.get("content")
        if c is None:
            nm["content"] = ""
        elif isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict):
                    t = p.get("type")
                    if t in ("input_text", "output_text"):
                        parts.append({"type": "text", "text": str(p.get("text") or "")})
                    else:
                        parts.append(dict(p))
                elif isinstance(p, str):
                    parts.append({"type": "text", "text": p})
            nm["content"] = parts
        elif not isinstance(c, str):
            nm["content"] = json.dumps(c, ensure_ascii=False)

        tcs = nm.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            ntcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                ntc = dict(tc)
                fn = ntc.get("function")
                if isinstance(fn, dict):
                    nfn = dict(fn)
                    nfn["arguments"] = _parse_args_to_dict(nfn.get("arguments"))
                    ntc["function"] = nfn
                elif "arguments" in ntc:
                    ntc["arguments"] = _parse_args_to_dict(ntc.get("arguments"))
                ntcs.append(ntc)
            nm["tool_calls"] = ntcs
        out.append(nm)
    return out


def normalize_mg_messages(messages):
    """Template-safe copy of OpenAI messages for Muse Glimmer 1.5's chat_template.jinja.

    - Converts tool_calls[].function.arguments JSON strings -> dicts (required by render_atem).
    - Guarantees every role='tool' message resolves to a non-empty tool name (prevents template raise_exception).
    """
    out = normalize_qwen4_messages(messages)
    known_ids = {}
    for m in out:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or ():
            if isinstance(tc, dict) and tc.get("id"):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                if fn.get("name"):
                    known_ids[str(tc["id"])] = str(fn["name"])
    for m in out:
        if isinstance(m, dict) and (m.get("role") or "").lower() == "tool":
            if not m.get("name"):
                tcid = str(m.get("tool_call_id") or "")
                m["name"] = known_ids.get(tcid) or (tcid if tcid else "tool")
    return out


def normalize_ds41_messages(messages):
    """Template-safe copy of OpenAI messages for DeepSeek-V4.1's chat_template.jinja.

    - Maps role='developer' -> 'system' (template rejects 'developer').
    - Converts tool_calls[].function.arguments JSON strings -> dicts (template raises on strings).
    - Normalizes content=None -> '' and input_text/output_text blocks -> text.
    - Preserves reasoning_content / thinking.
    """
    out = normalize_qwen4_messages(messages)
    for m in out:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or "").lower()
        if role == "developer":
            m["role"] = "system"
    return out


# ------------------------------------------------------------------ tool schema coercion
def _tool_schemas(tools):
    """Build {tool_name: {param_name: json_schema_dict}} from OpenAI `tools`."""
    schemas = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        schemas[str(name)] = props
    return schemas


def _coerce_param(raw_val, schema=None):
    """Coerce a raw XML parameter text value according to its JSON Schema property type."""
    if schema and isinstance(schema, dict):
        t = schema.get("type")
        types = [t] if isinstance(t, str) else (list(t) if isinstance(t, list) else [])
        if types == ["string"] or (len(types) == 2 and "string" in types and "null" in types and raw_val.strip() != "null"):
            return raw_val
        s = raw_val.strip()
        if "null" in types and s == "null":
            return None
        if "boolean" in types:
            if s.lower() == "true":
                return True
            if s.lower() == "false":
                return False
        if "integer" in types:
            try:
                return int(s)
            except ValueError:
                pass
        if "number" in types:
            try:
                f = float(s)
                return int(f) if ("integer" in types and f.is_integer()) else f
            except ValueError:
                pass
        if "array" in types or "object" in types:
            try:
                return json.loads(s)
            except ValueError:
                pass
        if "string" in types:
            return raw_val

    # No explicit schema: keep strings unless clearly JSON literal / container
    s = raw_val.strip()
    if not s:
        return raw_val
    if s in ("true", "false", "null") or (s[0] in "{[" and s[-1] in "}]"):
        try:
            return json.loads(s)
        except ValueError:
            return raw_val
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", s):
        try:
            return json.loads(s)
        except ValueError:
            return raw_val
    return raw_val


def _strip_single_newline_wrap(s):
    """Qwen4's template wraps parameter values with one leading and one trailing newline."""
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


_QWEN_FN_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|$)", re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)


def _parse_qwen4_tool_block(inner, schemas):
    """Parse contents of one `<tool_call>...</tool_call>` block -> list of (name, args_json_str)."""
    results = []
    for fm in _QWEN_FN_RE.finditer(inner):
        name = fm.group(1).strip()
        body = fm.group(2)
        prop_map = schemas.get(name) or {}
        args = {}
        for pm in _QWEN_PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval_raw = _strip_single_newline_wrap(pm.group(2))
            args[pname] = _coerce_param(pval_raw, prop_map.get(pname))
        results.append((name, json.dumps(args, ensure_ascii=False)))
    if results:
        return results

    # Fallback: JSON object or array inside <tool_call>...</tool_call>
    s = inner.strip()
    if s.startswith("{") or s.startswith("["):
        try:
            obj = json.loads(s)
            items = obj if isinstance(obj, list) else [obj]
            for it in items:
                if isinstance(it, dict) and it.get("name"):
                    a = it.get("arguments", {})
                    a_str = a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
                    results.append((str(it["name"]), a_str))
        except ValueError:
            pass
    return results


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)(?:</atem:invoke>|$)', re.DOTALL)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)


def _unescape_xml_attr(s):
    return (s.replace("&quot;", '"')
             .replace("&#39;", "'")
             .replace("&lt;", "<")
             .replace("&gt;", ">")
             .replace("&amp;", "&"))


def _parse_atem_tool_block(body, schemas, default_name=None):
    """Parse Muse Glimmer 1.5 `<atem:function_calls>...</atem:function_calls>` -> list of (name, args_json_str).
    Preserves whitespace in string parameter values verbatim (per chat_template.jinja spec)."""
    results = []
    for im in _ATEM_INVOKE_RE.finditer(body):
        name = _unescape_xml_attr(im.group(1)).strip()
        ibody = im.group(2)
        prop_map = schemas.get(name) or {}
        args = {}
        for pm in _ATEM_PARAM_RE.finditer(ibody):
            pname = _unescape_xml_attr(pm.group(1)).strip()
            pval_raw = pm.group(2)  # DO NOT strip spaces/newlines!
            args[pname] = _coerce_param(pval_raw, prop_map.get(pname))
        if name:
            results.append((name, json.dumps(args, ensure_ascii=False)))
    if results:
        return results
    # Fallback: raw JSON object if recipient was a known tool name
    s = body.strip()
    if default_name and s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return [(default_name, json.dumps(obj, ensure_ascii=False))]
        except ValueError:
            pass
    return results


_DS41_TAG = r"(?:｜DSML｜\s*|\|DSML\|\s*|dsml:)"
_DS41_INVOKE_RE = re.compile(
    rf"<{_DS41_TAG}invoke\s+name=[\"']([^\"']+)[\"']\s*>(.*?)(?:</{_DS41_TAG}invoke>|$)",
    re.DOTALL,
)
_DS41_PARAM_RE = re.compile(
    rf"<{_DS41_TAG}parameter\s+name=[\"']([^\"']+)[\"'](?:\s+string=[\"']([^\"']+)[\"'])?\s*>(.*?)</{_DS41_TAG}parameter>",
    re.DOTALL,
)
_DS41_CALLS_PAIRS = (
    ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
    ("<｜DSML｜ function_calls>", "</｜DSML｜ function_calls>"),
    ("<|DSML| calls>", "</|DSML| calls>"),
    ("<|DSML| function_calls>", "</|DSML| function_calls>"),
    ("<dsml:calls>", "</dsml:calls>"),
    ("<dsml:function_calls>", "</dsml:function_calls>"),
)
_DS41_CALLS_OPENS = tuple(p[0] for p in _DS41_CALLS_PAIRS)


def _parse_ds41_tool_block(inner, schemas):
    """Parse DeepSeek-V4.1 `<｜DSML｜ calls>...</｜DSML｜ calls>` body -> list of (name, args_json_str).
    Preserves string parameter whitespace verbatim when string='true'."""
    results = []
    for im in _DS41_INVOKE_RE.finditer(inner):
        name = _unescape_xml_attr(im.group(1)).strip()
        ibody = im.group(2)
        prop_map = schemas.get(name) or {}
        args = {}
        for pm in _DS41_PARAM_RE.finditer(ibody):
            pname = _unescape_xml_attr(pm.group(1)).strip()
            str_flag = (pm.group(2) or "").strip().lower()
            pval_raw = pm.group(3)
            if str_flag == "true":
                args[pname] = pval_raw
            elif str_flag == "false":
                s = pval_raw.strip()
                try:
                    args[pname] = json.loads(s)
                except ValueError:
                    args[pname] = _coerce_param(pval_raw, prop_map.get(pname))
            else:
                args[pname] = _coerce_param(pval_raw, prop_map.get(pname))
        if name:
            results.append((name, json.dumps(args, ensure_ascii=False)))
    if results:
        return results
    s = inner.strip()
    if s.startswith("{") or s.startswith("["):
        try:
            obj = json.loads(s)
            items = obj if isinstance(obj, list) else [obj]
            for it in items:
                if isinstance(it, dict) and it.get("name"):
                    a = it.get("arguments", {})
                    a_str = a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
                    results.append((str(it["name"]), a_str))
        except ValueError:
            pass
    return results


def _find_json_end(text, start):
    """Return index immediately after a balanced JSON value starting at `start` ('{' or '['), or -1 if incomplete."""
    if start >= len(text) or text[start] not in "{[":
        return -1
    stack = []
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if not stack or ch != stack[-1]:
                    return i + 1
                stack.pop()
                if not stack:
                    return i + 1
    return -1


def _partial_suffix_len(text, markers):
    """Length of the longest suffix of `text` that is a proper prefix of any marker in `markers`."""
    best = 0
    for m in markers:
        cap = min(len(text), len(m) - 1)
        for k in range(cap, best, -1):
            if text.endswith(m[:k]):
                best = k
                break
    return best


# ------------------------------------------------------------------ streaming parser
class ChatStreamParser:
    """Incremental parser turning raw decoded model text chunks into OpenAI deltas:
      - reasoning_content (from <think>...</think> or [THINK]...[/THINK])
      - content (visible answer text, with stop-sequence trimming)
      - tool_calls (OpenAI-format function tool calls)

    Feed chunks via `feed(piece)` -> list of event dicts:
      {"kind": "reasoning", "text": "..."}
      {"kind": "content", "text": "..."}
      {"kind": "tool_call", "tool_call": {"index": i, "id": "call_...", "type": "function", "function": {...}}}
    Call `finish()` at EOF to flush any held-back characters or unclosed blocks.
    """

    def __init__(self, fmt="qwen4", in_think=False, tools=None, stop=()):
        self.fmt = fmt
        self.tools = tools or None
        self.schemas = _tool_schemas(tools)
        self.stops = normalize_stop(stop)
        self.stopped = False

        if fmt == "m5":
            self.think_open = "[THINK]"
            self.think_close = "[/THINK]"
            self.tc_open = "[TOOL_CALLS]"
            self.tc_close = None
        elif fmt == "mg":
            self.think_open = ""
            self.think_close = ""
            self.tc_open = "<atem:function_calls>"
            self.tc_close = "</atem:function_calls>"
        elif fmt == "ds41":
            self.think_open = "<think>"
            self.think_close = "</think>"
            self.tc_open = "<｜DSML｜ calls>"
            self.tc_close = "</｜DSML｜ calls>"
            self._ds41_cur_open = self.tc_open
            self._ds41_cur_close = self.tc_close
        else:
            self.think_open = "<think>"
            self.think_close = "</think>"
            self.tc_open = "<tool_call>"
            self.tc_close = "</tool_call>"

        # State: "think" | "text" | "tool" | "mg_header" | "mg_body"
        if fmt == "mg":
            self.state = "mg_header"
            self.mg_recipient = "user"
            self.mg_tool_buf = []
            self.mg_eot = False
            self.mg_need_sep = False
        else:
            self.state = "think" if in_think else "text"
        self.buf = ""
        self.leading_ws_after_think = in_think  # strip leading whitespace before first visible text after </think>
        self.saw_any_output = in_think

        # Accumulated final fields (for non-streaming responses & inspection)
        self.reasoning_parts = []
        self.content_parts = []
        self.tool_calls = []

    def _make_tc(self, name, args_json):
        tc = {
            "index": len(self.tool_calls),
            "id": "call_" + uuid.uuid4().hex[:16],
            "type": "function",
            "function": {"name": name, "arguments": args_json},
        }
        self.tool_calls.append(tc)
        return {"kind": "tool_call", "tool_call": tc}

    def _emit_content(self, text, events):
        if not text:
            return
        if self.leading_ws_after_think:
            text = text.lstrip()
            if not text:
                return
            self.leading_ws_after_think = False
        self.saw_any_output = True
        self.content_parts.append(text)
        events.append({"kind": "content", "text": text})

    def _emit_reasoning(self, text, events):
        if not text:
            return
        self.saw_any_output = True
        self.reasoning_parts.append(text)
        events.append({"kind": "reasoning", "text": text})

    def _earliest_stop(self, s):
        best_i = -1
        for st in self.stops:
            i = s.find(st)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i = i
        return best_i

    def feed(self, piece):
        if not piece or self.stopped:
            return []
        self.buf += piece
        return self._drain(eof=False)

    def finish(self):
        if self.stopped:
            return []
        return self._drain(eof=True)

    def _drain(self, eof=False):
        if self.fmt == "mg":
            return self._drain_mg(eof=eof)
        events = []
        while self.buf and not self.stopped:
            if self.state == "think":
                idx = self.buf.find(self.think_close)
                if idx >= 0:
                    if idx > 0:
                        self._emit_reasoning(self.buf[:idx], events)
                    self.buf = self.buf[idx + len(self.think_close):]
                    self.state = "text"
                    self.leading_ws_after_think = True
                    continue
                if eof:
                    self._emit_reasoning(self.buf, events)
                    self.buf = ""
                    break
                hold = _partial_suffix_len(self.buf, (self.think_close,))
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    self._emit_reasoning(self.buf[:emit_n], events)
                    self.buf = self.buf[emit_n:]
                break

            if self.state == "text":
                # Check for opening think tag if nothing visible emitted yet (e.g. Mistral [THINK])
                if not self.saw_any_output and not self.content_parts and not self.tool_calls:
                    stripped = self.buf.lstrip()
                    if stripped.startswith(self.think_open):
                        off = self.buf.find(self.think_open)
                        self.buf = self.buf[off + len(self.think_open):]
                        self.state = "think"
                        self.saw_any_output = True
                        continue
                    if not eof and stripped and self.think_open.startswith(stripped):
                        break  # wait for more chars to confirm [THINK] / <think>

                # Check stop sequences AND tool_call open tag; whichever comes first wins
                stop_i = self._earliest_stop(self.buf)
                tc_i = -1
                tc_open_match = self.tc_open
                tc_close_match = self.tc_close
                if self.fmt == "ds41":
                    for op, cl in _DS41_CALLS_PAIRS:
                        idx = self.buf.find(op)
                        if idx >= 0 and (tc_i < 0 or idx < tc_i):
                            tc_i = idx
                            tc_open_match = op
                            tc_close_match = cl
                else:
                    tc_i = self.buf.find(self.tc_open)

                if stop_i >= 0 and (tc_i < 0 or stop_i <= tc_i):
                    if stop_i > 0:
                        self._emit_content(self.buf[:stop_i], events)
                    self.buf = ""
                    self.stopped = True
                    break

                if tc_i >= 0:
                    if tc_i > 0:
                        # Trim trailing whitespace right before tool_call if no content yet
                        pre = self.buf[:tc_i]
                        if self.content_parts or pre.strip():
                            self._emit_content(pre, events)
                    self.buf = self.buf[tc_i + len(tc_open_match):]
                    if self.fmt == "ds41":
                        self._ds41_cur_open = tc_open_match
                        self._ds41_cur_close = tc_close_match
                    self.state = "tool"
                    continue

                if eof:
                    if self.buf:
                        # Avoid emitting whitespace-only tail after tool calls
                        if self.tool_calls and not self.content_parts and not self.buf.strip():
                            self.buf = ""
                        else:
                            self._emit_content(self.buf, events)
                            self.buf = ""
                    break

                markers = (_DS41_CALLS_OPENS if self.fmt == "ds41" else (self.tc_open,)) + self.stops
                hold = _partial_suffix_len(self.buf, markers)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    # If we only have whitespace so far and we're waiting right after </think>, hold it
                    if self.leading_ws_after_think and not chunk.strip():
                        self.buf = self.buf[emit_n:]
                        continue
                    self._emit_content(chunk, events)
                    self.buf = self.buf[emit_n:]
                break

            if self.state == "tool":
                if self.fmt == "m5":
                    progressed = self._drain_m5_tool(events, eof)
                    if not progressed:
                        break
                elif self.fmt == "ds41":
                    progressed = self._drain_ds41_tool(events, eof)
                    if not progressed:
                        break
                else:
                    progressed = self._drain_qwen4_tool(events, eof)
                    if not progressed:
                        break
        return events

    def _drain_mg(self, eof=False):
        """Streaming state machine for Muse Glimmer 1.5 recipient-routed messages:
          [prompt ends with <|start|>assistant]
           to=self<|message|>...<|eom|>
          <|start|>assistant to=commentary<|message|>...<|eom|>
          <|start|>assistant to=TOOL<|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>
          <|start|>assistant to=user<|message|>...<|eot|>
        """
        events = []
        MSG_TAG = "<|message|>"
        EOM_TAG = "<|eom|>"
        EOT_TAGS = ("<|eot|>", "<|end_of_text|>")
        END_MARKERS = (EOM_TAG,) + EOT_TAGS

        while self.buf and not self.stopped and not self.mg_eot:
            if self.state == "mg_header":
                # Check if an EOT arrived right after EOM
                for et in EOT_TAGS:
                    ei = self.buf.find(et)
                    if ei >= 0 and (self.buf.find(MSG_TAG) < 0 or ei < self.buf.find(MSG_TAG)):
                        self.buf = ""
                        self.mg_eot = True
                        break
                if self.mg_eot:
                    break
                mi = self.buf.find(MSG_TAG)
                if mi >= 0:
                    hdr = self.buf[:mi]
                    self.buf = self.buf[mi + len(MSG_TAG):]
                    # Extract recipient from "... to=<recipient>"
                    to_m = re.search(r"\bto=([^\s<]+)", hdr)
                    rec = to_m.group(1).strip() if to_m else "user"
                    self.mg_recipient = rec
                    self.mg_tool_buf = []
                    self.mg_need_sep = (rec in ("user", "commentary") and bool(self.content_parts)
                                        and not self.content_parts[-1].endswith("\n"))
                    self.state = "mg_body"
                    continue
                if eof:
                    # Fallback if model never emitted <|message|>
                    clean = self.buf.replace("<|start|>assistant", "").strip()
                    if clean and not re.fullmatch(r"to=[^\s<]+", clean):
                        self._emit_content(clean, events)
                    self.buf = ""
                    break
                # Wait for <|message|> (if header gets absurdly long > 256 chars with no <|message|>, fall back to user content)
                if len(self.buf) > 256:
                    self.mg_recipient = "user"
                    self.state = "mg_body"
                    continue
                break

            if self.state == "mg_body":
                rec = self.mg_recipient
                is_self = (rec == "self")
                is_visible = (rec in ("user", "commentary"))

                # Find earliest protocol boundary (<|eom|>, <|eot|>, <|end_of_text|>)
                end_i = -1
                end_tag = None
                for m in END_MARKERS:
                    idx = self.buf.find(m)
                    if idx >= 0 and (end_i < 0 or idx < end_i):
                        end_i = idx
                        end_tag = m

                # For visible text, also check user-supplied stop sequences
                stop_i = self._earliest_stop(self.buf) if is_visible else -1
                if stop_i >= 0 and (end_i < 0 or stop_i <= end_i):
                    if stop_i > 0:
                        self._emit_content(self.buf[:stop_i], events)
                    self.buf = ""
                    self.stopped = True
                    break

                if end_i >= 0:
                    seg = self.buf[:end_i]
                    self.buf = self.buf[end_i + len(end_tag):]
                    if is_self:
                        if seg:
                            self._emit_reasoning(seg, events)
                    elif is_visible:
                        if seg:
                            if self.mg_need_sep:
                                seg = "\n\n" + seg
                                self.mg_need_sep = False
                            self._emit_content(seg, events)
                    else:
                        self.mg_tool_buf.append(seg)
                        full_body = "".join(self.mg_tool_buf)
                        self.mg_tool_buf = []
                        parsed = _parse_atem_tool_block(full_body, self.schemas, default_name=rec)
                        if parsed:
                            for name, args_json in parsed:
                                events.append(self._make_tc(name, args_json))
                        elif full_body.strip():
                            self._emit_content(full_body, events)
                    if end_tag in EOT_TAGS:
                        self.mg_eot = True
                        self.buf = ""
                        break
                    # <|eom|> -> next message header!
                    self.state = "mg_header"
                    continue

                if eof:
                    if is_self:
                        self._emit_reasoning(self.buf, events)
                    elif is_visible:
                        seg = self.buf
                        if seg and self.mg_need_sep:
                            seg = "\n\n" + seg
                            self.mg_need_sep = False
                        self._emit_content(seg, events)
                    else:
                        self.mg_tool_buf.append(self.buf)
                        full_body = "".join(self.mg_tool_buf)
                        self.mg_tool_buf = []
                        parsed = _parse_atem_tool_block(full_body, self.schemas, default_name=rec)
                        if parsed:
                            for name, args_json in parsed:
                                events.append(self._make_tc(name, args_json))
                        elif full_body.strip():
                            self._emit_content(full_body, events)
                    self.buf = ""
                    break

                # Streaming flush while inside body
                if not is_self and not is_visible:
                    # Tool block: hold until <|eom|>/<|eot|> so we parse complete <atem:function_calls>
                    break
                markers = END_MARKERS + (self.stops if is_visible else ())
                hold = _partial_suffix_len(self.buf, markers)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.buf = self.buf[emit_n:]
                    if is_self:
                        self._emit_reasoning(chunk, events)
                    else:
                        if self.mg_need_sep:
                            chunk = "\n\n" + chunk
                            self.mg_need_sep = False
                        self._emit_content(chunk, events)
                break
        return events

    def _drain_qwen4_tool(self, events, eof):
        idx = self.buf.find(self.tc_close)
        if idx >= 0:
            inner = self.buf[:idx]
            self.buf = self.buf[idx + len(self.tc_close):]
            parsed = _parse_qwen4_tool_block(inner, self.schemas)
            if parsed:
                for name, args_json in parsed:
                    events.append(self._make_tc(name, args_json))
            else:
                # Malformed block: emit verbatim so nothing is silently lost
                self._emit_content(self.tc_open + inner + self.tc_close, events)
            self.state = "text"
            self.leading_ws_after_think = True
            return True
        if eof:
            parsed = _parse_qwen4_tool_block(self.buf, self.schemas)
            if parsed:
                for name, args_json in parsed:
                    events.append(self._make_tc(name, args_json))
            elif self.buf.strip():
                self._emit_content(self.tc_open + self.buf, events)
            self.buf = ""
            self.state = "text"
            return True
        return False

    def _drain_ds41_tool(self, events, eof):
        cl = self._ds41_cur_close
        idx = self.buf.find(cl)
        if idx >= 0:
            inner = self.buf[:idx]
            self.buf = self.buf[idx + len(cl):]
            parsed = _parse_ds41_tool_block(inner, self.schemas)
            if parsed:
                for name, args_json in parsed:
                    events.append(self._make_tc(name, args_json))
            else:
                self._emit_content(self._ds41_cur_open + inner + cl, events)
            self.state = "text"
            self.leading_ws_after_think = True
            return True
        if eof:
            parsed = _parse_ds41_tool_block(self.buf, self.schemas)
            if parsed:
                for name, args_json in parsed:
                    events.append(self._make_tc(name, args_json))
            elif self.buf.strip():
                self._emit_content(self._ds41_cur_open + self.buf, events)
            self.buf = ""
            self.state = "text"
            return True
        return False

    def _drain_m5_tool(self, events, eof):
        s = self.buf.lstrip()
        lead = len(self.buf) - len(s)
        if not s:
            if eof:
                self.buf = ""
                self.state = "text"
                return True
            return False

        # Fallback: Mistral v3/v7 JSON array [TOOL_CALLS][{"name": ..., "arguments": ...}]
        if s.startswith("[") and not s.startswith("[ARGS]") and not s.startswith("[TOOL_CALLS]"):
            end = _find_json_end(s, 0)
            if end < 0:
                if not eof:
                    return False
                self._emit_content(self.tc_open + self.buf, events)
                self.buf = ""
                self.state = "text"
                return True
            raw_json = s[:end]
            self.buf = s[end:]
            try:
                arr = json.loads(raw_json)
                if isinstance(arr, list):
                    for it in arr:
                        if isinstance(it, dict) and it.get("name"):
                            a = it.get("arguments", {})
                            a_str = a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
                            events.append(self._make_tc(str(it["name"]), a_str))
                    self.state = "text"
                    self.leading_ws_after_think = True
                    return True
            except ValueError:
                pass
            self._emit_content(self.tc_open + raw_json, events)
            self.state = "text"
            return True

        # Mistral v15 native format: <name>[ARGS]<json_obj>
        args_i = s.find("[ARGS]")
        next_tc_i = s.find(self.tc_open)
        if args_i >= 0 and (next_tc_i < 0 or args_i < next_tc_i):
            name = s[:args_i].strip()
            after_args = args_i + len("[ARGS]")
            rest = s[after_args:]
            rest_lstrip = rest.lstrip()
            ws_len = len(rest) - len(rest_lstrip)
            if not rest_lstrip:
                if not eof:
                    return False
                if name:
                    events.append(self._make_tc(name, "{}"))
                self.buf = ""
                self.state = "text"
                return True
            if rest_lstrip[0] in "{[":
                end = _find_json_end(rest_lstrip, 0)
                if end < 0:
                    if not eof:
                        return False
                    # Truncated JSON at EOF (e.g. max_tokens cut off): emit best-effort raw args
                    if name:
                        events.append(self._make_tc(name, rest_lstrip.strip()))
                    self.buf = ""
                    self.state = "text"
                    return True
                raw_args = rest_lstrip[:end]
                # Validate & normalize JSON
                try:
                    parsed = json.loads(raw_args)
                    args_json = json.dumps(parsed, ensure_ascii=False)
                except ValueError:
                    args_json = raw_args
                if name:
                    events.append(self._make_tc(name, args_json))
                self.buf = rest[ws_len + end:]
                self.state = "text"
                self.leading_ws_after_think = True
                return True
            # Rare non-brace args: read until next [TOOL_CALLS] or EOF
            if next_tc_i >= 0 and next_tc_i > after_args:
                raw_args = s[after_args:next_tc_i].strip()
                if name:
                    events.append(self._make_tc(name, raw_args or "{}"))
                self.buf = s[next_tc_i:]
                self.state = "text"
                return True
            if eof:
                if name:
                    events.append(self._make_tc(name, rest_lstrip.strip() or "{}"))
                self.buf = ""
                self.state = "text"
                return True
            return False

        # No [ARGS] yet
        if next_tc_i >= 0:
            name = s[:next_tc_i].strip()
            if name:
                events.append(self._make_tc(name, "{}"))
            self.buf = s[next_tc_i:]
            self.state = "text"
            return True
        if eof:
            name = s.strip()
            if name:
                events.append(self._make_tc(name, "{}"))
            self.buf = ""
            self.state = "text"
            return True
        return False

    @property
    def reasoning(self):
        return "".join(self.reasoning_parts).strip()

    @property
    def content(self):
        return "".join(self.content_parts)

    def openai_message(self):
        """Standard OpenAI chat.completion choices[0].message dict."""
        msg = {"role": "assistant"}
        content = self.content
        if self.tool_calls:
            msg["content"] = content if content else None
            msg["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": dict(tc["function"])}
                for tc in self.tool_calls
            ]
        else:
            msg["content"] = content
        r = self.reasoning
        if r:
            msg["reasoning_content"] = r
        return msg

    def finish_reason(self, raw_finish):
        if self.stopped:
            return "stop"
        if self.tool_calls and raw_finish != "length":
            return "tool_calls"
        return raw_finish


# ------------------------------------------------------------------ multi-turn prefix alignment & cache helpers
def canon_text(content):
    """Flatten OpenAI message content (str | list[dict] | None) into plain text for canonical fingerprinting."""
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text", "")))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return "" if content is None else str(content)


def canon_tool_calls(raw_tcs):
    """Canonical tuple of (name, sorted_json_args) ignoring JSON whitespace differences."""
    if not isinstance(raw_tcs, list) or not raw_tcs:
        return ()
    out = []
    for tc in raw_tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "")
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        try:
            canon_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
        except TypeError:
            canon_args = str(args)
        out.append((name, canon_args))
    return tuple(out)


def asst_sig(msg):
    """Canonical assistant reply signature ignoring reasoning_content and outer whitespace."""
    if not isinstance(msg, dict):
        return ("", ())
    return (canon_text(msg.get("content")).strip(), canon_tool_calls(msg.get("tool_calls")))


def msgs_prefix_fp(msgs, tools, effort):
    """SHA-1 fingerprint of (effort, tools, messages) ignoring assistant reasoning_content & JSON whitespace."""
    h = hashlib.sha1()
    h.update(str(effort or "").encode("utf-8"))
    if tools:
        try:
            h.update(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        except TypeError:
            h.update(repr(tools).encode("utf-8"))
    for m in msgs or ():
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or "user").lower()
        txt = canon_text(m.get("content"))
        if role == "assistant":
            txt = txt.strip()
        row = (role, txt, canon_tool_calls(m.get("tool_calls")), str(m.get("tool_call_id") or ""))
        h.update(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def make_turn_record(msgs, tools, effort, prompt_ids, out_ids, end_tok_id, content, tool_calls):
    """Build an immutable continuation record for an engine session's turn ring."""
    return {
        "n_msgs": len(msgs),
        "n_end_after": prompt_ids.count(int(end_tok_id)) + 1,
        "prev_fp": msgs_prefix_fp(msgs, tools, effort),
        "asst_sig": ((content or "").strip(), canon_tool_calls(tool_calls)),
        "full_ids_with_end": list(prompt_ids) + list(out_ids) + [int(end_tok_id)],
    }


def splice_turn_continuation(turn_lists, raw_ids, msgs, tools, effort, end_tok_id, max_ctx):
    """Search candidate sessions' turn rings (newest first) for an exact continuation of a prior turn.

    When an OpenAI client strips reasoning_content or reformats tool-call JSON whitespace, splicing
    the exact prior generated tokens before the new tail preserves 100% KV/SSM prefix cache hits.
    """
    end_id = int(end_tok_id)
    for turns in turn_lists:
        if not turns:
            continue
        for lt in reversed(turns):
            n0 = lt["n_msgs"]
            if len(msgs) <= n0 + 1:
                continue
            m_asst = msgs[n0]
            if not isinstance(m_asst, dict) or (m_asst.get("role") or "").lower() != "assistant":
                continue
            if asst_sig(m_asst) != lt["asst_sig"]:
                continue
            if msgs_prefix_fp(msgs[:n0], tools, effort) != lt["prev_fp"]:
                continue
            target_end = lt["n_end_after"]
            seen = 0
            end_idx = -1
            for i, tid in enumerate(raw_ids):
                if tid == end_id:
                    seen += 1
                    if seen == target_end:
                        end_idx = i
                        break
            if end_idx < 0 or end_idx + 1 >= len(raw_ids):
                continue
            spliced = lt["full_ids_with_end"] + raw_ids[end_idx + 1:]
            if len(spliced) < max_ctx - 64:
                return spliced
    return raw_ids


_VOLATILE_SYS_RE = re.compile(
    r"(?:^|\n)\s*(?:Current date and time|Current date|Current time|Today's date|Current timestamp|Date|Time)\s*:",
    re.IGNORECASE,
)


def stable_system_prefix_messages(msgs):
    """Return a copy of the leading system/developer messages truncated right before any volatile
    timestamp line (e.g. pi's 'Current date and time: ...'), or None if no truncation applies."""
    lead = []
    for m in msgs or ():
        if not isinstance(m, dict) or (m.get("role") or "").lower() not in ("system", "developer"):
            break
        lead.append(m)
    if not lead:
        return None
    last = lead[-1]
    txt = canon_text(last.get("content"))
    mo = _VOLATILE_SYS_RE.search(txt)
    if not mo or mo.start() < 128:
        return None
    trimmed = dict(last, content=txt[:mo.start()])
    return lead[:-1] + [trimmed]
