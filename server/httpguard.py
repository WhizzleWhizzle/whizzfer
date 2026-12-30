"""Request checks shared by the engine server and the UI server (both listen on 127.0.0.1 only)."""
from urllib.parse import urlsplit

LOOPBACK = ("127.0.0.1", "localhost", "[::1]")


def split_host(value):
    """'Name:8093' -> ('name', '8093'); '[::1]:80' -> ('[::1]', '80'); no port -> ('name', '')"""
    v = (value or "").strip().lower()
    if v.startswith("["):
        end = v.find("]")
        if end < 0:
            return v, ""
        rest = v[end + 1:]
        return v[:end + 1], rest[1:] if rest.startswith(":") else ""
    name, _, port = v.partition(":")
    return name.rstrip("."), port


def local_request_ok(handler, port, allowed_hosts=()):
    """None if the request may proceed, else an error message.

    Blocks other web pages from driving a local server through the user's browser: the Host header must name this
    machine (defeats DNS rebinding), a browser Origin must be this server, and POST bodies must be JSON (a cross-site
    form cannot send that without a CORS preflight, which these servers never answer).

    allowed_hosts (the allowed_hosts setting, lower case, no ports) are further names the request may address, for a
    reverse proxy on another port that keeps the Host header, such as `tailscale serve`: any port and scheme.

    A refused request's body is read and dropped here: left unread, it would be taken as the start of the next request
    on a kept-alive connection (a reverse proxy reuses its connections for other clients' requests)."""
    bad = _refusal(handler, port, allowed_hosts)
    if bad:
        _drain(handler)
    return bad


def read_body(handler, max_bytes=128 << 20):
    """Read an HTTP request body from `handler`, supporting both Content-Length and Transfer-Encoding: chunked."""
    te = (handler.headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks = []
        total = 0
        while True:
            line = handler.rfile.readline(65536)
            if not line:
                break
            size_str = line.split(b";", 1)[0].strip()
            if not size_str:
                continue
            size = int(size_str, 16)
            if size == 0:
                # consume optional trailers until blank line
                while True:
                    tr = handler.rfile.readline(65536)
                    if not tr or tr in (b"\r\n", b"\n"):
                        break
                break
            total += size
            if total > max_bytes:
                raise ValueError(f"request body exceeds {max_bytes} bytes")
            data = handler.rfile.read(size)
            chunks.append(data)
            handler.rfile.readline(4)  # trailing CRLF
        return b"".join(chunks)
    raw_cl = handler.headers.get("Content-Length")
    if not raw_cl:
        return b""
    n = int(raw_cl)
    if n < 0 or n > max_bytes:
        raise ValueError(f"invalid Content-Length {n}")
    return handler.rfile.read(n) if n else b""


def _drain(handler, limit=1 << 20):
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        n = -1
    if 0 <= n <= limit and "chunked" not in (handler.headers.get("Transfer-Encoding") or "").lower():
        if n:
            handler.rfile.read(n)
    else:
        handler.close_connection = True  # too large or not delimited: end the connection after the reply


def extract_api_key(handler):
    """API key from Authorization: Bearer <key> or x-api-key, or None"""
    auth = (handler.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    xk = (handler.headers.get("x-api-key") or "").strip()
    return xk or None


def _refusal(handler, port, allowed_hosts):
    allow_all = "*" in (allowed_hosts or ())
    host, hport = split_host(handler.headers.get("Host"))
    if not allow_all and not ((host in LOOPBACK and hport == str(port)) or host in allowed_hosts):
        return "requests must address 127.0.0.1 or localhost (or a name in the allowed_hosts setting)"
    origin = handler.headers.get("Origin")
    if origin and not allow_all:
        u = urlsplit(origin.strip().lower())
        ohost, oport = split_host(u.netloc)
        if not ((u.scheme == "http" and ohost in ("127.0.0.1", "localhost") and oport == str(port)) or
                (u.scheme in ("http", "https") and ohost in allowed_hosts)):
            return "requests from other web pages are not accepted"
    if handler.command == "POST":
        ctype = (handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return "POST bodies must be Content-Type: application/json"
    return None
