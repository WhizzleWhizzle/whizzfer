"""Pinned mTLS PKI, one-time pairing tokens, and SSL context builders for Whizzfer Cluster.

Uses the system `openssl` CLI (compatible with both macOS LibreSSL 3.3+ and OpenSSL 3/4)
with ECDSA P-256 keys and explicit X.509 v3 extension files so no third-party crypto pip
dependencies are required.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

PEM_CERT_RE = re.compile(
    r"-----BEGIN CERTIFICATE-----\s*([A-Za-z0-9+/=\s]+?)\s*-----END CERTIFICATE-----"
)
IPV4_IFCONFIG_RE = re.compile(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b")
IPV6_IFCONFIG_RE = re.compile(r"\binet6\s+([0-9a-fA-F:]+)(?:%[^\s]+)?\b")


def _openssl_bin() -> str:
    return shutil.which("openssl") or "/usr/bin/openssl"


def _run_openssl(args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    cmd = [_openssl_bin(), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"openssl {' '.join(args[:2])} failed: {err}")
    return res


def _chmod_private(path: str) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _chmod_dir_private(path: str) -> None:
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def cert_fingerprint(pem_or_der: bytes | str) -> str:
    """Return lowercase SHA-256 hex digest of an X.509 certificate (PEM or DER)."""
    if isinstance(pem_or_der, str):
        raw_bytes = pem_or_der.encode("utf-8")
    else:
        raw_bytes = bytes(pem_or_der)

    text = raw_bytes.decode("ascii", errors="ignore")
    match = PEM_CERT_RE.search(text)
    if match:
        der = base64.b64decode("".join(match.group(1).split()))
    else:
        der = raw_bytes
    return hashlib.sha256(der).hexdigest()


def format_fingerprint(hex_digest: str) -> str:
    """Format a hex SHA-256 fingerprint as colon-separated uppercase pairs."""
    clean = (hex_digest or "").strip().upper()
    return ":".join(clean[i : i + 2] for i in range(0, len(clean), 2))


def discover_local_ips() -> list[str]:
    """Discover local loopback, LAN, Thunderbolt, and Tailscale IP addresses cleanly."""
    found: list[str] = ["127.0.0.1", "::1"]
    seen = set(found)

    def _add(ip_str: str) -> None:
        ip_str = ip_str.strip().split("%", 1)[0]
        if not ip_str or ip_str in seen:
            return
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            return
        # Skip unspecified / multicast addresses
        if addr.is_unspecified or addr.is_multicast:
            return
        # Skip link-local IPv6 (fe80::) in SANs; keep IPv4 link-local (169.254.x.x) for TB P2P
        if addr.version == 6 and addr.is_link_local:
            return
        seen.add(ip_str)
        found.append(ip_str)

    # Best-effort primary outbound IP without transmitting packets
    for target in ("1.1.1.1", "10.255.255.255"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect((target, 1))
                _add(s.getsockname()[0])
            finally:
                s.close()
        except OSError:
            pass

    # Parse ifconfig on macOS/BSD/Linux (fast, catches LAN, TB, and Tailscale 100.64.0.0/10)
    try:
        ifconfig_bin = shutil.which("ifconfig") or ("/sbin/ifconfig" if os.path.exists("/sbin/ifconfig") else "ifconfig")
        r = subprocess.run([ifconfig_bin], capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            for m in IPV4_IFCONFIG_RE.finditer(r.stdout):
                _add(m.group(1))
            for m in IPV6_IFCONFIG_RE.finditer(r.stdout):
                _add(m.group(1))
    except (OSError, subprocess.TimeoutExpired):
        pass

    return found


def pick_primary_lan_ip(ips: list[str] | None = None) -> str:
    """Pick the most suitable non-loopback IPv4 address for LAN/Tailscale pairing URLs."""
    candidates = ips if ips is not None else discover_local_ips()
    lan_rfc1918: list[str] = []
    tailscale: list[str] = []
    other_v4: list[str] = []
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    for raw in candidates:
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if addr.version != 4 or addr.is_loopback or addr.is_link_local:
            continue
        if addr in cgnat:
            tailscale.append(raw)
        elif addr.is_private:
            lan_rfc1918.append(raw)
        else:
            other_v4.append(raw)
    if lan_rfc1918:
        return lan_rfc1918[0]
    if tailscale:
        return tailscale[0]
    if other_v4:
        return other_v4[0]
    return "127.0.0.1"


def _sanitize_cn(name: str, fallback: str = "whizzfer-node") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "-", str(name or "").strip())
    clean = clean.strip("-")[:60]
    return clean or fallback


def _build_san_entries(
    dns_names: list[str] | None = None,
    ips: list[str] | None = None,
    extra_sans: list[str] | None = None,
) -> list[str]:
    entries: list[str] = []
    seen: set[str] = set()

    def _push(entry: str) -> None:
        if entry and entry not in seen:
            seen.add(entry)
            entries.append(entry)

    _push("DNS:localhost")
    for name in dns_names or []:
        n = str(name or "").strip()
        if not n:
            continue
        try:
            ipaddress.ip_address(n)
            _push(f"IP:{n}")
        except ValueError:
            # Strip unsafe characters for OpenSSL config safety
            safe = re.sub(r"[^A-Za-z0-9.*-]", "", n)
            if safe:
                _push(f"DNS:{safe}")

    for raw_ip in ips or []:
        raw_ip = str(raw_ip or "").strip().split("%", 1)[0]
        if not raw_ip:
            continue
        try:
            addr = ipaddress.ip_address(raw_ip)
            if addr.version == 6 and addr.is_link_local:
                continue
            _push(f"IP:{addr}")
        except ValueError:
            pass

    for raw in extra_sans or []:
        raw = str(raw or "").strip()
        if not raw:
            continue
        if raw.startswith(("DNS:", "IP:")):
            _push(raw)
        else:
            try:
                addr = ipaddress.ip_address(raw)
                _push(f"IP:{addr}")
            except ValueError:
                safe = re.sub(r"[^A-Za-z0-9.*-]", "", raw)
                if safe:
                    _push(f"DNS:{safe}")

    return entries


def _write_temp_file(directory: str, name: str, content: str) -> str:
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class ClusterPKI:
    """Manages the pinned cluster CA, Primary cert/key, and signed Secondary certs."""

    def __init__(self, pki_dir: str):
        self.pki_dir = os.path.abspath(pki_dir)
        self.ca_cert_path = os.path.join(self.pki_dir, "ca.crt")
        self.ca_key_path = os.path.join(self.pki_dir, "ca.key")
        self.ca_serial_path = os.path.join(self.pki_dir, "ca.srl")
        self.primary_cert_path = os.path.join(self.pki_dir, "primary.crt")
        self.primary_key_path = os.path.join(self.pki_dir, "primary.key")
        self._lock = threading.RLock()

    def ensure_initialized(self, extra_sans: list[str] | None = None) -> dict:
        """Ensure CA and Primary server+client certificates exist under pki_dir."""
        with self._lock:
            os.makedirs(self.pki_dir, exist_ok=True)
            _chmod_dir_private(self.pki_dir)

            if not (os.path.exists(self.ca_cert_path) and os.path.exists(self.ca_key_path)):
                self._generate_ca()

            if not (os.path.exists(self.primary_cert_path) and os.path.exists(self.primary_key_path)):
                self._generate_primary_cert(extra_sans=extra_sans)

            return {
                "pki_dir": self.pki_dir,
                "ca_cert_path": self.ca_cert_path,
                "ca_key_path": self.ca_key_path,
                "primary_cert_path": self.primary_cert_path,
                "primary_key_path": self.primary_key_path,
                "ca_fingerprint": self.ca_fingerprint(),
                "primary_fingerprint": self.primary_fingerprint(),
            }

    def refresh_primary_cert(self, extra_sans: list[str] | None = None) -> dict:
        """Re-issue the Primary certificate with freshly discovered SANs."""
        with self._lock:
            self.ensure_initialized()
            self._generate_primary_cert(extra_sans=extra_sans)
            return {
                "primary_cert_path": self.primary_cert_path,
                "primary_fingerprint": self.primary_fingerprint(),
            }

    def _generate_ca(self) -> None:
        with tempfile.TemporaryDirectory(prefix="whz_ca_") as td:
            key_tmp = os.path.join(td, "ca.key")
            crt_tmp = os.path.join(td, "ca.crt")
            cfg_path = _write_temp_file(
                td,
                "ca.cnf",
                "[req]\n"
                "distinguished_name = req_dn\n"
                "x509_extensions = v3_ca\n"
                "prompt = no\n\n"
                "[req_dn]\n"
                "O = Whizzfer Cluster\n"
                "CN = Whizzfer Cluster Root CA\n\n"
                "[v3_ca]\n"
                "subjectKeyIdentifier = hash\n"
                "basicConstraints = critical, CA:TRUE, pathlen:0\n"
                "keyUsage = critical, digitalSignature, cRLSign, keyCertSign\n",
            )
            _run_openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", key_tmp])
            _run_openssl([
                "req", "-new", "-x509", "-sha256", "-days", "3650",
                "-key", key_tmp, "-out", crt_tmp, "-config", cfg_path,
            ])
            shutil.copyfile(key_tmp, self.ca_key_path)
            _chmod_private(self.ca_key_path)
            shutil.copyfile(crt_tmp, self.ca_cert_path)

    def _sign_leaf(
        self,
        common_name: str,
        dns_names: list[str] | None = None,
        ips: list[str] | None = None,
        extra_sans: list[str] | None = None,
        days: int = 825,
    ) -> tuple[str, str]:
        cn = _sanitize_cn(common_name)
        sans = _build_san_entries(dns_names=dns_names, ips=ips, extra_sans=extra_sans)
        san_line = ", ".join(sans) if sans else "DNS:localhost, IP:127.0.0.1"

        with tempfile.TemporaryDirectory(prefix="whz_leaf_") as td:
            key_path = os.path.join(td, "leaf.key")
            csr_path = os.path.join(td, "leaf.csr")
            crt_path = os.path.join(td, "leaf.crt")

            req_cfg = _write_temp_file(
                td,
                "req.cnf",
                "[req]\n"
                "distinguished_name = req_dn\n"
                "prompt = no\n\n"
                "[req_dn]\n"
                "O = Whizzfer Cluster\n"
                f"CN = {cn}\n",
            )
            ext_cfg = _write_temp_file(
                td,
                "ext.cnf",
                "[v3_leaf]\n"
                "basicConstraints = critical, CA:FALSE\n"
                "keyUsage = critical, digitalSignature, keyEncipherment\n"
                "extendedKeyUsage = serverAuth, clientAuth\n"
                "subjectKeyIdentifier = hash\n"
                f"subjectAltName = {san_line}\n",
            )
            _run_openssl(["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", key_path])
            _run_openssl(["req", "-new", "-key", key_path, "-out", csr_path, "-config", req_cfg])

            sign_cmd = [
                "x509", "-req", "-sha256", "-days", str(int(days)),
                "-in", csr_path,
                "-CA", self.ca_cert_path,
                "-CAkey", self.ca_key_path,
                "-out", crt_path,
                "-extfile", ext_cfg,
                "-extensions", "v3_leaf",
            ]
            if os.path.exists(self.ca_serial_path):
                sign_cmd.extend(["-CAserial", self.ca_serial_path])
            else:
                sign_cmd.extend(["-CAcreateserial", "-CAserial", self.ca_serial_path])
            _run_openssl(sign_cmd)

            with open(crt_path, "r", encoding="utf-8") as f:
                cert_pem = f.read()
            with open(key_path, "r", encoding="utf-8") as f:
                key_pem = f.read()
            return cert_pem, key_pem

    def _generate_primary_cert(self, extra_sans: list[str] | None = None) -> None:
        hostname = socket.gethostname()
        dns = ["localhost", hostname]
        if "." not in hostname:
            dns.append(f"{hostname}.local")
        ips = discover_local_ips()
        cert_pem, key_pem = self._sign_leaf(
            common_name="whizzfer-primary",
            dns_names=dns,
            ips=ips,
            extra_sans=extra_sans,
            days=825,
        )
        with open(self.primary_key_path, "w", encoding="utf-8") as f:
            f.write(key_pem)
        _chmod_private(self.primary_key_path)
        with open(self.primary_cert_path, "w", encoding="utf-8") as f:
            f.write(cert_pem)

    def issue_node_cert(
        self,
        node_id: str,
        common_name: str | None = None,
        ips: list[str] | None = None,
        dns_names: list[str] | None = None,
        days: int = 825,
    ) -> dict:
        """Issue a CA-signed client+server mTLS certificate for a Secondary worker node."""
        with self._lock:
            self.ensure_initialized()
            cn = _sanitize_cn(common_name or node_id, fallback="whizzfer-worker")
            all_dns = list(dns_names or [])
            if node_id:
                all_dns.append(node_id)
            if common_name:
                all_dns.append(common_name)
                if "." not in common_name:
                    all_dns.append(f"{common_name}.local")
            all_ips = list(ips or [])
            if "127.0.0.1" not in all_ips:
                all_ips.append("127.0.0.1")

            cert_pem, key_pem = self._sign_leaf(
                common_name=cn,
                dns_names=all_dns,
                ips=all_ips,
                days=days,
            )
            ca_pem = self.ca_pem()
            return {
                "cert_pem": cert_pem,
                "key_pem": key_pem,
                "ca_pem": ca_pem,
                "fingerprint": cert_fingerprint(cert_pem),
                "ca_fingerprint": cert_fingerprint(ca_pem),
            }

    def ca_pem(self) -> str:
        with open(self.ca_cert_path, "r", encoding="utf-8") as f:
            return f.read()

    def primary_pem(self) -> str:
        with open(self.primary_cert_path, "r", encoding="utf-8") as f:
            return f.read()

    def ca_fingerprint(self) -> str:
        return cert_fingerprint(self.ca_pem())

    def primary_fingerprint(self) -> str:
        return cert_fingerprint(self.primary_pem())


class PairingTokenStore:
    """Thread-safe one-time 6-digit pairing token store with TTL and rate limiting."""

    def __init__(
        self,
        ttl_s: float = 600.0,
        max_failures: int = 10,
        rate_window_s: float = 60.0,
    ):
        self.ttl_s = float(ttl_s)
        self.max_failures = int(max_failures)
        self.rate_window_s = float(rate_window_s)
        self._lock = threading.Lock()
        self._tokens: dict[str, dict] = {}
        self._failures: dict[str, collections.deque] = collections.defaultdict(collections.deque)

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, info in self._tokens.items() if info["expires_at"] <= now]
        for tok in expired:
            del self._tokens[tok]

    def create(self, ttl_s: float | None = None, metadata: dict | None = None) -> dict:
        ttl = float(self.ttl_s if ttl_s is None else ttl_s)
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            for _ in range(32):
                token = f"{secrets.randbelow(1_000_000):06d}"
                if token not in self._tokens:
                    break
            expires_at = now + ttl
            rec = {
                "token": token,
                "created_at": now,
                "expires_at": expires_at,
                "ttl_s": ttl,
                "metadata": dict(metadata or {}),
            }
            self._tokens[token] = rec
            return {
                "token": token,
                "created_at": now,
                "expires_at": expires_at,
                "ttl_s": ttl,
            }

    def consume(self, token: str, client_ip: str = "default") -> tuple[bool, dict | str]:
        """Validate and atomically consume a one-time 6-digit token."""
        cand = str(token or "").strip()
        ip_key = str(client_ip or "default")
        now = time.time()

        with self._lock:
            self._prune_locked(now)

            # Enforce sliding-window rate limit on failed attempts per client IP
            fails = self._failures[ip_key]
            cutoff = now - self.rate_window_s
            while fails and fails[0] < cutoff:
                fails.popleft()
            if len(fails) >= self.max_failures:
                return False, "rate_limited"

            matched_key: str | None = None
            cand_bytes = cand.encode("utf-8")
            # Constant-time scan across all active tokens
            for active_tok in list(self._tokens.keys()):
                if hmac.compare_digest(active_tok.encode("utf-8"), cand_bytes):
                    matched_key = active_tok

            if matched_key is None:
                fails.append(now)
                return False, "invalid_or_expired"

            rec = self._tokens.pop(matched_key)
            return True, dict(rec.get("metadata") or {})

    def active_count(self) -> int:
        with self._lock:
            self._prune_locked(time.time())
            return len(self._tokens)

    def revoke_all(self) -> None:
        with self._lock:
            self._tokens.clear()


def build_server_ssl_context(
    cert_path: str,
    key_path: str,
    ca_path: str,
    require_client_cert: bool = True,
) -> ssl.SSLContext:
    """Build a TLS 1.2+ server SSLContext pinned to the cluster CA."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    ctx.load_verify_locations(cafile=ca_path)
    ctx.verify_mode = ssl.CERT_REQUIRED if require_client_cert else ssl.CERT_OPTIONAL
    return ctx


def build_client_ssl_context(
    cert_path: str | None,
    key_path: str | None,
    ca_path: str,
    check_hostname: bool = False,
) -> ssl.SSLContext:
    """Build a TLS 1.2+ client SSLContext pinned to the cluster CA with client cert auth."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = bool(check_hostname)
    ctx.load_verify_locations(cafile=ca_path)
    ctx.verify_mode = ssl.CERT_REQUIRED
    if cert_path and key_path:
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return ctx


def build_bootstrap_client_ssl_context() -> ssl.SSLContext:
    """Build a TLS client context used solely for the one-time token bootstrap call."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class ThreadingTLSHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that performs TLS handshakes inside worker threads with bounded timeout."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, ssl_context: ssl.SSLContext):
        self._ssl_context = ssl_context
        super().__init__(server_address, RequestHandlerClass)
        self.socket = ssl_context.wrap_socket(
            self.socket,
            server_side=True,
            do_handshake_on_connect=False,
        )

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(5.0)
            request.do_handshake()
            request.settimeout(30.0)
        except (ssl.SSLError, OSError):
            try:
                self.shutdown_request(request)
            except Exception:
                pass
            return
        super().process_request_thread(request, client_address)

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ssl.SSLError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)
