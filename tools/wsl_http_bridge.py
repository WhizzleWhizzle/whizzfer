#!/usr/bin/env python3
"""
Pure-TCP zero-firewall reverse tunnel between WSL2 127.0.0.1:<port> and Windows 127.0.0.1:<port>.
Supports HTTP/1.1, streaming SSE, chunked encoding, and large payloads transparently (<0.1ms overhead).

Usage:
  1) Inside WSL2:   python3 /mnt/d/Repos/modelator/tools/wsl_http_bridge.py --mode wsl --port 8094 --ctrl-port 18094
  2) On Windows:    python  d:\Repos\modelator\tools\wsl_http_bridge.py --mode win --wsl-ip 172.20.100.84 --port 8094 --ctrl-port 18094
"""
import argparse
import queue
import socket
import threading
import time


def splice(a: socket.socket, b: socket.socket):
    def pipe(src: socket.socket, dst: socket.socket):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    t1 = threading.Thread(target=pipe, args=(a, b), daemon=True)
    t2 = threading.Thread(target=pipe, args=(b, a), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for s in (a, b):
        try:
            s.close()
        except OSError:
            pass


def run_wsl(port: int, ctrl_port: int):
    pool = queue.Queue()

    def accept_ctrl():
        cs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cs.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        cs.bind(("0.0.0.0", ctrl_port))
        cs.listen(32)
        print(f"[wsl-tunnel] Waiting for Windows connector on 0.0.0.0:{ctrl_port}", flush=True)
        while True:
            conn, addr = cs.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            pool.put(conn)

    def handle_client(cli: socket.socket):
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tun = None
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                cand = pool.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                cand.sendall(b"G")
                tun = cand
                break
            except OSError:
                try:
                    cand.close()
                except OSError:
                    pass
        if tun is None:
            cli.close()
            return
        splice(cli, tun)

    threading.Thread(target=accept_ctrl, daemon=True).start()
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("127.0.0.1", port))
    ls.listen(32)
    print(f"[wsl-tunnel] Listening for Harbor/LiteLLM on WSL 127.0.0.1:{port}", flush=True)
    while True:
        cli, _ = ls.accept()
        threading.Thread(target=handle_client, args=(cli,), daemon=True).start()


def run_win(wsl_ip: str, port: int, ctrl_port: int, pool_size: int = 6):
    sem = threading.Semaphore(pool_size)
    print(f"[win-tunnel] Connecting outbound to WSL {wsl_ip}:{ctrl_port} -> Windows 127.0.0.1:{port}", flush=True)

    def worker():
        tun = None
        try:
            tun = socket.create_connection((wsl_ip, ctrl_port), timeout=5.0)
            tun.settimeout(None)
            tun.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            b = tun.recv(1)
            sem.release()  # immediately replenish standby pool!
            if b != b"G":
                tun.close()
                return
            loc = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            loc.settimeout(None)
            loc.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            splice(tun, loc)
        except OSError:
            try:
                if tun:
                    tun.close()
            except OSError:
                pass
            time.sleep(0.5)
            sem.release()

    while True:
        sem.acquire()
        threading.Thread(target=worker, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["wsl", "win"], required=True)
    ap.add_argument("--wsl-ip", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--ctrl-port", type=int, default=18094)
    args = ap.parse_args()
    if args.mode == "wsl":
        run_wsl(args.port, args.ctrl_port)
    else:
        run_win(args.wsl_ip, args.port, args.ctrl_port)


if __name__ == "__main__":
    main()
