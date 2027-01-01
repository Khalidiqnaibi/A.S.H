"""
src/agent/server.py

The network side of the agent, separate from ASH's local control socket (which stays on 127.0.0.1):
the command port (mutual TLS with the one paired brain), the pairing port (open only while a code is showing) and
the answer to local-network discovery.
"""

from __future__ import annotations

import logging
import os
import secrets
import socket
import ssl
import threading
import time

from . import wire
from .core import Agent

logger = logging.getLogger("ash.agent")
CODE_S = 300.0


class Server:
    def __init__(self, agent: Agent, name: str = ""):
        self.agent = agent
        self.name = name or socket.gethostname()
        self.cert, self.key = wire.identity(agent.folder, self.name)
        self.brain_path = os.path.join(agent.folder, "brain.crt")
        self._slots = threading.BoundedSemaphore(4)
        self._pairing = False

    def start(self) -> None:
        for fn in (self._commands, self._discovery):
            threading.Thread(target=fn, daemon=True).start()

    def unpair(self) -> None:
        if os.path.exists(self.brain_path):
            os.remove(self.brain_path)

    @staticmethod
    def _listen(port: int) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("0.0.0.0", port))
        s.listen(8)
        return s

    def _commands(self) -> None:
        with self._listen(wire.PORT) as s:
            while True:
                conn, (ip, _) = s.accept()
                if not wire.local_address(ip) or not self._slots.acquire(blocking=False):
                    conn.close()
                    continue
                threading.Thread(target=self._one, args=(conn, ip), daemon=True).start()

    def _one(self, conn: socket.socket, ip: str) -> None:
        try:
            if not os.path.exists(self.brain_path):
                return
            with open(self.brain_path, encoding="ascii") as fh:
                ctx = wire.context(True, self.cert, self.key, trust=fh.read())     # read per connection: unpairing works at once
            conn.settimeout(15.0)
            with ctx.wrap_socket(conn, server_side=True) as tls:
                wire.send(tls, self.agent.handle(wire.recv(tls, wire.MAX_REQUEST)))
        except (OSError, ValueError, ssl.SSLError) as e:
            logger.warning("request from %s dropped: %s", ip, e)
        finally:
            conn.close()
            self._slots.release()

    # -- pairing ---------------------------------------------------------------------------------
    def pair(self, done) -> str:
        """A new one-time code. One attempt, five minutes; `done(ok)` is called once."""
        if self._pairing:
            raise RuntimeError("already pairing")
        s = self._listen(wire.PAIR_PORT)
        self._pairing = True
        code = f"{secrets.randbelow(10 ** 8):08d}"

        def work():
            ok = False
            end = time.monotonic() + CODE_S
            try:
                with s:
                    while time.monotonic() < end:
                        s.settimeout(max(1.0, end - time.monotonic()))
                        conn, (ip, _) = s.accept()
                        if not wire.local_address(ip):
                            conn.close()
                            continue
                        ok = self._pair_one(conn, code)      # right or wrong, the code is used up
                        break
            except Exception as e:                      # includes a malformed SPAKE message
                logger.warning("pairing failed: %s", type(e).__name__)
            finally:
                self._pairing = False
                self.agent.log("pair", "pairing attempt", "paired" if ok else "not paired")
                done(ok)

        threading.Thread(target=work, daemon=True).start()
        return code

    def _pair_one(self, conn: socket.socket, code: str) -> bool:
        from spake2 import SPAKE2_B
        conn.settimeout(15.0)
        ctx = wire.context(True, self.cert, self.key)
        with open(self.cert, encoding="ascii") as fh:
            mine = ssl.PEM_cert_to_DER_cert(fh.read())
        with ctx.wrap_socket(conn, server_side=True) as tls:
            first = wire.recv(tls, wire.MAX_REQUEST)
            spake = SPAKE2_B(code.encode())
            out = spake.start()
            secret = spake.finish(bytes.fromhex(first["spake"]))
            brain_pem = str(first["cert"])
            wire.send(tls, {"spake": out.hex(), "proof": wire.proof(secret, "agent", mine, brain_pem), "name": self.name})
            answer = str(wire.recv(tls, wire.MAX_REQUEST).get("proof", ""))
            if not secrets.compare_digest(answer, wire.proof(secret, "brain", mine, brain_pem)):
                return False
            with open(self.brain_path, "w", encoding="ascii") as fh:
                fh.write(brain_pem)
            wire.send(tls, {"ok": True})
            return True

    def _discovery(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("0.0.0.0", wire.FIND_PORT))
            while True:
                try:
                    data, (ip, port) = s.recvfrom(64)
                    if data == wire.FIND_MSG and wire.local_address(ip):
                        s.sendto(self.name[:60].encode("utf-8"), (ip, port))
                except OSError:
                    time.sleep(1.0)
