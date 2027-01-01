"""
Pairing, wrong code, unpairing, dropped connection, a changed address and command routing, over loopback.
Run from the repo root: python -m tests.tst_remote
"""
import socket
import tempfile
import threading
import time

from src.agent import wire
from src.agent.core import Agent
from src.agent.server import Server
from src.daemon.devices import remote


def check(label, ok):
    print(("ok   " if ok else "FAIL ") + label)
    assert ok, label


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fails(fn):
    try:
        fn()
    except remote.RemoteError:
        return True
    return False


def pair(server, book, code_override=None):
    done, result = threading.Event(), []
    code = server.pair(lambda ok: (result.append(ok), done.set()))
    if code_override:
        code = code_override(code)
    refused = fails(lambda: book.pair("127.0.0.1", code, "laptop"))
    done.wait(20)
    return refused, result


def main():
    wire.PORT, wire.PAIR_PORT = free_port(), free_port()
    remote.discover = lambda timeout=2.0: []
    with tempfile.TemporaryDirectory() as a_dir, tempfile.TemporaryDirectory() as b_dir:
        agent = Agent(a_dir, front=lambda: (1, "Notes", "notepad.exe", (0, 0, 10, 10)))
        server = Server(agent, "test")
        threading.Thread(target=server._commands, daemon=True).start()
        time.sleep(0.3)
        book = remote.DeviceBook(b_dir)

        refused, result = pair(server, book, lambda c: f"{(int(c) + 1) % 10 ** 8:08d}")
        check("a wrong code is refused on both sides", refused and result == [False] and not book.items)
        check("the code is used up", fails(lambda: book.pair("127.0.0.1", "00000000", "laptop")))
        refused, result = pair(server, book)
        check("the right code pairs", not refused and result == [True] and "laptop" in book.items)
        check("a paired call works", book.call("laptop", "capabilities")["open_apps"] is False)

        real = book.items["laptop"]["host"]
        book.items["laptop"]["host"] = "127.0.0.2"          # nothing listens there on most systems
        remote.discover = lambda timeout=2.0: [("test", real)]
        check("a changed address is found again", bool(book.call("laptop", "capabilities")))
        remote.discover = lambda timeout=2.0: []

        server.unpair()
        check("after unpairing the brain is turned away", fails(lambda: book.call("laptop", "capabilities")))

        with socket.socket() as dropper:
            dropper.bind(("127.0.0.1", 0))
            dropper.listen()
            good, wire.PORT = wire.PORT, dropper.getsockname()[1]
            threading.Thread(target=lambda: dropper.accept()[0].close(), daemon=True).start()
            check("a dropped connection is an error, not a hang", fails(lambda: book.call("laptop", "capabilities")))
            wire.PORT = good

        # routing: which lines are for another device
        router = remote.Router(book)
        for line in ("open spotify", "what's on my computer", "lock my computer", "read my email"):
            check(f"left to this PC: {line}", router.plan(line) is None)
        for line in ("open spotify on the laptop", "press enter on the laptop", "lock the laptop", "list files on the laptop",
                     "read notes on the laptop", "show me the screen on the laptop"):
            check(f"routed: {line}", router.plan(line) is not None)
        check("an unknown device is asked about", "don't have" in router.plan("open spotify on the tablet")())
        check("pairing only from the console", "console" in router.plan("pair device at 10.0.0.2 code 1234 5678 as den")())


if __name__ == "__main__":
    main()
