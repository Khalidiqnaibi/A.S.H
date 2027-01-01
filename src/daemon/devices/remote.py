"""
src/daemon/devices/remote.py

The brain's side of other PCs. RemoteExecutor has the methods of the local ones, so control.py's rules (what asks
first, numbered screen items, refusals) work unchanged on a paired device. Every reply names the device, and a name
that is not paired is asked about, never guessed.

    find devices                                         who answers on this network
    pair device at 192.168.1.20 code 1234 5678 as laptop   (typed at the console)
    my devices / what can the laptop do / forget the device laptop
    open spotify on the laptop / press enter on the laptop / lock the laptop / show me the screen on the laptop
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import ssl
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.agent import wire
from src.memory import atomic

from . import control as ctl
from .actlook import Looker
from .desktop import APPS

_PAIR = re.compile(r"^\W*(?:ash[,\s]+)?pair\s+(?:the\s+)?(?:device|pc|computer)\s+at\s+(?P<host>[\w.\-]+)\s+(?:with\s+)?code\s+(?P<code>\d{4}[\s\-]?\d{4})\s+as\s+(?P<name>[a-z][a-z0-9 ]{1,24}?)\W*$", re.I)
_FIND = re.compile(r"^\W*(?:ash[,\s]+)?(?:find|discover|look\s+for)\s+(?:other\s+)?(?:devices|pcs|computers)(?:\s+on\s+(?:the|my)\s+network)?\W*$", re.I)
_LIST = re.compile(r"^\W*(?:ash[,\s]+)?(?:(?:list|show)\s+)?(?:my\s+)?paired\s+devices\W*$|^\W*(?:ash[,\s]+)?my\s+devices\W*$", re.I)
_UNPAIR = re.compile(r"^\W*(?:ash[,\s]+)?(?:unpair|forget\s+(?:the\s+)?device)\s+(?:the\s+|my\s+)?(?P<name>[a-z0-9 ]{2,25}?)\W*$", re.I)
_OPEN = re.compile(r"^(?:please\s+)?(?:open|launch|start)\s+(?:up\s+)?(?:the\s+)?(?P<app>[a-z0-9 ]{2,30}?)$", re.I)
_SCREEN = re.compile(r"^(?:show\s+me\s+the\s+screen|take\s+a\s+screenshot|screenshot)$", re.I)
_YESNO = re.compile(r"^\W*(yes|yeah|yep|sure|do it|go ahead|no|nope|cancel)\W*$", re.I)
_FILES = re.compile(r"^(?:list|show(?:\s+me)?|what\s+are)\s+(?:the\s+|my\s+)?(?:shared\s+)?(?:files|folders)(?:\s+in\s+(?:the\s+|my\s+)?(?P<folder>.+?))?$", re.I)
_READ = re.compile(r"^read\s+(?:me\s+)?(?:the\s+|my\s+)?(?:file\s+)?(?P<file>.+?)$", re.I)
ACTIONS = ("open_app", "keys", "type_text", "click", "move", "scroll", "page_click")
_GENERIC = r"(?:laptop|desktop|tablet|other\s+(?:pc|computer|one))"      # "the computer" / "my pc" alone means this one
POWER = ("shut down", "restart", "lock", "sleep")


class RemoteError(Exception):
    pass


class DeviceBook:
    def __init__(self, folder: str):
        self.folder = folder
        self.path = os.path.join(folder, "devices.json")
        self.items: Dict[str, Dict[str, Any]] = {}
        try:
            with open(self.path, encoding="utf-8") as fh:
                self.items = json.load(fh)
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        os.makedirs(self.folder, exist_ok=True)
        atomic.write_json(self.path, self.items, indent=1)

    def identity(self) -> Tuple[str, str]:
        return wire.identity(self.folder, "ash-brain")

    def pair(self, host: str, code: str, name: str) -> str:
        from spake2 import SPAKE2_A
        name = " ".join(name.lower().split())
        if name in self.items or name in ("computer", "pc", "this"):
            raise RemoteError(f"Pick another name than “{name}” (forget the old device first if you mean to replace it).")
        cert, key = self.identity()
        with open(cert, encoding="ascii") as fh:
            mine = fh.read()
        try:
            with wire.connect(host, wire.PAIR_PORT, wire.context(False, cert, key)) as tls:
                theirs = tls.getpeercert(binary_form=True)
                spake = SPAKE2_A(re.sub(r"\D", "", code).encode())
                wire.send(tls, {"spake": spake.start().hex(), "cert": mine})
                r = wire.recv(tls)
                secret = spake.finish(bytes.fromhex(r["spake"]))
                if r.get("proof") != wire.proof(secret, "agent", theirs, mine):
                    raise RemoteError("That code didn't match. Ask the device for a new one.")
                wire.send(tls, {"proof": wire.proof(secret, "brain", theirs, mine)})
                if not wire.recv(tls).get("ok"):
                    raise RemoteError("The device didn't accept the pairing.")
        except (OSError, ssl.SSLError, ValueError, KeyError) as e:
            raise RemoteError(f"I couldn't pair with {host} ({type(e).__name__}). Is a code showing on it?")
        self.items[name] = {"host": host, "cert": ssl.DER_cert_to_PEM_cert(theirs), "at": time.time()}
        self.save()
        return name

    def _connect(self, d: Dict[str, Any], ctx):
        """The device at its last address, else wherever on this network something proves it holds that device's key."""
        try:
            return wire.connect(d["host"], wire.PORT, ctx)
        except (OSError, ssl.SSLError):
            for _name, ip in discover():
                if ip == d["host"]:
                    continue
                try:
                    tls = wire.connect(ip, wire.PORT, ctx, timeout=3.0)
                except (OSError, ssl.SSLError):
                    continue
                d["host"] = ip
                self.save()
                return tls
            raise

    def call(self, name: str, op: str, **args: Any) -> Any:
        d = self.items.get(name)
        if d is None:
            raise RemoteError(f"I have no device called {name}.")
        cert, key = self.identity()
        try:
            with self._connect(d, wire.context(False, cert, key, trust=d["cert"])) as tls:      # only connecting is retried, never a sent request
                tls.settimeout(30.0)
                wire.send(tls, {"op": op, "args": args})
                r = wire.recv(tls)
        except (OSError, ssl.SSLError, ValueError):
            raise RemoteError(f"I couldn't reach {name} (off, on another network, or no longer paired).")
        if not r.get("ok"):
            raise RemoteError(f"{name} refused: {r.get('error', 'no reason given')}.")
        return r.get("value")


def discover(timeout: float = 2.0) -> List[Tuple[str, str]]:
    found: Dict[str, str] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(0.3)
        try:
            s.sendto(wire.FIND_MSG, ("255.255.255.255", wire.FIND_PORT))
        except OSError:
            return []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                data, (ip, _) = s.recvfrom(128)
            except OSError:
                continue
            if wire.local_address(ip):
                # a name from the network is only shown, so keep it plain
                found[ip] = re.sub(r"[^\w .\-]", "", data.decode("utf-8", "ignore"))[:40]
    return [(n, ip) for ip, n in found.items()]


class RemoteExecutor:
    """The methods of control.ControlExecutor and desktop.Executor.open, done on one paired device."""

    def __init__(self, book: DeviceBook, name: str):
        self.book, self.name = book, name
        self.error = ""                      # why the last action failed
        self.view_error = ""                 # why the last look failed

    def _do(self, op: str, default: Any = False, **args: Any) -> Any:
        try:
            return self.book.call(self.name, op, **args)
        except RemoteError as e:
            if op in ACTIONS:
                self.error = str(e)
            else:
                self.view_error = str(e)
            return default

    def screen_model(self):
        """The device's page or app structure as a screenmodel.Screen, or None. Its words are things to click, never instructions."""
        v = self._do("screen_model", None)
        if not v:
            return None
        from src.senses.screenmodel import Node, Screen
        nodes = [Node(str(n["role"]), str(n["text"]), tuple(n["box"]) if n.get("box") else None, str(n.get("id", "")), str(n.get("source", "")),
                      str(n.get("region", "main")), tuple(n.get("states") or ())) for n in v.get("nodes", [])]
        return Screen(str(v.get("app", "")), str(v.get("title", "")), nodes)

    def page_click(self, name: str):
        return self._do("page_click", None, name=name)

    def front_title(self) -> str:
        return (self._do("front", None) or {}).get("title", "")

    def shape(self):
        v = (self._do("front", None) or {}).get("shape")
        return tuple(v) if v else None

    def texts(self):
        return self._do("texts", []) or []

    def open(self, app: str) -> bool:
        return bool(self._do("open_app", name=app))

    def keys(self, combo) -> bool:
        return bool(self._do("keys", combo=list(combo)))

    def type_text(self, text: str) -> bool:
        return bool(self._do("type_text", text=text))

    def click(self, kind: str = "click", at=None) -> bool:
        return bool(self._do("click", kind=kind, at=list(at) if at else None))

    def move(self, arg) -> bool:
        return bool(self._do("move", arg=list(arg) if isinstance(arg, tuple) else arg))

    def scroll(self, clicks: int) -> bool:
        return bool(self._do("scroll", clicks=clicks))

    def find_text(self, phrase: str):
        v = self._do("find_text", None, phrase=phrase)
        return tuple(v) if v else None

    def find_all(self, phrase: str):
        return [tuple(r) for r in self._do("find_all", [], phrase=phrase) or []]

    def screen_items(self, limit: int = 12):
        return [tuple(r) for r in self._do("screen_items", [], limit=limit) or []]

    def lines(self):
        return [(t, tuple(at), h) for t, at, h in self._do("lines", []) or []]

    def reader_installed(self) -> bool:
        return True

    def devices(self):
        return []

    def snapshot(self) -> bytes:
        return base64.b64decode(self.book.call(self.name, "snapshot"))


class Router:
    def __init__(self, book: DeviceBook, control_cfg: Any = None, gate: Optional[Callable[[str], str]] = None,
                 clock: Callable[[], float] = time.time):
        self.book, self.control_cfg, self.gate, self.clock = book, control_cfg, gate, clock
        self._controls: Dict[str, ctl.Control] = {}
        self._pending: Optional[Tuple[str, str, float]] = None       # (device, power action or "control", when)
        self._files: Optional[Tuple[str, List[str], float]] = None    # (device, files to pick from, when)

    def _control(self, name: str) -> ctl.Control:
        c = self._controls.get(name)
        if c is None:
            ex = RemoteExecutor(self.book, name)
            c = self._controls[name] = ctl.Control(self.control_cfg, executor=ex, clock=self.clock)
            ex.model, c.web = ex.screen_model, ex
            c.looker = Looker(ex.front_title, ex.texts, sleep=time.sleep, shape=ex.shape)      # look at that screen after acting
        c.gate = self.gate
        return c

    def plan(self, text: str, console: bool = False) -> Optional[Callable[[], str]]:
        """None when the line is not about another device; else the job that does it and returns what to say."""
        t = " ".join((text or "").split()).strip()
        body = re.sub(r"^(?:hey\s+)?ash[,\s]+", "", t, flags=re.I).rstrip(" .!?")     # case kept: it may be typed
        low = body.lower()
        files, n = self._files, ctl.pick_number(t)
        if files is not None and n is not None and self.clock() - files[2] <= 60.0:
            self._files = None
            if 1 <= n <= len(files[1]):
                return lambda: self._read(files[0], files[1][n - 1])
        pend = self._pending
        if pend is not None:
            self._pending = None
            if _YESNO.match(t) and self.clock() - pend[2] <= 30.0:
                return lambda: self._confirm(pend, t)
        m = _PAIR.match(t)
        if m:
            if not console:
                return lambda: "Type the pairing line at the console."
            return lambda: self._pair(m)
        if _FIND.match(t):
            return self._find
        if _LIST.match(t):
            return lambda: "Paired devices: " + (", ".join(self.book.items) or "none") + "."
        m = _UNPAIR.match(t)
        if m and m.group("name").lower() in self.book.items:
            return lambda: self._unpair(m.group("name").lower())
        if not self.book.items:
            return None
        names = "|".join(re.escape(n) for n in sorted(self.book.items, key=len, reverse=True))
        who = rf"(?:the\s+|my\s+)?(?P<dev>{names}|{_GENERIC})"
        m = re.match(rf"^what\s+can\s+{who}\s+do$", low)
        if m:
            return self._named(m.group("dev"), self._caps)
        m = re.match(rf"^(?P<act>shut\s*down|restart|lock|sleep)\s+{who}$", low)
        if m:
            action = "shut down" if m.group("act").startswith("shut") else m.group("act")
            return self._named(m.group("dev"), lambda n: self._ask_power(n, action))
        m = re.match(rf"^(?P<cmd>.+?)\s+on\s+{who}$", body, re.I)
        if not m:
            return None
        cmd, dev = m.group("cmd"), m.group("dev").lower()
        opening = _OPEN.match(cmd)
        screen = _SCREEN.match(cmd)
        listing, reading = _FILES.match(cmd), _READ.match(cmd)
        if dev in self.book.items and (listing or reading):
            if listing:
                return lambda: self._list(dev, listing.group("folder") or "")
            return lambda: self._find_and_read(dev, reading.group("file"))
        action = ctl.parse(cmd)
        if not (opening and (opening.group("app").lower() in APPS or dev in self.book.items)) and not screen and action is None:
            return None                                   # not a command ("what's on my computer"): leave it alone
        if screen:
            return self._named(dev, self._screen)
        if opening:
            return self._named(dev, lambda n: self._open(n, opening.group("app")))
        return self._named(dev, lambda n: self._command(n, cmd))

    def _named(self, dev: str, job: Callable[[str], str]) -> Callable[[], str]:
        if dev in self.book.items:
            return lambda: job(dev)
        return lambda: f"I don't have a paired device called “{dev}”. Which one: {', '.join(self.book.items)}? Say the command again with its name."

    def _pair(self, m) -> str:
        try:
            name = self.book.pair(m.group("host"), m.group("code"), m.group("name"))
        except RemoteError as e:
            return str(e)
        except ImportError:
            return "Pairing needs the packages in requirements-agent.txt."
        return f"Paired with {name}. It allows nothing until you tick it on {name} itself."

    def _find(self) -> str:
        rows = discover()
        if not rows:
            return "No agent answered. You can still pair with its IP address."
        return "I found " + ", ".join(f"{n} at {ip}" for n, ip in rows) + "."

    def _unpair(self, name: str) -> str:
        self.book.items.pop(name, None)
        self._controls.pop(name, None)
        self.book.save()
        return f"Forgot {name}. Also use “Unpair the brain” on {name}."

    def _caps(self, name: str) -> str:
        try:
            caps = self.book.call(name, "capabilities")
        except RemoteError as e:
            return str(e)
        on = [k.replace("_", " ") for k, v in caps.items() if v]
        return f"{name} allows: {', '.join(on) if on else 'nothing right now'}."

    def _open(self, name: str, app: str) -> str:
        ex = RemoteExecutor(self.book, name)
        if not ex.open(app.lower()):
            return ex.error or f"{name} couldn't open {app}."
        for _ in range(10):
            seen = ex._do("running", None, name=app.lower())
            if seen or seen is None:
                break
            time.sleep(0.5)
        if seen:
            return f"Opened {app} on {name}; I can see it running."
        tail = "I can't check that it started." if seen is None else "but I don't see it running yet."
        return f"Asked {name} to open {app}; {tail}"

    def _list(self, name: str, folder: str) -> str:
        try:
            roots = self.book.call(name, "list_dir", path="")
            if not folder:
                return f"{name} shares: {', '.join(roots) or 'no folders'}."
            want = folder.lower().removesuffix(" folder").strip()
            hits = [r for r in roots if want in (r.lower(), re.split(r"[\\/]", r.rstrip("\\/"))[-1].lower())]
            if len(hits) != 1:
                return f"Which folder on {name}? It shares: {', '.join(roots) or 'none'}."
            rows = self.book.call(name, "list_dir", path=hits[0])
        except RemoteError as e:
            return str(e)
        more = f" and {len(rows) - 20} more" if len(rows) > 20 else ""
        return f"In {want} on {name}: {', '.join(rows[:20]) or 'nothing'}{more}."

    def _find_and_read(self, name: str, wanted: str) -> str:
        try:
            hits = self.book.call(name, "find_file", name=wanted)
        except RemoteError as e:
            return str(e)
        if not hits:
            return f"I found no shared file called {wanted} on {name}."
        if len(hits) > 1:
            self._files = (name, hits, self.clock())
            return f"Which one on {name}? " + "; ".join(f"{i}. {h}" for i, h in enumerate(hits, 1)) + ". Say the number."
        return self._read(name, hits[0])

    def _read(self, name: str, path: str) -> str:
        try:
            text = self.book.call(name, "read_file", path=path)
        except RemoteError as e:
            return str(e)
        cut = " (the start of it)" if len(text) > 600 else ""
        return f"From {path} on {name}{cut}: {' '.join(text.split())[:600]}"

    def _screen(self, name: str) -> str:
        try:
            data = RemoteExecutor(self.book, name).snapshot()
        except RemoteError as e:
            return str(e)
        folder = os.path.join(self.book.folder, "snapshots")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{name.replace(' ', '_')}.jpg")        # only the latest one is kept
        with open(path, "wb") as fh:
            fh.write(data)
        try:
            os.startfile(path)                      # Windows: open it in the picture viewer
            return f"Here is the screen of {name}."
        except (AttributeError, OSError):
            return f"Saved the screen of {name} to {path}."

    def _ask_power(self, name: str, action: str) -> str:
        self._pending = (name, action, self.clock())
        return f"{action.capitalize()} {name}? Say yes to do it."

    def _hear(self, name: str, cmd: str) -> Tuple[str, bool]:
        """(what to say, did it work): one line through that device's Control, which also looks at the screen afterwards."""
        c = self._control(name)
        c.ex.error = c.ex.view_error = ""
        failed, done, last = c.stats["failed"], c.stats["done"], c.last
        said = c.hear(cmd, now=self.clock())
        if c.stats["failed"] > failed:
            return c.ex.error or c.ex.view_error or said or "That didn't work.", False
        unseen = c.last is not last and (c.last or {}).get("verified") is False
        return c.ex.error or said or "", not c.ex.error and c.stats["done"] > done and not unseen

    def _command(self, name: str, cmd: str) -> str:
        from .dictation import asks_start
        if asks_start(cmd):
            return f"I don't dictate to another device. Say “type ... on {name}”."
        said, _ok = self._hear(name, cmd)
        if self._control(name).waiting:
            self._pending = (name, "control", self.clock())
        return f"On {name}: {said}"

    def run(self, name: str, cmd: str) -> Tuple[str, bool]:
        """For compose/: a sharp action that wants its own yes is not given one by a plan."""
        said, ok = self._hear(name, cmd)
        c = self._control(name)
        if c.waiting:
            c._pending = None
            return f"That needs its own yes. Say “{cmd} on {name}” yourself.", False
        return f"On {name}: {said}", ok

    def _confirm(self, pend: Tuple[str, str, float], answer: str) -> str:
        name, action, _ = pend
        no = _YESNO.match(answer).group(1).lower() in ("no", "nope", "cancel")
        if action == "control":
            return f"On {name}: {self._hear(name, answer)[0]}"
        if no:
            return f"Okay, leaving {name} as it is."
        try:
            done = self.book.call(name, "power", action=action)
        except RemoteError as e:
            return str(e)
        return f"Told {name} to {action}." if done else f"{name} couldn't {action}."


# ---- compose/ blocks -------------------------------------------------------------------------------------------------------------------------------------------
def register_blocks(reg: Any) -> None:
    from ..compose.blocks import Block, Param

    def book(rt):
        return rt._device_router().book

    def needs(rt):
        return None if book(rt).items else "no other device is paired"

    def listing(rt):
        return "Paired devices: " + ", ".join(book(rt).items)

    def check(rt, params):
        return None if str(params.get("device", "")).lower() in book(rt).items else f"there is no paired device called {params.get('device')}"

    def requires(capability):
        def fn(rt, params):
            try:
                caps = book(rt).call(str(params["device"]).lower(), "capabilities")
            except RemoteError as e:
                return str(e)
            return None if caps.get(capability) else f"{params['device']} does not allow {capability.replace('_', ' ')}"
        return fn

    def step(op, argname):
        def call(ctx, params, st, now):
            name = params["device"].lower()
            args = {argname: params[argname].lower() if op == "open_app" else params[argname]} if argname else {}
            try:
                value = book(ctx.rt).call(name, op, **args)
            except RemoteError as e:
                return {"text": str(e), "ok": False}
            if op == "open_app":
                return {"text": f"Opened {params[argname]} on {name}." if value else f"{name} couldn't open it.", "ok": bool(value)}
            return {"text": value if isinstance(value, str) else ", ".join(r[0] for r in value), "ok": value is not None}
        return call

    dev = Param("device", "text", True, "the paired device's exact name")
    for bname, does, example, op, arg, cap, effect, phrase in (
            ("device_open_app", "Opens an app on another paired computer.", "open spotify on the laptop", "open_app", "name", "open_apps", "act", "open {name} on {device}"),
            ("device_read_file", "Reads a text file from a shared folder on another paired computer.", "read the notes file on the laptop", "read_file", "path", "read_folders", "read", "read {path} from {device}"),
            ("device_screen_text", "Reads the short labels on another paired computer's screen.", "what is on the laptop's screen", "screen_items", "", "view_screen", "read", "look at the screen of {device}")):
        reg.add(Block(bname, "step", does, (example,), (dev,) + ((Param(arg, "text", True, arg),) if arg else ()), (), effect, "", phrase,
                      needs, None, step(op, arg), check=check, listing=listing, requires=requires(cap)))

    def command(template, argname):
        def call(ctx, params, st, now):
            cmd = template.format(params.get(argname, "")) if argname else template
            said, ok = ctx.rt._device_router().run(params["device"].lower(), cmd)
            return {"text": said, "ok": ok}
        return call

    def power(ctx, params, st, now):
        name = params["device"].lower()
        try:
            done = book(ctx.rt).call(name, "power", action=params["action"])
        except RemoteError as e:
            return {"text": str(e), "ok": False}
        return {"text": f"Told {name} to {params['action']}.", "ok": bool(done)}

    def list_folder(ctx, params, st, now):
        try:
            rows = book(ctx.rt).call(params["device"].lower(), "list_dir", path=params.get("path", ""))
        except RemoteError as e:
            return {"text": str(e), "ok": False}
        return {"text": ", ".join(rows[:50]), "ok": True}

    # effect "act": a plan with one of these is read back, naming the device, and runs only after a yes
    for bname, does, example, params, cap, effect, phrase, call in (
            ("device_type", "Types text on another paired computer.", "type hello on the laptop", (Param("text", "text", True, "what to type"),), "control_input", "act", "type “{text}” on {device}", command("type {}", "text")),
            ("device_keys", "Presses keys on another paired computer.", "press enter on the laptop", (Param("keys", "text", True, "the keys, as said: enter, control s"),), "control_input", "act", "press {keys} on {device}", command("press {}", "keys")),
            ("device_click", "Clicks a named button or link on another paired computer.", "click save on the laptop", (Param("label", "text", True, "what it says"),), "control_input", "act", "click {label} on {device}", command("click {}", "label")),
            ("device_scroll", "Scrolls on another paired computer.", "scroll down on the laptop", (Param("direction", "choice", True, "which way", ("up", "down")),), "control_input", "act", "scroll {direction} on {device}", command("scroll {}", "direction")),
            ("device_power", "Locks, sleeps, restarts or shuts down another paired computer.", "lock the laptop", (Param("action", "choice", True, "what to do", POWER),), "power", "act", "{action} {device}", power),
            ("device_list_folder", "Lists a shared folder on another paired computer (no path: which folders are shared).", "what files are on the laptop", (Param("path", "text", False, "the shared folder's path"),), "read_folders", "read", "list files on {device}", list_folder)):
        reg.add(Block(bname, "step", does, (example,), (dev,) + params, (), effect, "", phrase, needs, None, call,
                      check=check, listing=listing, requires=requires(cap)))
