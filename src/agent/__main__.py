"""
python -m src.agent -- the agent with its tray icon. Permissions can only be changed in its own window, and while
that window is open every remote operation is refused, so remote clicks cannot tick the boxes.
"""

from __future__ import annotations

import logging
import os
import queue
import tkinter as tk
from tkinter import messagebox, scrolledtext

import sys

import pystray
from PIL import Image, ImageDraw

from . import slim

slim.install()

from .core import Agent          # noqa: E402
from .server import Server       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_KEY, RUN_NAME = r"Software\Microsoft\Windows\CurrentVersion\Run", "ASH agent"


def autostart(on=None) -> bool:
    """Start when this user signs in (Windows Run key). With on=None, only says whether it is set."""
    if not sys.platform.startswith("win"):
        return False
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
        if on is True:
            python = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
            winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, f'"{python}" "{os.path.join(ROOT, "agent_start.pyw")}"')
        elif on is False:
            try:
                winreg.DeleteValue(key, RUN_NAME)
            except OSError:
                pass
        try:
            winreg.QueryValueEx(key, RUN_NAME)
            return True
        except OSError:
            return False


def browser_pages(folder: str):
    """The page's structure from the ash-tabs extension, if someone installs it on this PC. Kept in memory only."""
    try:
        from src.daemon.devices.pagekind import Classifier
        from src.daemon.privacy import PrivacyPolicy
        from src.senses.browsertabs import BrowserTabSensor, load_or_create_token, write_extension_config
        token = load_or_create_token(os.path.join(folder, "browser_token.txt"))
        tabs = BrowserTabSensor(classifier=Classifier(os.path.join(folder, "pagekind.json")), port=47831, token=token,
                                scrub=PrivacyPolicy().scrub, listen=True)
        tabs.page_text = True
        if not tabs.start_listener():
            return None
        write_extension_config(os.path.join(ROOT, "extension", "ash-tabs"), tabs.port, token, True)
        return tabs
    except Exception:
        logging.getLogger("ash.agent").warning("browser pages are not available", exc_info=True)
        return None

LABELS = (("view_screen", "View screen"), ("control_input", "Control mouse and keyboard (this allows anything you could do yourself)"),
          ("open_apps", "Open apps"), ("power", "Power actions"))


def icon_image(stopped: bool):
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((6, 6, 58, 58), fill=(200, 50, 50) if stopped else (40, 170, 90))
    return img


def main() -> None:
    folder = os.path.join(os.path.expanduser("~"), ".ash-agent")
    os.makedirs(folder, exist_ok=True)
    logging.basicConfig(filename=os.path.join(folder, "agent.log"), level=logging.INFO)
    agent = Agent(folder, tabs=browser_pages(folder))
    if "--autostart" in sys.argv:
        autostart(True)
    server = Server(agent)
    server.start()
    jobs: "queue.Queue" = queue.Queue()
    root = tk.Tk()
    root.withdraw()

    def refresh():
        icon.icon = icon_image(agent.perms()["stopped"])

    def permissions():
        if agent.locked:
            return
        agent.locked = True
        w = tk.Toplevel(root)
        w.title("ASH agent: permissions")
        p = agent.perms()
        boxes = {}
        for key, label in LABELS:
            boxes[key] = tk.BooleanVar(value=bool(p[key]))
            tk.Checkbutton(w, text=label, variable=boxes[key]).pack(anchor="w", padx=12)
        tk.Label(w, text="Folders it may read, one per line:").pack(anchor="w", padx=12)
        folders = tk.Text(w, height=5, width=60)
        folders.insert("1.0", "\n".join(p["read_folders"]))
        folders.pack(padx=12)
        stopped = tk.BooleanVar(value=bool(p["stopped"]))
        tk.Checkbutton(w, text="Stopped (refuse everything)", variable=stopped).pack(anchor="w", padx=12)

        def close(save: bool):
            if save:
                agent.save_perms(stopped=stopped.get(), read_folders=[x.strip() for x in folders.get("1.0", "end").splitlines() if x.strip()],
                                 **{k: v.get() for k, v in boxes.items()})
                agent.log("permissions", "changed on this device", "saved")
            agent.locked = False
            w.destroy()
            refresh()

        tk.Button(w, text="Unpair the brain", command=server.unpair).pack(side="left", padx=12, pady=10)
        tk.Button(w, text="Save", command=lambda: close(True)).pack(side="right", padx=12, pady=10)
        tk.Button(w, text="Cancel", command=lambda: close(False)).pack(side="right", pady=10)
        w.protocol("WM_DELETE_WINDOW", lambda: close(False))

    def pair():
        # locked while the code is on screen, so a remote viewer cannot read it
        if agent.locked:
            return
        try:
            code = server.pair(lambda ok: jobs.put(lambda: finished(ok)))
        except (OSError, RuntimeError) as e:
            messagebox.showerror("ASH agent", f"Could not start pairing: {e}")
            return
        agent.locked = True
        w = tk.Toplevel(root)
        w.title("ASH agent: pairing code")
        tk.Label(w, text=f"{code[:4]} {code[4:]}", font=("Consolas", 32)).pack(padx=30, pady=16)
        tk.Label(w, text="Enter this on your main PC within 5 minutes. It works once.").pack(padx=12, pady=8)
        w.protocol("WM_DELETE_WINDOW", w.iconify)

        def finished(ok: bool):
            agent.locked = False
            w.destroy()
            messagebox.showinfo("ASH agent", "Paired. Now choose what it may do in Permissions." if ok else "Not paired. Try again for a new code.")

    def activity():
        w = tk.Toplevel(root)
        w.title("ASH agent: activity")
        t = scrolledtext.ScrolledText(w, width=110, height=30)
        t.pack(fill="both", expand=True)
        try:
            with open(agent.log_path, encoding="utf-8") as fh:
                t.insert("1.0", "".join(fh.readlines()[-300:]))
        except OSError:
            t.insert("1.0", "Nothing yet.")

    def stop(*_):
        agent.stop()                      # at once, from the tray thread
        jobs.put(refresh)

    def item(label, fn):
        return pystray.MenuItem(label, lambda *_: jobs.put(fn))

    icon = pystray.Icon("ash-agent", icon_image(agent.perms()["stopped"]), "ASH agent", menu=pystray.Menu(
        pystray.MenuItem("STOP remote access", stop), item("Permissions…", permissions), item("Pair with a brain…", pair),
        item("Activity log", activity),
        pystray.MenuItem("Start when I sign in", lambda *_: autostart(not autostart()), checked=lambda _i: autostart()),
        item("Quit", root.quit)))
    icon.run_detached()

    def poll():
        while not jobs.empty():
            jobs.get()()
        root.after(200, poll)

    poll()
    root.mainloop()
    icon.stop()


if __name__ == "__main__":
    main()
