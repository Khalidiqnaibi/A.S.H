"""Refused and revoked permissions on the agent. Run from the repo root: python -m tests.tst_agent"""
import tempfile

from src.agent.core import Agent


class Fake:
    def __init__(self):
        self.did = []

    def __getattr__(self, name):
        return lambda *a: self.did.append(name) or True


def check(label, ok):
    print(("ok   " if ok else "FAIL ") + label)
    assert ok, label


def main():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake()
        a = Agent(d, control=fake, opener=fake, run=lambda *x: fake.did.append("power"))
        cases = [("open_app", {"name": "spotify"}, "open_apps"), ("keys", {"combo": ["enter"]}, "control_input"),
                 ("type_text", {"text": "secret words"}, "control_input"), ("click", {}, "control_input"),
                 ("screen_items", {}, "view_screen"), ("snapshot", {}, "view_screen"), ("power", {"action": "lock"}, "power"),
                 ("list_dir", {"path": d}, "read_folders")]
        for op, args, _ in cases:
            check(f"{op} is refused by default", not a.handle({"op": op, "args": args})["ok"])
        check("nothing was done", not fake.did)
        a.save_perms(open_apps=True)
        check("allowed once ticked", a.handle({"op": "open_app", "args": {"name": "spotify"}})["ok"])
        check("an unknown app is refused", not a.handle({"op": "open_app", "args": {"name": "calc & del x"}})["ok"])
        a.save_perms(open_apps=False)
        check("revoked at once", not a.handle({"op": "open_app", "args": {"name": "spotify"}})["ok"])
        a.save_perms(control_input=True)
        check("the Windows key needs open apps", not a.handle({"op": "keys", "args": {"combo": ["win", "r"]}})["ok"])
        a.locked = True
        check("refused while permissions are open", not a.handle({"op": "click", "args": {}})["ok"])
        a.locked = False
        a.stop()
        check("the stop button refuses everything", not a.handle({"op": "click", "args": {}})["ok"])
        a.save_perms(stopped=False, read_folders=[d])
        check("outside the shared folder is refused", not a.handle({"op": "read_file", "args": {"path": d + "/../x"}})["ok"])
        a.handle({"op": "type_text", "args": {"text": "secret words"}})
        with open(a.log_path, encoding="utf-8") as fh:
            check("typed text is not logged", "secret words" not in fh.read())


if __name__ == "__main__":
    main()
