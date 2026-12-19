"""
tst_themes.py -- themes as data: what loads, what is refused, what reaches the pages.

A theme is a file someone else may have written, and its values end up inside a
<style> block on a page that can type for ASH. So most of what is worth testing
is the refusals: nothing that can end a declaration, load a URL or break out of
the page gets through, a bad theme is skipped without hurting the others, and
the console is never left without a theme.
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ui import ConsoleServer, UIBus  # noqa: E402
from src.ui.themes import BUILTIN_ORDER, TOKENS, Registry, parse_manifest  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def write_theme(root, kind, slug, manifest):
    folder = os.path.join(root, kind, slug)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "theme.json"), "w", encoding="utf-8") as f:
        if isinstance(manifest, str):
            f.write(manifest)
        else:
            json.dump(manifest, f)


def fresh_root():
    """A themes folder holding a copy of the shipped built-ins."""
    root = tempfile.mkdtemp()
    shutil.copytree(os.path.join(ROOT, "themes", "builtin"), os.path.join(root, "builtin"))
    return root


# ----------------------------------------------------------------------
print("\nT1  The four that ship")
reg = Registry()
check("all four load, in picker order", reg.names()[:4] == list(BUILTIN_ORDER), str(reg.names()))
check("nothing about them is wrong", reg.problems == [], str(reg.problems))
check("every theme ends up with every token",
      all(all(t in reg.get(s).tokens for t in TOKENS) for s in reg.names()))
check("paper is light, nebula is dark", reg.get("paper").scheme == "light" and reg.get("nebula").scheme == "dark")
check("blossom always blushes; paper does not glow",
      reg.get("blossom").tokens["face-blush"] == "always" and reg.get("paper").tokens["face-glow"] == "0")
check("they are marked built-in", all(reg.get(s).builtin for s in BUILTIN_ORDER))

css = reg.css()
check("nebula is also the page default", ':root, [data-theme="nebula"] {' in css)
check("every theme has its block", all(f'[data-theme="{s}"] {{' in css for s in BUILTIN_ORDER))
check("the colour scheme rule is written with the element so it wins", 'html[data-theme="paper"] { color-scheme: light; }' in css)
check("the console asks for no colour schemes", "color-scheme" not in reg.css(color_scheme=False))

# ----------------------------------------------------------------------
print("\nT2  Refused values")
BAD = [
    ("a url in a colour", {"name": "x", "tokens": {"eye": "url(http://evil.example/x)"}}),
    ("a declaration that ends early", {"name": "x", "tokens": {"stage": "linear-gradient(red, blue); } body { display:none"}}),
    ("a url in a gradient", {"name": "x", "tokens": {"stage": "url(data:image/png;base64,AAAA)"}}),
    ("a font that breaks out", {"name": "x", "tokens": {"font": '"a"; } x {'}}),
    ("an unknown token", {"name": "x", "tokens": {"nope": "#fff"}}),
    ("a newer schema", {"name": "x", "schema": 99}),
    ("a parent that is a path", {"name": "x", "extends": "../etc"}),
    ("markup in the name", {"name": "<b>x</b>"}),
    ("a script in the glyph", {"name": "x", "background": {"type": "drift", "glyph": "<script>", "count": 5}}),
    ("braces in the glyph", {"name": "x", "background": {"type": "drift", "glyph": "{{", "count": 3}}),
    ("too many glyphs", {"name": "x", "background": {"type": "drift", "glyph": "a", "count": 500}}),
    ("an unknown decoration", {"name": "x", "decor": "evil"}),
    ("an unknown key", {"name": "x", "bogus": 1}),
    ("no name", {"tokens": {"eye": "#fff"}}),
    ("not an object", []),
]
for label, manifest in BAD:
    clean, problems = parse_manifest(manifest)
    check(f"refused: {label}", clean is None and len(problems) >= 1, str(problems))

clean, problems = parse_manifest({
    "name": "Ok One", "tokens": {"eye": "rgba(1, 2, 3, .5)", "font": '"Foo Bar", monospace',
                                 "glow": "0 0 8px rgba(0, 0, 0, .2)", "--accent": "#ff7a00",
                                 "face-glow": 12, "radius": "10px"}})
check("a good one is accepted", clean is not None and not problems, str(problems))
check("a token may be written with or without its dashes", clean and clean["tokens"]["accent"] == "#ff7a00")
check("a number is written back plainly", clean and clean["tokens"]["face-glow"] == "12")
check("a font list is rebuilt from its parts", clean and clean["tokens"]["font"] == '"Foo Bar", monospace')

# ----------------------------------------------------------------------
print("\nT3  A theme someone made")
root = fresh_root()
write_theme(root, "user", "pup", {
    "name": "Robo Pup", "blurb": "warm orange",
    "tokens": {"eye": "#ffb347", "--accent": "#ff7a00"},
    "background": {"type": "drift", "glyph": "*", "count": 5, "speed": 0.4}})
reg = Registry(root)
check("it loads beside the built-ins", reg.has("pup") and reg.problems == [], str(reg.problems))
pup = reg.get("pup")
check("what it sets is its own", pup.tokens["eye"] == "#ffb347" and pup.tokens["accent"] == "#ff7a00")
check("the rest comes from nebula", pup.tokens["bg"] == reg.get("nebula").tokens["bg"] and pup.decor == "nebula")
check("it is not built-in", not pup.builtin)
check("it is listed after the built-ins", reg.names() == list(BUILTIN_ORDER) + ["pup"], str(reg.names()))
check("the picker data carries its background",
      reg.meta()["pup"]["background"] == {"type": "drift", "glyph": "*", "count": 5, "speed": 0.4})
check("its swatch is made from its own colours", "#ff7a00" in pup.swatch and "#060912" in pup.swatch)
check("it has CSS", '[data-theme="pup"] {' in reg.css())

# ----------------------------------------------------------------------
print("\nT4  Themes that cannot load")
bad_root = fresh_root()
write_theme(bad_root, "user", "loop-a", {"name": "A", "extends": "loop-b"})
write_theme(bad_root, "user", "loop-b", {"name": "B", "extends": "loop-a"})
write_theme(bad_root, "user", "orphan", {"name": "Orphan", "extends": "ghost"})
write_theme(bad_root, "user", "nebula", {"name": "Fake", "tokens": {"eye": "#ff0000"}})
write_theme(bad_root, "user", "Bad Name", {"name": "Bad"})
write_theme(bad_root, "user", "huge", '{"name": "x", "blurb": "' + "a" * 20000 + '"}')
write_theme(bad_root, "user", "bare", {"name": "Bare", "extends": None, "tokens": {"eye": "#fff"}})
write_theme(bad_root, "user", "broken", "{not json")
reg = Registry(bad_root)
check("none of them got in", reg.names() == list(BUILTIN_ORDER), str(reg.names()))
check("each one is reported", len(reg.problems) >= 8, str(reg.problems))
check("a loop is named", any("loop" in p for p in reg.problems))
check("a missing parent is named", any("not installed" in p for p in reg.problems))
check("a built-in name cannot be taken", any("built-in" in p for p in reg.problems))
check("an oversized file is refused", any("larger than" in p for p in reg.problems))
check("a theme that extends nothing must be complete", any("missing" in p for p in reg.problems))
check("the real nebula is untouched", reg.get("nebula").tokens["eye"] == "#3ef0ff" and reg.get("nebula").builtin)

# ----------------------------------------------------------------------
print("\nT5  Never without a theme")
empty = tempfile.mkdtemp()
fb = Registry(empty)
check("with no theme files at all, nebula still exists", fb.has("nebula") and fb.names() == ["nebula"])
check("and the problem is reported", any("fallback" in p for p in fb.problems))
check("and the CSS is not empty", '[data-theme="nebula"]' in fb.css() and "--eye" in fb.css())
check("an unknown name falls back to nebula", fb.get("whatever").slug == "nebula")

# ----------------------------------------------------------------------
print("\nT6  What the pages get")
srv = ConsoleServer(UIBus(), port=0, theme="pup", themes_dir=root)
check("a user theme can be the current one", srv.theme == "pup")
page = srv.page().decode("utf-8")
check("no placeholder is left in the console",
      all(p not in page for p in ("{{TOKEN}}", "{{THEME}}", "{{DECOR}}", "{{THEME_META}}", "/*{{THEMES}}*/")))
check("the theme and its decoration are set before the first paint",
      'data-theme="pup"' in page and 'data-decor="nebula"' in page)
check("its CSS is in the page", '[data-theme="pup"] {' in page)
check("the picker list is in the page", '"pup":{' in page and '"label":"Robo Pup"' in page)
hud = srv.hud().decode("utf-8")
check("the HUD gets the same themes, with their colour scheme", 'html[data-theme="pup"] { color-scheme: dark; }' in hud)
check("an installed theme can be chosen", srv.set_theme("blossom") and srv.theme == "blossom")
check("one that is not installed cannot", not srv.set_theme("ghost") and srv.theme == "blossom")
check("state lists what is installed", srv.state()["themes"] == list(BUILTIN_ORDER) + ["pup"], str(srv.state()["themes"]))
check("an unknown starting theme becomes nebula", ConsoleServer(UIBus(), port=0, theme="ghost", themes_dir=root).theme == "nebula")

for d in (root, bad_root, empty):
    shutil.rmtree(d, ignore_errors=True)

print("\nFAILED:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
