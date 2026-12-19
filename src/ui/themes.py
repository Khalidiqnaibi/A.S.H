"""
src/ui/themes.py

Themes for the console, the HUD and the other pages. A theme is DATA, never code:

    themes/builtin/<slug>/theme.json     the four that ship
    themes/user/<slug>/theme.json        yours; a folder is all it takes

Same idea as the face's animation files (src/face/model.py): one versioned
schema, partial files that inherit, and a loader that refuses what it does not
understand instead of guessing. A theme says only what it changes:

    {
      "schema": 1,
      "name": "Robo Pup",
      "blurb": "warm orange, paws in the air",
      "extends": "nebula",                      # default; null = start from nothing
      "scheme": "dark",                         # dark | light (form controls, scrollbars)
      "decor": "none",                          # none | nebula | blossom (the console's extras)
      "background": {"type": "drift", "glyph": "🐾", "count": 12, "speed": 0.4},
      "tokens": {"eye": "#ffb347", "accent": "#ff7a00", "radius": "10px"}
    }

`background` is one of "none", "nebula", "blossom", "forest", or a drift spec:
a short glyph that falls slowly down the page.

Why it is strict
----------------
Token values are written into a <style> block on a page that can type for ASH.
So a value is never passed through: each token has its own validator (a colour,
a gradient, a font list, a length, a number) built from a small allow-list of
characters and CSS functions. No url(), no var(), no quotes except around a font
name, no ; { } : @ < > \\ or comment, so a value cannot end its declaration or
load anything. Names, blurbs and glyphs are checked the same way, a manifest is
capped at 16 KB, and a theme folder must be a plain slug.

A theme that cannot load is skipped and listed in `Registry.problems`; it never
takes the others down. If even `nebula` is missing the registry installs a small
built-in copy, so the pages are never left unstyled.

    python -m src.ui.themes list
    python -m src.ui.themes validate path/to/theme.json
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ash.ui.themes")

SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 16 * 1024
MAX_USER_THEMES = 64
BUILTIN_ORDER = ("nebula", "blossom", "paper", "forest")
DEFAULT_BASE = "nebula"

SCHEMES = ("dark", "light")
DECORS = ("none", "nebula", "blossom")
BACKGROUNDS = ("none", "nebula", "blossom", "forest")

# A folder name. Not all digits: the page keeps themes in a JS object, and
# integer-like keys would be reordered.
_SLUG = re.compile(r"^(?!\d+$)[a-z0-9][a-z0-9_-]{0,31}$")
_NAME = re.compile(r"^\w[\w .'-]{0,23}$")
_BLURB = re.compile(r"^[\w .,'!?-]{0,60}$")
_GLYPH_BAD = re.compile(r"[<>&\"'\\{}\x00-\x1f\x7f]")


# ----------------------------------------------------------------------
# Token validators. Each returns the cleaned value, or None to refuse it.
# ----------------------------------------------------------------------
_HEX = re.compile(r"^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_FUNC_COLOR = re.compile(r"^(?:rgb|rgba|hsl|hsla)\(\s*[0-9.,%\s/-]{3,60}\)$")


def _color(v: Any) -> Optional[str]:
    s = str(v).strip()
    return s if (_HEX.match(s) or _FUNC_COLOR.match(s)) else None


_PAINT_CHARS = re.compile(r"^[A-Za-z0-9#%.,()\s/+-]{1,240}$")
_PAINT_FUNCS = {"rgb", "rgba", "hsl", "hsla", "radial-gradient", "linear-gradient"}


def _paint(v: Any) -> Optional[str]:
    """A gradient or a shadow: only colours, numbers and the functions above."""
    s = str(v).strip()
    if not _PAINT_CHARS.match(s) or s.count("(") != s.count(")"):
        return None
    for fn in re.findall(r"([A-Za-z-]+)\s*\(", s):
        if fn.lower() not in _PAINT_FUNCS:
            return None
    return s


_FAMILY_QUOTED = re.compile(r'^"([A-Za-z0-9 _.-]{1,40})"$')
_FAMILY_BARE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")


def _font(v: Any) -> Optional[str]:
    """A font list rebuilt from its parts: quoted names, or bare generic names."""
    parts = [p.strip() for p in str(v).split(",")]
    if not 1 <= len(parts) <= 8:
        return None
    out = []
    for p in parts:
        m = _FAMILY_QUOTED.match(p)
        if m:
            out.append('"%s"' % m.group(1))
        elif _FAMILY_BARE.match(p):
            out.append(p)
        else:
            return None
    return ", ".join(out)


_LENGTH = re.compile(r"^(\d{1,2}(?:\.\d{1,2})?)px$")


def _length(v: Any) -> Optional[str]:
    m = _LENGTH.match(str(v).strip())
    if not m or float(m.group(1)) > 40:
        return None
    return m.group(0)


def _glow(v: Any) -> Optional[str]:
    """How far the eyes glow, in pixels (0 = flat)."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not 0 <= f <= 40:
        return None
    return format(f, "g")


def _blush(v: Any) -> Optional[str]:
    return v if v in ("always", "mood") else None


COLOR_TOKENS = ("bg", "bg2", "panel", "panel-solid", "line", "text", "muted", "accent", "accent2",
                "ok", "warn", "bad", "user-bg", "user-line", "ash-bg", "ash-line",
                "eye", "eye-glow", "blush", "fx", "fx2")

# In the order they are written into the CSS.
TOKENS = COLOR_TOKENS + ("stage", "font", "radius", "bubble-radius", "glow", "face-glow", "face-blush")

_CHECK = {t: _color for t in COLOR_TOKENS}
_CHECK.update({"stage": _paint, "glow": _paint, "font": _font,
               "radius": _length, "bubble-radius": _length,
               "face-glow": _glow, "face-blush": _blush})


def _background(v: Any) -> Optional[Any]:
    if isinstance(v, str):
        return v if v in BACKGROUNDS else None
    if not isinstance(v, dict) or v.get("type") != "drift" or set(v) - {"type", "glyph", "count", "speed"}:
        return None
    glyph, count, speed = v.get("glyph"), v.get("count", 12), v.get("speed", 0.5)
    if not isinstance(glyph, str) or not 1 <= len(glyph) <= 8 or _GLYPH_BAD.search(glyph):
        return None
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 40:
        return None
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.1 <= speed <= 2:
        return None
    return {"type": "drift", "glyph": glyph, "count": count, "speed": float(speed)}


# ----------------------------------------------------------------------
# One manifest
# ----------------------------------------------------------------------
_TOP_KEYS = {"schema", "name", "blurb", "extends", "scheme", "decor", "background", "tokens"}


def parse_manifest(data: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Check one theme.json. Returns (clean manifest, []) or (None, the problems).

    Everything a theme leaves out is None here and is filled in from its parent
    by the registry, which is what lets a theme be three lines long."""
    if not isinstance(data, dict):
        return None, ["the file is not a JSON object"]
    problems: List[str] = []

    for k in sorted(set(data) - _TOP_KEYS):
        problems.append(f"unknown key '{k}'")

    schema = data.get("schema", SCHEMA_VERSION)
    if isinstance(schema, bool) or not isinstance(schema, int):
        problems.append("'schema' must be a number")
    elif schema > SCHEMA_VERSION:
        problems.append(f"uses schema v{schema}; this build reads v{SCHEMA_VERSION}")

    name = data.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        problems.append("'name' is required: letters, digits, spaces, . ' - and at most 24 characters")
    blurb = data.get("blurb", "")
    if not isinstance(blurb, str) or not _BLURB.match(blurb):
        problems.append("'blurb' must be plain text of at most 60 characters")

    extends: Optional[str] = DEFAULT_BASE
    if "extends" in data:
        extends = data["extends"]
        if extends is not None and (not isinstance(extends, str) or not _SLUG.match(extends)):
            problems.append("'extends' must be null or the name of another theme")
            extends = DEFAULT_BASE

    scheme = data.get("scheme")
    if scheme is not None and scheme not in SCHEMES:
        problems.append("'scheme' must be 'dark' or 'light'")
    decor = data.get("decor")
    if decor is not None and decor not in DECORS:
        problems.append("'decor' must be one of: " + ", ".join(DECORS))
    background = None
    if data.get("background") is not None:
        background = _background(data["background"])
        if background is None:
            problems.append("'background' must be one of " + ", ".join(BACKGROUNDS)
                            + ", or {\"type\": \"drift\", \"glyph\": ..., \"count\": 1-40, \"speed\": 0.1-2}")

    tokens: Dict[str, str] = {}
    raw_tokens = data.get("tokens", {})
    if not isinstance(raw_tokens, dict):
        problems.append("'tokens' must be an object")
        raw_tokens = {}
    for key, value in raw_tokens.items():
        t = str(key)
        t = t[2:] if t.startswith("--") else t
        check = _CHECK.get(t)
        if check is None:
            problems.append(f"unknown token '{key}'")
            continue
        clean = check(value)
        if clean is None:
            problems.append(f"token '{t}' has a value that is not allowed")
        else:
            tokens[t] = clean

    if problems:
        return None, problems
    return {"name": name, "blurb": blurb, "extends": extends, "scheme": scheme, "decor": decor,
            "background": background, "tokens": tokens}, []


def _read(path: str) -> Tuple[Any, List[str]]:
    try:
        if os.path.getsize(path) > MAX_MANIFEST_BYTES:
            return None, [f"the file is larger than {MAX_MANIFEST_BYTES // 1024} KB"]
        with open(path, encoding="utf-8") as f:
            return json.load(f), []
    except (OSError, ValueError) as e:       # a bad JSON or bad UTF-8 is a ValueError
        return None, [f"cannot read it: {e}"]


# ----------------------------------------------------------------------
# A resolved theme, and the registry of them
# ----------------------------------------------------------------------
@dataclass
class Theme:
    slug: str
    label: str
    blurb: str
    scheme: str
    decor: str
    background: Any
    tokens: Dict[str, str]
    builtin: bool = False

    @property
    def swatch(self) -> str:
        """The little preview in the picker, from the theme's own colours."""
        t = self.tokens
        return f"linear-gradient(135deg,{t['bg']} 40%,{t['accent']} 41% 55%,{t['accent2']} 56%)"


def _resolve(slug: str, parsed: Dict[str, Dict[str, Any]], done: Dict[str, Theme],
             stack: Tuple[str, ...], builtin: set) -> Theme:
    if slug in done:
        return done[slug]
    if slug in stack:
        raise ValueError("extends loop: " + " -> ".join(stack + (slug,)))
    p = parsed[slug]
    parent = p["extends"]
    if parent is None:
        missing = [t for t in TOKENS if t not in p["tokens"]]
        if missing:
            raise ValueError("a theme that extends nothing must set every token; missing: " + ", ".join(missing))
        base = {"scheme": "dark", "decor": "none", "background": "none", "tokens": {}}
    else:
        if parent not in parsed:
            raise ValueError(f"extends '{parent}', which is not installed")
        b = _resolve(parent, parsed, done, stack + (slug,), builtin)
        base = {"scheme": b.scheme, "decor": b.decor, "background": b.background, "tokens": b.tokens}
    merged = {**base["tokens"], **p["tokens"]}
    theme = Theme(
        slug=slug, label=p["name"], blurb=p["blurb"],
        scheme=p["scheme"] or base["scheme"], decor=p["decor"] or base["decor"],
        background=p["background"] if p["background"] is not None else base["background"],
        tokens={t: merged[t] for t in TOKENS if t in merged},
        builtin=slug in builtin,
    )
    done[slug] = theme
    return theme


# Only used when themes/builtin/nebula is missing or broken, so the pages are
# never left unstyled. The real one is themes/builtin/nebula/theme.json.
_EMERGENCY = {
    "name": "Nebula", "blurb": "built-in fallback", "extends": None, "scheme": "dark",
    "decor": "none", "background": "none",
    "tokens": {
        "bg": "#060912", "bg2": "#0b1222", "panel": "rgba(14, 22, 40, .72)", "panel-solid": "#0d1527",
        "line": "rgba(62, 240, 255, .18)", "text": "#d6f6ff", "muted": "#6f8aa6", "accent": "#3ef0ff",
        "accent2": "#ff4fd8", "ok": "#4dffa6", "warn": "#ffcf4d", "bad": "#ff5c7a",
        "user-bg": "rgba(255, 79, 216, .10)", "user-line": "rgba(255, 79, 216, .45)",
        "ash-bg": "rgba(62, 240, 255, .07)", "ash-line": "rgba(62, 240, 255, .35)",
        "eye": "#3ef0ff", "eye-glow": "rgba(62, 240, 255, .85)", "blush": "rgba(255, 79, 216, .55)",
        "fx": "#ff4fd8", "fx2": "#3ef0ff",
        "stage": "radial-gradient(120% 90% at 50% 40%, #0f2140 0%, #070b16 70%)",
        "font": "ui-monospace, monospace", "radius": "6px", "bubble-radius": "4px",
        "glow": "0 0 18px rgba(62, 240, 255, .25)", "face-glow": "18", "face-blush": "mood",
    },
}


def default_root() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "themes")


class Registry:
    """Every theme that loaded, in picker order, plus what went wrong with the rest."""

    def __init__(self, root: Optional[str] = None):
        self.root = root or default_root()
        self.themes: Dict[str, Theme] = {}
        self.problems: List[str] = []
        self.reload()

    def reload(self) -> None:
        parsed: Dict[str, Dict[str, Any]] = {}
        builtin: set = set()
        problems: List[str] = []

        for kind in ("builtin", "user"):
            folder = os.path.join(self.root, kind)
            if not os.path.isdir(folder):
                continue
            try:
                slugs = sorted(os.listdir(folder))
            except OSError as e:
                problems.append(f"{kind}: cannot list the folder: {e}")
                continue
            count = 0
            for slug in slugs:
                path = os.path.join(folder, slug, "theme.json")
                if not os.path.isfile(path):
                    continue
                where = f"{kind}/{slug}"
                if not _SLUG.match(slug):
                    problems.append(f"{where}: the folder name must be lowercase letters, digits, - or _")
                    continue
                if kind == "user":
                    if slug in builtin:
                        problems.append(f"{where}: that name belongs to a built-in theme; pick another")
                        continue
                    count += 1
                    if count > MAX_USER_THEMES:
                        problems.append(f"user: more than {MAX_USER_THEMES} themes; the rest are ignored")
                        break
                data, errs = _read(path)
                if not errs:
                    data, errs = parse_manifest(data)
                if errs:
                    problems.extend(f"{where}: {e}" for e in errs)
                    continue
                parsed[slug] = data
                if kind == "builtin":
                    builtin.add(slug)

        if DEFAULT_BASE not in parsed:
            problems.append(f"builtin/{DEFAULT_BASE}: missing or broken; using the built-in fallback")
            fallback, _ = parse_manifest(_EMERGENCY)
            parsed[DEFAULT_BASE] = fallback
            builtin.add(DEFAULT_BASE)

        done: Dict[str, Theme] = {}
        for slug in list(parsed):
            try:
                _resolve(slug, parsed, done, (), builtin)
            except ValueError as e:
                problems.append(f"{slug}: {e}")

        self.themes = done
        self.problems = problems
        for p in problems:
            logger.warning("theme: %s", p)

    # ------------------------------------------------------------------
    def names(self) -> List[str]:
        first = [s for s in BUILTIN_ORDER if s in self.themes]
        return first + sorted(s for s in self.themes if s not in first)

    def has(self, slug: Any) -> bool:
        return isinstance(slug, str) and slug in self.themes

    def get(self, slug: Any) -> Theme:
        return self.themes[slug] if self.has(slug) else self.themes[DEFAULT_BASE]

    def meta(self) -> Dict[str, Dict[str, Any]]:
        """What the page needs to draw the picker and set the extras, nothing else."""
        out: Dict[str, Dict[str, Any]] = {}
        for slug in self.names():
            t = self.themes[slug]
            out[slug] = {"label": t.label, "blurb": t.blurb, "sw": t.swatch, "decor": t.decor,
                         "background": t.background, "builtin": t.builtin}
        return out

    def css(self, color_scheme: bool = True) -> str:
        """Every theme's tokens as CSS. nebula is also the page default (:root).

        `color_scheme` adds an html[data-theme] rule per theme; it is written
        with the extra element so it beats the pages' own `:root { color-scheme }`."""
        out: List[str] = []
        for slug in self.names():
            t = self.themes[slug]
            sel = f'[data-theme="{slug}"]'
            if slug == DEFAULT_BASE:
                sel = f":root, {sel}"
            body = "".join(f"  --{k}: {v};\n" for k, v in t.tokens.items())
            out.append(f"{sel} {{\n{body}}}")
            if color_scheme:
                out.append(f'html[data-theme="{slug}"] {{ color-scheme: {t.scheme}; }}')
        return "\n".join(out)


_default: Optional[Registry] = None


def default_registry() -> Registry:
    global _default
    if _default is None:
        _default = Registry()
    return _default


# ----------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "list"
    if cmd == "list":
        reg = Registry()
        for slug in reg.names():
            t = reg.get(slug)
            print(f"{slug:18} {'builtin' if t.builtin else 'user   '} {t.label} -- {t.blurb}")
        for p in reg.problems:
            print("problem:", p)
        return 1 if reg.problems else 0
    if cmd == "validate" and len(args) > 1:
        data, errs = _read(args[1])
        if not errs:
            _, errs = parse_manifest(data)
        for e in errs:
            print("problem:", e)
        print("ok (its 'extends' parent is checked when it is installed)" if not errs else f"{len(errs)} problem(s)")
        return 1 if errs else 0
    print("usage: python -m src.ui.themes [list | validate path/to/theme.json]")
    return 2


if __name__ == "__main__":
    sys.exit(main())
