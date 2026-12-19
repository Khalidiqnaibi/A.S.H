# Themes

A theme is a folder with one file, `theme.json`. It is data, never code.

    themes/builtin/<name>/theme.json    the four that ship (nebula, blossom, paper, forest)
    themes/user/<name>/theme.json       yours (not committed; see .gitignore)

The loader and validator are `src/ui/themes.py`. Check a file with
`python -m src.ui.themes validate path/to/theme.json`, list what is installed with
`python -m src.ui.themes list`.

## A small theme

    {
      "schema": 1,
      "name": "Robo Pup",
      "blurb": "warm orange, paws in the air",
      "extends": "nebula",
      "tokens": { "eye": "#ffb347", "accent": "#ff7a00" },
      "background": { "type": "drift", "glyph": "*", "count": 12, "speed": 0.4 }
    }

A theme only says what it changes. `extends` defaults to `nebula`; `"extends": null`
starts from nothing and must then set every token.

## Fields

| field | values |
|---|---|
| `name` | up to 24 characters (letters, digits, space, `. ' -`) |
| `blurb` | up to 60 characters of plain text |
| `extends` | another theme's name, or `null` |
| `scheme` | `dark` or `light` (form controls, scrollbars) |
| `decor` | `none`, `nebula` (scanlines, `>` / `$` prompts) or `blossom` (flowers by the face) |
| `background` | `none`, `nebula`, `blossom`, `forest`, or a drift: `{"type":"drift","glyph":"..","count":1-40,"speed":0.1-2}` |
| `tokens` | any of the tokens below, written with or without the leading `--` |

Tokens: `bg bg2 panel panel-solid line text muted accent accent2 ok warn bad user-bg user-line
ash-bg ash-line eye eye-glow blush fx fx2` (colours: `#hex`, `rgb()`, `rgba()`, `hsl()`, `hsla()`),
`stage` (a gradient), `glow` (a shadow), `font` (quoted names and generic names), `radius`
and `bubble-radius` (`0px`-`40px`), `face-glow` (0-40, the eye glow in pixels) and
`face-blush` (`always` or `mood`).

## What is refused, and why

Values are written into a `<style>` block on a page that can type for ASH, so every
value is checked against an allow-list: no `url()`, no `var()`, no `; { } : @ < >` or
comments, no remote fonts or images. A theme that fails is skipped and reported by
`Registry.problems`; the others still load. If `nebula` itself is missing, a built-in
copy keeps the pages styled. A theme cannot reuse a built-in name.

Not in this version: per-theme animations, triggers, sounds, persona, a parts rig.
