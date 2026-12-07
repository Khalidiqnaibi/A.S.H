# Algorithms ASH can learn

Point ASH at a folder like this one ("learn from C:\path\to\algorithms"). Every file in it that is a step-by-step algorithm becomes something ASH can do by name. A file with a line ASH can't do is not learned at all: ASH names the file, the line number and the line, so you can rewrite that line.

Ordinary documents in the same folder are still read as documents.

## The format

One algorithm per file (.txt, .md or .algo), or several in one file, each under its own `#` heading.

- **Name**: the first line, as `# Name`, `To name:` or `Algorithm: name`. Without one, the file name is used.
- **Inputs**: write them in braces, `{topic}`. Say the name with a value to run it: "search youtube for lofi beats".
- **Steps**: one per line, numbered, bulleted or plain. Two steps can share a line joined by "and" or "then".
- **Blocks**: indent the lines under an `if`, `otherwise` or `repeat` line.

## What a step can be

- `Open notepad` / `Open youtube.com` / `Go to github.com`
- `Search google for {topic}` (also youtube, bing, wikipedia)
- `Type {name}` / `Press Enter` / `Press Ctrl + Shift + N` (any key combination)
- `Click Save` (text written on the screen) / `Click the first result`
- `Wait 3 seconds` / `Wait until the screen shows "Done"`
- `Read the screen` / `Read the title`, then `Keep it as a note`, `Copy it`, `Say it`
- `Say "any sentence, with {inputs}"`
- `Run <another skill by name>`
- `If the screen shows "X":` ... `Otherwise:` ... (also `If the screen doesn't show`, `Unless`)
- `Repeat 3 times:` / `Repeat until the screen shows "X":` (at most 50 rounds)
- `Stop`

Steps that send, pay, buy, delete, submit, download, install or type a password are refused. The first few times, ASH reads the steps back and waits for your yes.

See the three example files in this folder.
