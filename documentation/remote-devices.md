# Other devices

One PC is the brain; another runs the agent. On the agent, copy this repo and run `install-agent.bat` (needs Python;
it makes its own environment and starts at sign-in). The brain needs `requirements-daemon.txt`.

For page structure from a browser on the agent, load `extension/ash-tabs` there. Desktop apps need nothing extra.
Words in the title of the front window listed under `hide` in `permissions.json` block viewing and input.

1. On the agent: tray icon, **Pair with a brain…** shows a code.
2. On the brain console: `find devices`, then `pair device at <ip> code 1234 5678 as laptop`.
3. On the agent: **Permissions…** and tick what is allowed. Everything starts off.

Then: `open spotify on the laptop`, `show me the screen on the laptop`, `press enter on the laptop`, `lock the laptop`,
`list files on the laptop`, `read notes on the laptop`. If a device's IP changes, the brain looks for it again.

Network: TCP 47800 (commands), 47801 (pairing, only while a code shows), UDP 47802 (discovery). Allow them on the
private network only in the firewall; never forward them on the router. Non-local addresses are refused.

Limits: "control mouse and keyboard" lets the brain do anything the device's user could; the other switches do not
fence that in. Phones use KDE Connect (`phone.py`). Android agent and Bluetooth are not built.
