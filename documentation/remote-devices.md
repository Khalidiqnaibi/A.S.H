# Other devices

One PC is the brain; another runs the agent (`python -m src.agent`). Install `requirements-agent.txt` on both.

1. On the agent: tray icon, **Pair with a brain…** shows a code.
2. On the brain console: `find devices`, then `pair device at <ip> code 1234 5678 as laptop`.
3. On the agent: **Permissions…** and tick what is allowed. Everything starts off.

Then: `open spotify on the laptop`, `show me the screen on the laptop`, `press enter on the laptop`, `lock the laptop`.

Network: TCP 47800 (commands), 47801 (pairing, only while a code shows), UDP 47802 (discovery). Allow them on the
private network only in the firewall; never forward them on the router. Non-local addresses are refused.

Limits: "control mouse and keyboard" lets the brain do anything the device's user could; the other switches do not
fence that in. Phones use KDE Connect (`phone.py`). Android agent and Bluetooth are not built.
