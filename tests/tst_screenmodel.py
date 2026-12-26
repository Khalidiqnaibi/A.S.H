"""
tst_screenmodel.py -- the structured screen (src/senses/screenmodel.py).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_screenmodel.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.senses import screenmodel  # noqa: E402

PAGE = {"title": "Sign in", "view": {"sx": 0, "sy": 0, "ow": 1000, "oh": 900, "iw": 1000, "ih": 800, "dpr": 1, "zoom": 1},
        "nodes": [{"role": "heading", "text": "Welcome <back>", "box": [100, 100, 200, 30]},
                  {"role": "text", "text": "Email", "box": [100, 150, 100, 20]},
                  {"role": "field", "text": "Email address", "box": [100, 180, 200, 30], "id": "2"},
                  {"role": "button", "text": "Sign in", "box": [100, 230, 100, 30], "id": "3"}]}

s = screenmodel.from_browser(PAGE)
assert s.find("sign in")[0].id == "3"
assert s.below("Email").id == "2"
assert s.nodes[0].box == (100, 200, 200, 30)              # 100 px of tabs and address bar
assert "Welcome &lt;back&gt;" in s.to_html()
print("all passed")
