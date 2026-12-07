// ASH tabs, page structure on request: injected into the tab in front only when ASH asks (background.js).
//
// Nothing is read until ASH asks ("click Sign in", "type cats in the search box"). Then only the NAMES of the links, buttons and fields on the tab in front are listed
// (a label, never the text of the page, never what is typed in a field, never a password field), and the one click or the one typed text ASH asks for is done.
// Private windows are not reachable (the extension is not allowed in them) and ASH drops sensitive sites on its own side. Waits for ASH over a long poll to 127.0.0.1.

// One enumeration, used both to list and to act, so "n" means the same element both times.
globalThis.ashEnumerate = function () {
  const els = [];
  const seen = new Set();
  const vis = el => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && cs.visibility !== "hidden" && cs.display !== "none";
  };
  const squash = s => String(s || "").replace(/\s+/g, " ").trim().slice(0, 60);
  for (const el of document.querySelectorAll("a[href], button, [role=button], [role=link], input, textarea, select, [contenteditable=true]")) {
    if (seen.has(el) || !vis(el)) continue;
    seen.add(el);
    const tag = el.tagName.toLowerCase();
    let kind = tag === "a" || el.getAttribute("role") === "link" ? "link" : "button";
    if (tag === "input") {
      const t = (el.getAttribute("type") || "text").toLowerCase();
      if (t === "password" || t === "hidden") continue;
      kind = ["submit", "button", "checkbox", "radio", "image"].includes(t) ? "button" : "field";
    } else if (tag === "textarea" || tag === "select" || el.isContentEditable) {
      kind = "field";
    }
    const label = kind === "field"
      ? squash(el.getAttribute("aria-label") || el.getAttribute("placeholder") || el.getAttribute("title") || el.getAttribute("name"))
      : squash(el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("alt") || el.innerText || el.value);
    if (label) els.push({ el, kind, label });
  }
  return els;
};

