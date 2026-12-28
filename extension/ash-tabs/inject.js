// ASH tabs, page structure on request: injected into the tab in front only when ASH asks (background.js).
//
// Nothing is read until ASH asks ("click Sign in", "type cats in the search box"). Then only the NAMES of the links, buttons and fields on the tab in front are listed
// (a label, never the text of the page, never what is typed in a field, never a password field), and the one click or the one typed text ASH asks for is done.
// Private windows are not reachable (the extension is not allowed in them) and ASH drops sensitive sites on its own side. Waits for ASH over a long poll to 127.0.0.1.

// One enumeration, used both to list and to act, so "n" means the same element both times.
// An element keeps its id for as long as the page lives, so a page that changes between listing and acting cannot shift the target.
globalThis.ashIds = globalThis.ashIds || { map: new WeakMap(), next: 1 };
globalThis.ashId = function (el) {
  let id = globalThis.ashIds.map.get(el);
  if (!id) { id = String(globalThis.ashIds.next++); globalThis.ashIds.map.set(el, id); }
  return id;
};

// Every element under `root`, going into open shadow roots and same-origin iframes. `off` is the frame's place in the top page.
globalThis.ashWalk = function (root, visit, off = { x: 0, y: 0 }) {
  for (const el of root.querySelectorAll("*")) {
    visit(el, off);
    if (el.shadowRoot) globalThis.ashWalk(el.shadowRoot, visit, off);
    if (el.tagName === "IFRAME") {
      try {
        const doc = el.contentDocument;
        const r = el.getBoundingClientRect();
        if (doc) globalThis.ashWalk(doc, visit, { x: off.x + r.x + el.clientLeft, y: off.y + r.y + el.clientTop });
      } catch (e) { /* another site's frame: not ours to read */ }
    }
  }
};

globalThis.ashEnumerate = function () {
  const els = [];
  const seen = new Set();
  const vis = el => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && cs.visibility !== "hidden" && cs.display !== "none";
  };
  const squash = s => String(s || "").replace(/\s+/g, " ").trim().slice(0, 60);
  const found = [];
  const wanted = "a[href], button, [role=button], [role=link], input, textarea, select, [contenteditable=true]";
  globalThis.ashWalk(document, el => { if (el.matches(wanted)) found.push(el); });
  for (const el of found) {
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
    if (label) els.push({ el, kind, label, id: globalThis.ashId(el) });
  }
  return els;
};

// What can be seen now: controls, headings and visible text, with region, box and state. Never a field's value, never typed text, never a password field.
globalThis.ashSnapshot = function () {
  const squash = s => String(s || "").replace(/\s+/g, " ").trim().slice(0, 160);
  const controls = new Map(globalThis.ashEnumerate().map(e => [e.el, e]));
  const nodes = [];
  const regionOf = el => {
    const r = el.closest("header, nav, main, aside, footer, dialog, [role=dialog]");
    return r ? (r.getAttribute("role") || r.tagName.toLowerCase()) : "main";
  };
  const uncovered = (el, r) => {
    const doc = el.ownerDocument;
    let hit = doc.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
    const root = el.getRootNode();
    if (root !== doc && root.elementFromPoint) hit = root.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
    return !!hit && (el === hit || el.contains(hit) || hit.contains(el));
  };
  globalThis.ashWalk(document, (el, off) => {
    if (nodes.length >= 400 || el.closest("textarea, select, script, style, [contenteditable]:not([contenteditable=false]) *")) return;
    const c = controls.get(el);
    let role = c ? c.kind : /^H[1-6]$/.test(el.tagName) ? "heading" : "text";
    let text = c ? c.label : squash(Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => n.textContent).join(" "));
    if (!c && role === "heading") text = squash(el.innerText);
    if (!c && el.isContentEditable) return;
    if (!text || (!c && el.closest("a[href], button, [role=button], [role=link], h1, h2, h3, h4, h5, h6") !== el && el.closest("a[href], button, [role=button], [role=link], h1, h2, h3, h4, h5, h6"))) return;
    const r = el.getBoundingClientRect();
    const x = r.x + off.x, y = r.y + off.y;
    if (r.width < 3 || r.height < 3 || x + r.width < 0 || y + r.height < 0 || x > innerWidth || y > innerHeight) return;
    const cs = el.ownerDocument.defaultView.getComputedStyle(el);
    if (cs.visibility === "hidden" || cs.display === "none" || cs.opacity === "0" || !uncovered(el, r)) return;
    const states = [];
    if (el.disabled) states.push("disabled");
    if (el.checked) states.push("checked");
    if (el === el.ownerDocument.activeElement) states.push("focused");
    nodes.push({ role, text, region: regionOf(el), states, id: c ? c.id : "", box: [Math.round(x), Math.round(y), Math.round(r.width), Math.round(r.height)] });
  });
  return {
    url: location.href, title: document.title, nodes,
    view: { sx: screenX, sy: screenY, ow: outerWidth, oh: outerHeight, iw: innerWidth, ih: innerHeight, dpr: devicePixelRatio },
  };
};

// Say when the page has changed (load, scroll, a large change), once it has settled. Installed only when page text is switched on.
globalThis.ashWatch = function () {
  if (globalThis.ashWatching) return;
  globalThis.ashWatching = true;
  let t = null;
  const soon = () => { clearTimeout(t); t = setTimeout(() => chrome.runtime.sendMessage({ ashChanged: true }), 700); };
  addEventListener("scroll", soon, { passive: true, capture: true });
  new MutationObserver(list => { if (list.reduce((n, m) => n + m.addedNodes.length + m.removedNodes.length, 0) > 5) soon(); })
    .observe(document.documentElement, { childList: true, subtree: true });
  soon();
};


// Icons with no label of their own, and the parts of the page that scroll on their own (for "which icons are on this page", "scroll the sidebar down"). Like ashEnumerate this reads
// no page text and no field contents: an icon is a size, a position and a short hint taken from its own markup (an svg title, a test id, an icon class name); a scroll area is a name from
// its aria-label, id or role and how much is left to scroll. Nothing here clicks anything.
globalThis.ashAreas = function () {
  const vis = el => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && cs.visibility !== "hidden" && cs.display !== "none";
  };
  const squash = s => String(s || "").replace(/\s+/g, " ").trim().slice(0, 40);
  const hintOf = el => {
    const t = el.querySelector("svg title");
    const cls = [...el.classList, ...(el.firstElementChild ? [...el.firstElementChild.classList] : [])].find(c => /^(icon|ico|fa|mdi|bi|lucide|material)[-_]/i.test(c));
    return squash((t && t.textContent) || el.getAttribute("data-testid") || el.getAttribute("data-icon") || cls || "");
  };
  const icons = [];
  for (const el of document.querySelectorAll("a[href], button, [role=button], [role=link]")) {
    if (icons.length >= 40) break;
    if (!vis(el)) continue;
    const named = el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("alt") || (el.innerText || "").trim() || el.value;
    if (named) continue;
    const r = el.getBoundingClientRect();
    icons.push({ el, hint: hintOf(el), w: Math.round(r.width), h: Math.round(r.height), x: Math.round(r.left), y: Math.round(r.top) });
  }
  const scrolls = [];
  const doc = document.scrollingElement;
  if (doc && doc.scrollHeight > doc.clientHeight + 8) scrolls.push({ el: doc, name: "page", below: doc.scrollHeight - doc.clientHeight - doc.scrollTop });
  let seen = 0;
  for (const el of document.querySelectorAll("body *")) {
    if (++seen > 5000 || scrolls.length >= 12) break;
    if (el.clientHeight < 60 || el.scrollHeight <= el.clientHeight + 8) continue;
    const oy = getComputedStyle(el).overflowY;
    if (oy !== "auto" && oy !== "scroll" && oy !== "overlay") continue;
    if (!vis(el)) continue;
    scrolls.push({ el, name: squash(el.getAttribute("aria-label") || el.id || el.getAttribute("role") || el.tagName.toLowerCase()), below: el.scrollHeight - el.clientHeight - el.scrollTop });
  }
  return { icons, scrolls };
};
