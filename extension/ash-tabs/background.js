// ASH tabs: report the open tabs to ASH on this computer -- and, when you ask ASH to "switch to the X tab", bring that tab to the front. Nothing else.
//
// Sent: for each tab its id, url, title, whether it is the active tab of its window, whether it is playing
// sound, and whether the window is private. ASH decides what to keep (hosts only; private, banking, mail,
// health and similar pages are dropped on its side). Never read: forms, cookies, history. Page content is read only if you switch on
// "page_text" in ASH's browser_tabs settings (off by default): then the visible text of the tab in front is sent too, never what is typed in it.
// Exception, only when ASH asks to click or type by name: the names of the links, buttons and fields on the tab in front (see the end of this file).
// config.json (port + token) is written next to this file by ASH when it starts.

let cfg = null;
let timer = null;

async function loadConfig() {
  if (cfg) return cfg;
  try {
    const r = await fetch(chrome.runtime.getURL("config.json"));
    cfg = await r.json();
  } catch (e) {
    cfg = null;
  }
  return cfg;
}

async function report() {
  const c = await loadConfig();
  if (!c || !c.port || !c.token) return;
  let tabs = [];
  let focused = false;
  try {
    tabs = await chrome.tabs.query({});
    const w = await chrome.windows.getLastFocused();
    focused = !!(w && w.focused);
    const focusedId = w ? w.id : -1;
    tabs = tabs.map(t => ({
      id: t.id,
      url: t.url || "",
      title: t.title || "",
      // "active" only counts in the window the user is actually in
      active: !!t.active && t.windowId === focusedId,
      audible: !!t.audible,
      incognito: !!t.incognito,
    }));
  } catch (e) {
    return;
  }
  try {
    const r = await fetch(`http://127.0.0.1:${c.port}/tabs`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ASH-Token": c.token },
      body: JSON.stringify({ focused, tabs }),
    });
    if (r.status === 200) {
      const cmd = await r.json();
      if (cmd && Number.isInteger(cmd.activate)) {      // the only command: show this tab
        const t = await chrome.tabs.update(cmd.activate, { active: true });
        if (t) await chrome.windows.update(t.windowId, { focused: true });
      }
    }
  } catch (e) {
    cfg = null;           // ASH not running, or restarted with a new config: look again next time
  }
}

function soon() {
  if (timer) return;
  timer = setTimeout(() => { timer = null; report(); }, 800);   // one report for a burst of changes
}

chrome.tabs.onActivated.addListener(soon);
chrome.tabs.onUpdated.addListener((id, info) => { if (info.url || info.title || info.audible !== undefined || info.status === "complete") soon(); });
chrome.tabs.onRemoved.addListener(soon);
chrome.tabs.onCreated.addListener(soon);
chrome.windows.onFocusChanged.addListener(soon);
chrome.alarms.create("ash-heartbeat", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(a => { if (a.name === "ash-heartbeat") { report(); pollCommands(); } });
report();

// ---- page structure, only when ASH asks -----------------------------------------------------------------------------------------------------------------
// "click Sign in", "type cats in the search box": ASH holds a long poll open (/cmd, up to 20 s) and answers it when it wants the page in front listed or acted on.
// Listed: only the NAMES of links, buttons and fields (inject.js) -- never page text, never what is in a field, never password fields. Private windows are not reachable.
async function inject(tabId) {
  await chrome.scripting.executeScript({ target: { tabId }, files: ["inject.js"] });
}

async function outline(tabId) {
  await inject(tabId);
  const res = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => {
      const els = globalThis.ashEnumerate();
      return { url: location.href, title: document.title, items: els.slice(0, 80).map((e, n) => ({ n, id: e.id, kind: e.kind, label: e.label })) };
    },
  });
  return res && res[0] ? res[0].result : null;
}

async function areas(tabId) {
  await inject(tabId);
  const res = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => {
      const a = globalThis.ashAreas();
      return {
        host: location.hostname,
        icons: a.icons.map((e, n) => ({ n, hint: e.hint, w: e.w, h: e.h, x: e.x, y: e.y })),
        scrolls: a.scrolls.map((e, n) => ({ n, name: e.name, below: e.below })),
      };
    },
  });
  return res && res[0] ? res[0].result : null;
}

async function scrollArea(tabId, s) {
  await inject(tabId);
  const res = await chrome.scripting.executeScript({
    target: { tabId },
    args: [s],
    func: (s) => {
      const t = globalThis.ashAreas().scrolls[s.n];
      if (!t) return false;
      t.el.scrollBy({ top: Math.max(-1000, Math.min(1000, Number(s.dy) || 0)), behavior: "smooth" });
      return true;
    },
  });
  return !!(res && res[0] && res[0].result);
}

async function act(tabId, a) {
  await inject(tabId);
  const res = await chrome.scripting.executeScript({
    target: { tabId },
    args: [a],
    func: (a) => {
      const all = globalThis.ashEnumerate();
      const t = a.id ? all.find(e => e.id === a.id) : all[a.n];      // by id: a gone element is a miss, never its neighbour
      if (!t) return false;
      if (a.do === "click") { t.el.click(); return true; }
      if (a.do === "type" && t.kind === "field") {
        t.el.focus();
        if (t.el.isContentEditable) { document.execCommand("insertText", false, a.text); return true; }
        const proto = t.el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
        Object.getOwnPropertyDescriptor(proto, "value").set.call(t.el, a.text);
        t.el.dispatchEvent(new Event("input", { bubbles: true }));
        t.el.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
      }
      return false;
    },
  });
  return !!(res && res[0] && res[0].result);
}

async function snapshot(tabId) {
  const c = await loadConfig();
  if (!c || !c.page_text) return null;
  await inject(tabId);
  const res = await chrome.scripting.executeScript({ target: { tabId }, func: () => globalThis.ashSnapshot() });
  const s = res && res[0] ? res[0].result : null;
  if (s) s.view.zoom = await chrome.tabs.getZoom(tabId);
  return s;
}

async function watch(tabId) {
  const c = await loadConfig();
  if (!c || !c.page_text) return;
  try {
    await inject(tabId);
    await chrome.scripting.executeScript({ target: { tabId }, func: () => globalThis.ashWatch() });
  } catch (e) { /* a page extensions may not touch */ }
}

chrome.tabs.onUpdated.addListener((id, info, tab) => { if (info.status === "complete" && !tab.incognito && /^https?:/.test(tab.url || "")) watch(id); });

chrome.runtime.onMessage.addListener((msg, sender) => {
  const tab = sender.tab;
  if (!msg || !msg.ashChanged || !tab || !tab.active || tab.incognito) return;
  chrome.windows.get(tab.windowId).then(async w => {
    if (!w.focused) return;
    const s = await snapshot(tab.id);
    if (s) await post("snapshot", s);
  }).catch(() => {});
});

async function post(path, body) {
  const c = await loadConfig();
  return fetch(`http://127.0.0.1:${c.port}/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-ASH-Token": c.token },
    body: JSON.stringify(body),
  });
}

let polling = false;
async function pollCommands() {
  if (polling) return;
  polling = true;
  try {
    for (;;) {
      const c = await loadConfig();
      if (!c || !c.port || !c.token) break;
      const r = await post("cmd", { hello: true });
      if (r.status !== 200) {
        if (r.status !== 204) await new Promise(res => setTimeout(res, 5000));
        continue;
      }
      const cmd = await r.json();
      let out = { ok: false };
      try {
        const w = await chrome.windows.getLastFocused();
        const [tab] = await chrome.tabs.query({ active: true, windowId: w.id });
        if (tab && !tab.incognito && /^https?:/.test(tab.url || "")) {
          if (cmd.snapshot) {
            const s = await snapshot(tab.id);
            out = s ? { ok: true, ...s } : { ok: false };
          } else if (cmd.outline) {
            const o = await outline(tab.id);
            out = o ? { ok: true, url: o.url, title: o.title, items: o.items } : { ok: false };
          } else if (cmd.areas) {
            const o = await areas(tab.id);
            out = o ? { ok: true, url: tab.url, title: tab.title || "", host: o.host, icons: o.icons, scrolls: o.scrolls } : { ok: false };
          } else if (cmd.scroll) {
            out = { ok: await scrollArea(tab.id, cmd.scroll) };
          } else if (cmd.act) {
            out = { ok: await act(tab.id, cmd.act) };
          }
        } else {
          out = { ok: false, note: "no ordinary page in front" };
        }
      } catch (e) {
        out = { ok: false, note: "could not read the page" };
      }
      await post("page", out);
    }
  } catch (e) {
    cfg = null;
  } finally {
    polling = false;
  }
}
pollCommands();
