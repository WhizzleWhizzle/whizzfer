// Workspace settings: API keys, Network, Storage.
import { get, post, del, enc } from "../api.js";
import { poke } from "../store.js";
import { esc, gb, ago, icon, copyBtn, switchEl, setSwitch, modal, confirmDialog, patchHtml, emptyState, errorState, loadingState, toast, $ } from "../components.js";
import { href } from "../router.js";
import { frame, serverDownBanner } from "./shared.js";

const TABS = [
  ["keys", "API keys"],
  ["network", "Network"],
  ["storage", "Storage"],
];

function fmtCreated(t) {
  if (!t) return "–";
  const num = typeof t === "number" ? t : Date.parse(t) / 1000;
  return isNaN(num) ? String(t) : ago(num);
}

export function mount(root, r) {
  let tab = r.tab || "keys";
  let ws = null, keysData = null, loadErr = null;
  let newSecret = null; // { label, secret } shown once right after creating a key
  let restartNeeded = false;
  let netForm = null, storeForm = null, hfTouched = false, alive = true;

  root.innerHTML = frame({
    top: `<h1>Settings</h1><span class="sp"></span>`,
    body: `<div id="cfgBanner"></div>
      <div class="cfg">
        <nav class="subnav" id="cfgNav">
          ${TABS.map(([id, label]) => `<a href="${href("settings", id)}" data-tab="${id}" class="${tab === id ? "on" : ""}">${esc(label)}</a>`).join("")}
        </nav>
        <div class="cfg-body" id="cfgBody">${loadingState()}</div>
      </div>`,
  });

  const body = $("#cfgBody", root);

  function syncForms() {
    if (!ws) return;
    netForm = {
      engine_port: ws.engine_port != null ? ws.engine_port : 8092,
      ui_port: ws.ui_port != null ? ws.ui_port : 8093,
      allowed_hosts: Array.isArray(ws.allowed_hosts) ? ws.allowed_hosts.slice() : [],
    };
    storeForm = {
      models_dir: ws.models_dir || "",
      session_cache_gb: ws.session_cache_gb != null ? ws.session_cache_gb : 10,
      hf_token: "",
    };
    hfTouched = false;
  }

  async function loadAll() {
    loadErr = null;
    try {
      const [w, k] = await Promise.all([get("/api/workspace"), get("/api/keys")]);
      if (!alive) return;
      ws = w; keysData = k;
      syncForms();
    } catch (e) {
      if (!alive) return;
      loadErr = e;
    }
    render();
  }

  function render() {
    root.querySelectorAll("#cfgNav a").forEach((a) => a.classList.toggle("on", a.dataset.tab === tab));
    if (loadErr && !ws) {
      body.innerHTML = errorState(loadErr, { title: "Could not load settings" });
      const rb = $("[data-retry]", body); if (rb) rb.onclick = () => { body.innerHTML = loadingState(); loadAll(); };
      return;
    }
    if (!ws) { body.innerHTML = loadingState(); return; }
    if (tab === "keys") renderKeys();
    else if (tab === "network") renderNetwork();
    else renderStorage();
  }

  // ---------------------------------------------------------------- API keys tab
  function renderKeys() {
    const keys = (keysData && keysData.keys) || [];
    const req = !!(keysData && keysData.require_api_key != null ? keysData.require_api_key : ws.require_api_key);
    const callout = newSecret ? `<div class="callout">
      <div class="ct">${icon("key")}<span>Key created: “${esc(newSecret.label)}”</span><span style="flex:1"></span><button type="button" class="ibtn sm" id="kDismiss" title="Dismiss" aria-label="Dismiss">${icon("x", "sm")}</button></div>
      <div class="cd">Copy it now. It won't be shown in full again.</div>
      <div class="keybox"><span class="mono">${esc(newSecret.secret)}</span>${copyBtn(newSecret.secret, { sm: true, label: "Copy", title: "Copy API key" })}</div>
    </div>` : "";
    const tableHtml = keys.length
      ? `<table class="t"><thead><tr><th>Name</th><th>Key</th><th>Created</th><th>Last used</th><th></th></tr></thead><tbody>
          ${keys.map((k) => `<tr>
            <td style="font-weight:500">${esc(k.label || "Untitled")}</td>
            <td><span class="mono faint">${esc(k.masked || "••••")}</span></td>
            <td class="muted">${esc(fmtCreated(k.created))}</td>
            <td class="muted">${esc(fmtCreated(k.last_used))}</td>
            <td class="r"><button type="button" class="btn ghost sm danger" data-revoke="${esc(k.id)}" data-label="${esc(k.label || k.id)}">Revoke</button></td>
          </tr>`).join("")}
        </tbody></table>`
      : emptyState({
        icon: "key",
        title: "No API keys yet",
        desc: "Add a key before exposing Whizzfer over your network or Tailscale.",
        actions: `<button type="button" class="btn primary sm" id="kAddEmpty">${icon("plus", "sm")}Add key</button>`,
        sm: true,
      });

    body.innerHTML = `<div class="page-head">
        <div><h2>API keys</h2><p>Keys work for every deployment. Send one as <span class="mono">Authorization: Bearer &lt;key&gt;</span>, the same as OpenAI.</p></div>
        <button type="button" class="btn primary" id="kAdd">${icon("plus")}Add key</button>
      </div>
      <div class="panel">
        <div class="srow">
          <div><div class="sl">Require an API key</div><div class="sd">Requests without a valid key get 401. Turn this on before sharing the endpoint over the network.</div></div>
          <div class="sc">${switchEl(req, `id="kReq"`)}</div>
        </div>
      </div>
      ${callout}
      <div class="panel">${tableHtml}</div>`;
  }

  function openAddKey() {
    const dlg = modal({
      title: "Add API key",
      body: `<div style="display:flex;flex-direction:column;gap:14px">
        <div class="field">
          <div class="fl"><span>Name</span></div>
          <div class="input-group"><input id="nkLabel" placeholder="Laptop · Continue" autocomplete="off"></div>
          <div class="help">A label to remind you where this key is used.</div>
        </div>
        <div class="field">
          <div class="fl"><span>Custom key <span class="faint" style="font-weight:400">(optional)</span></span></div>
          <div class="input-group"><input id="nkKey" class="mono" placeholder="Leave blank to generate automatically" autocomplete="off" spellcheck="false"></div>
          <div class="help">At least 8 characters if you enter your own.</div>
        </div>
      </div>`,
      footer: `<button type="button" class="btn ghost" data-no>Cancel</button><button type="button" class="btn primary" data-go>Create key</button>`,
    });
    const labelIn = dlg.el.querySelector("#nkLabel");
    const keyIn = dlg.el.querySelector("#nkKey");
    const submit = async () => {
      const label = labelIn.value.trim();
      const custom = keyIn.value.trim();
      if (!label) { toast("Enter a name for the key.", "err"); labelIn.focus(); return; }
      if (custom && custom.length < 8) { toast("Custom keys must be at least 8 characters.", "err"); keyIn.focus(); return; }
      const btn = dlg.el.querySelector("[data-go]");
      btn.classList.add("busy"); btn.disabled = true;
      try {
        const res = await post("/api/keys", custom ? { label, key: custom } : { label });
        newSecret = { label: res.label || label, secret: res.secret || custom };
        keysData = await get("/api/keys");
        poke();
        dlg.close();
        renderKeys();
      } catch (e) {
        toast("Could not create key: " + e.message, "err");
        btn.classList.remove("busy"); btn.disabled = false;
      }
    };
    keyIn.addEventListener("keydown", (e) => { if (e.key === "Enter") submit(); });
    labelIn.addEventListener("keydown", (e) => { if (e.key === "Enter") submit(); });
    dlg.el.querySelector("[data-no]").onclick = dlg.close;
    dlg.el.querySelector("[data-go]").onclick = submit;
  }

  // ---------------------------------------------------------------- Network tab
  function renderNetwork() {
    if (!netForm) syncForms();
    const ep = Number(netForm.engine_port) || 8092;
    const up = Number(netForm.ui_port) || 8093;
    const hosts = netForm.allowed_hosts || [];
    const tsCmd = `tailscale serve --bg --https=${ep} http://127.0.0.1:${ep}\ntailscale serve --bg --https=${up} http://127.0.0.1:${up}`;
    body.innerHTML = `<div class="page-head">
        <div><h2>Network</h2><p>The endpoint listens on this computer only. To reach it from your other devices, put a private proxy such as Tailscale in front of it.</p></div>
      </div>
      ${restartNeeded ? `<div class="banner warn">${icon("alert")}<span>Saved. Restart Whizzfer for port or network changes to take effect.</span></div>` : ""}
      <div class="panel">
        <div class="srow">
          <div><div class="sl">Endpoint port <span class="badge plain">Restart</span></div><div class="sd">OpenAI-compatible API for every deployment, at <span class="mono">http://127.0.0.1:${ep}/v1</span>.</div></div>
          <div class="sc"><div class="input-group" style="width:120px"><input id="nEpPort" type="number" min="1" max="65535" class="num" value="${esc(netForm.engine_port)}"></div></div>
        </div>
        <div class="srow">
          <div><div class="sl">Console port <span class="badge plain">Restart</span></div><div class="sd">This web interface. Applies after a restart.</div></div>
          <div class="sc"><div class="input-group" style="width:120px"><input id="nUiPort" type="number" min="1" max="65535" class="num" value="${esc(netForm.ui_port)}"></div></div>
        </div>
        <div class="srow wide">
          <div><div class="sl">Allowed host names</div><div class="sd">Host names your proxy uses to reach this machine (for example, your Tailscale MagicDNS name).</div></div>
          <div class="sc" style="flex-direction:column;align-items:stretch;gap:8px">
            <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end" id="nHosts">
              ${hosts.length ? hosts.map((h, i) => `<span class="tag mono">${esc(h)}<button type="button" class="ibtn xs" data-rm-host="${i}" aria-label="Remove ${esc(h)}">${icon("x", "sm")}</button></span>`).join("") : `<span class="faint" style="font-size:12px">None added</span>`}
            </div>
            <div style="display:flex;gap:6px;justify-content:flex-end">
              <div class="input-group" style="flex:1;max-width:260px"><input id="nHostIn" class="mono" placeholder="homeserver.tailnet.ts.net" spellcheck="false"></div>
              <button type="button" class="btn secondary sm" id="nHostAdd" style="height:32px">Add</button>
            </div>
          </div>
        </div>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button type="button" class="btn ghost" id="nReset">Reset</button>
        <button type="button" class="btn primary" id="nSave">Save network settings</button>
      </div>
      <div class="panel">
        <div class="panel-head"><h3>Tailscale Serve</h3><span class="sub">Optional private HTTPS access</span><span class="sp"></span>${copyBtn(tsCmd, { sm: true, label: "Copy", title: "Copy Tailscale commands" })}</div>
        <pre class="code">${esc(tsCmd)}</pre>
      </div>
      <div class="panel" style="padding:14px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px">
        <div>
          <div style="font-weight:500">Whizzfer Cluster (Apple Silicon)</div>
          <div class="faint" style="font-size:12px">Pair Secondary Macs over Thunderbolt 5 RDMA, LAN, or Tailscale and manage per-node memory caps.</div>
        </div>
        <a class="btn secondary sm" href="#/cluster">Open Cluster</a>
      </div>`;
  }

  // ---------------------------------------------------------------- Storage tab
  function renderStorage() {
    if (!storeForm) syncForms();
    const free = ws.models_dir_free_mb != null ? `${gb(ws.models_dir_free_mb, ws.models_dir_free_mb >= 102400 ? 0 : 1)} GB free` : "";
    const tokHint = hfTouched
      ? (storeForm.hf_token ? "Will replace saved token on save." : "Saved token will be cleared on save.")
      : (ws.hf_token_set ? `Saved: ${ws.hf_token_masked || "hf_••••"}` : "No token saved.");
    body.innerHTML = `<div class="page-head">
        <div><h2>Storage</h2><p>Where models are downloaded and how much memory parked sessions may use.</p></div>
      </div>
      ${restartNeeded ? `<div class="banner warn">${icon("alert")}<span>Saved. Restart Whizzfer for changes to take effect.</span></div>` : ""}
      <div class="panel">
        <div class="srow wide">
          <div><div class="sl">Models folder</div><div class="sd">New downloads go here. Existing folders elsewhere can be added from the Models page.${free ? ` <span class="num">${esc(free)}.</span>` : ""}</div></div>
          <div class="sc"><div class="input-group" style="width:100%"><input id="stDir" class="mono" value="${esc(storeForm.models_dir)}" placeholder="${navigator.platform && /win/i.test(navigator.platform) ? "F:\\LLM" : "~/Models"}" spellcheck="false"></div></div>
        </div>
        <div class="srow wide">
          <div><div class="sl">Hugging Face token</div><div class="sd">Only needed for gated repositories. ${esc(tokHint)}</div></div>
          <div class="sc" style="gap:6px">
            <div class="input-group" style="flex:1"><input id="stTok" type="password" class="mono" value="${esc(storeForm.hf_token)}" placeholder="${ws.hf_token_set ? "Enter new token to replace" : "hf_…"}" autocomplete="off" spellcheck="false"></div>
            ${ws.hf_token_set ? `<button type="button" class="btn ghost sm danger" id="stTokClear">Clear</button>` : ""}
          </div>
        </div>
        <div class="srow">
          <div><div class="sl">Total session cache</div><div class="sd">Upper limit for parked conversations across all deployments.</div></div>
          <div class="sc"><div class="input-group" style="width:120px"><input id="stCache" type="number" min="0" step="1" class="num" value="${esc(storeForm.session_cache_gb)}"><span class="unit">GB</span></div></div>
        </div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px">
        <span class="faint mono" style="font-size:11.5px">${ws.config_path ? esc(ws.config_path) : ""}</span>
        <div style="display:flex;gap:8px">
          <button type="button" class="btn ghost" id="stReset">Reset</button>
          <button type="button" class="btn primary" id="stSave">Save storage settings</button>
        </div>
      </div>`;
  }

  async function saveWorkspace(payload, btn) {
    if (btn) { btn.classList.add("busy"); btn.disabled = true; }
    try {
      const res = await post("/api/workspace", payload);
      ws = res;
      if (keysData && "require_api_key" in payload) keysData.require_api_key = res.require_api_key;
      if (res.restart_needed) restartNeeded = true;
      syncForms();
      poke();
      toast(res.restart_needed ? "Saved (restart required)" : "Saved");
      render();
    } catch (e) {
      toast("Not saved: " + e.message, "err");
    } finally {
      if (btn) { btn.classList.remove("busy"); btn.disabled = false; }
    }
  }

  // ---------------------------------------------------------------- events
  body.addEventListener("input", (e) => {
    const el = e.target;
    if (el.id === "nEpPort") netForm.engine_port = parseInt(el.value, 10) || "";
    else if (el.id === "nUiPort") netForm.ui_port = parseInt(el.value, 10) || "";
    else if (el.id === "stDir") storeForm.models_dir = el.value;
    else if (el.id === "stCache") storeForm.session_cache_gb = el.value === "" ? "" : Number(el.value);
    else if (el.id === "stTok") { storeForm.hf_token = el.value; hfTouched = true; }
  });

  body.addEventListener("keydown", (e) => {
    if (e.target.id === "nHostIn" && e.key === "Enter") {
      e.preventDefault();
      const v = e.target.value.trim();
      if (v && !netForm.allowed_hosts.includes(v)) { netForm.allowed_hosts.push(v); renderNetwork(); }
    }
  });

  body.addEventListener("click", async (e) => {
    if (e.target.closest("#kAdd") || e.target.closest("#kAddEmpty")) { openAddKey(); return; }
    if (e.target.closest("#kDismiss")) { newSecret = null; renderKeys(); return; }
    const kReq = e.target.closest("#kReq");
    if (kReq) {
      const next = !(keysData && keysData.require_api_key != null ? keysData.require_api_key : ws.require_api_key);
      setSwitch(kReq, next);
      await saveWorkspace({ require_api_key: next });
      return;
    }
    const rev = e.target.closest("[data-revoke]");
    if (rev) {
      const id = rev.dataset.revoke, label = rev.dataset.label;
      if (!(await confirmDialog({ title: `Revoke “${label}”?`, message: "Any client using this key will immediately stop working.", ok: "Revoke", danger: true }))) return;
      try {
        await del(`/api/keys/${enc(id)}`);
        keysData = await get("/api/keys");
        poke();
        toast("Key revoked");
        renderKeys();
      } catch (err) { toast("Could not revoke: " + err.message, "err"); }
      return;
    }
    const rmHost = e.target.closest("[data-rm-host]");
    if (rmHost) { netForm.allowed_hosts.splice(+rmHost.dataset.rmHost, 1); renderNetwork(); return; }
    if (e.target.closest("#nHostAdd")) {
      const inp = $("#nHostIn", body);
      const v = inp ? inp.value.trim() : "";
      if (v && !netForm.allowed_hosts.includes(v)) { netForm.allowed_hosts.push(v); renderNetwork(); }
      return;
    }
    if (e.target.closest("#nReset")) { syncForms(); renderNetwork(); return; }
    if (e.target.closest("#nSave")) {
      const ep = Number(netForm.engine_port), up = Number(netForm.ui_port);
      if (!(ep >= 1 && ep <= 65535) || !(up >= 1 && up <= 65535)) { toast("Ports must be between 1 and 65535.", "err"); return; }
      const pendingHost = ($("#nHostIn", body)?.value || "").trim();
      if (pendingHost && !netForm.allowed_hosts.includes(pendingHost)) netForm.allowed_hosts.push(pendingHost);
      await saveWorkspace({ engine_port: ep, ui_port: up, allowed_hosts: netForm.allowed_hosts }, e.target.closest("#nSave"));
      return;
    }
    if (e.target.closest("#stTokClear")) { storeForm.hf_token = ""; hfTouched = true; await saveWorkspace({ hf_token: "" }); return; }
    if (e.target.closest("#stReset")) { syncForms(); renderStorage(); return; }
    if (e.target.closest("#stSave")) {
      const payload = { models_dir: storeForm.models_dir.trim(), session_cache_gb: Number(storeForm.session_cache_gb) || 0 };
      if (hfTouched) payload.hf_token = storeForm.hf_token.trim();
      await saveWorkspace(payload, e.target.closest("#stSave"));
    }
  });

  loadAll();

  return {
    update() { patchHtml($("#cfgBanner", root), serverDownBanner()); },
    route(r2) {
      if (r2.tab !== tab) { tab = r2.tab; if (tab !== "keys") newSecret = null; render(); }
      return true;
    },
    reload: loadAll,
    destroy() { alive = false; },
  };
}
