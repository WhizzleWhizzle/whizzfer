// Deployments list: model + engine + settings under one name; serving ones with placement, stopped ones with why.
import { state, poke } from "../store.js";
import { esc, icon, seg, depState, patchHtml, emptyState, $, loadingState } from "../components.js";
import { depRow, bindDepRows, frame, serverDownBanner } from "./shared.js";

let filter = "all", query = "";

export function mount(root) {
  root.innerHTML = frame({
    top: `<h1>Deployments</h1><span class="sp"></span><a class="btn primary" href="#/new">${icon("plus")}New deployment</a>`,
    body: `<div class="page-head"><div><h2>Deployments</h2><p>A deployment is a model, the engine that runs it and its settings, served under one name. Several can run at once when the GPUs have room. Clients pick one by sending its name as <span class="mono">model</span>.</p></div></div>
      <div id="dlBanner"></div>
      <div class="toolbar"><div id="dlSeg"></div><span class="sp"></span>
        <div class="input-group" style="width:220px;height:30px">${icon("search", "sm faint")}<input id="dlQ" placeholder="Filter deployments" value="${esc(query)}" aria-label="Filter deployments"></div></div>
      <div class="panel"><div class="dep-head"><span>Deployment</span><span>Placement</span><span style="text-align:right">Decode</span><span style="text-align:right">Sessions</span><span></span></div><div class="deps" id="dlRows">${loadingState()}</div></div>`,
  });
  $("#dlSeg", root).addEventListener("click", (e) => { const b = e.target.closest("[data-v]"); if (b) { filter = b.dataset.v; update(state.overview); } });
  $("#dlQ", root).addEventListener("input", (e) => { query = e.target.value.trim().toLowerCase(); update(state.overview); });
  bindDepRows($("#dlRows", root), () => poke());

  function update(ov) {
    patchHtml($("#dlBanner", root), serverDownBanner());
    if (!ov) return;
    const deps = ov.deployments || [];
    const run = deps.filter((d) => depState(d).running), stop = deps.filter((d) => !depState(d).running);
    patchHtml($("#dlSeg", root), seg([{ value: "all", label: "All", count: deps.length }, { value: "serving", label: "Serving", count: run.length }, { value: "stopped", label: "Stopped", count: stop.length }], filter));
    let list = filter === "serving" ? run : filter === "stopped" ? stop : deps;
    if (query) list = list.filter((d) => [d.name, d.model, d.model_label, d.variant_label, d.engine_label].join(" ").toLowerCase().includes(query));
    let html;
    if (!deps.length) html = emptyState({ icon: "rocket", title: "No deployments yet", desc: "Pick an installed model, give it a name and choose its settings. Clients then send that name as <span class=\"mono\">model</span>.", actions: `<a class="btn primary" href="#/new">${icon("plus")}New deployment</a><a class="btn secondary" href="#/models">Browse models</a>` });
    else if (!list.length) html = emptyState({ icon: "search", title: query ? "No deployments match" : filter === "serving" ? "Nothing serving" : "Nothing stopped", desc: query ? "Try another name or model." : filter === "serving" ? "Start a deployment to serve it on the endpoint." : "Every deployment is running.", sm: true });
    else html = list.map((d) => depRow(d, ov)).join("");
    patchHtml($("#dlRows", root), html);
  }
  return { update };
}
