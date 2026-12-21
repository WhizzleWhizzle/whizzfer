// Hash routes: #/overview, #/deployments, #/deployments/<name>[/sessions|settings|logs], #/new, #/cluster, #/sessions,
// #/playground[/<deployment>], #/models, #/settings/keys|network|storage, #/system

export const NAV_OF = { overview: "overview", deployments: "deployments", deployment: "deployments", new: "deployments", cluster: "cluster", sessions: "sessions", playground: "playground", models: "models", settings: "settings", system: "system" };

export function parse(hash = location.hash) {
  let h = (hash || "").replace(/^#\/?/, "");
  let query = "";
  const qi = h.indexOf("?");
  if (qi >= 0) { query = h.slice(qi + 1); h = h.slice(0, qi); }
  const parts = h.split("/").filter(Boolean).map((p) => { try { return decodeURIComponent(p); } catch (e) { return p; } });
  const q = new URLSearchParams(query);
  const head = parts[0] || "overview";
  switch (head) {
    case "deployments":
      if (parts[1]) return { page: "deployment", name: parts[1], tab: ["sessions", "settings", "logs"].includes(parts[2]) ? parts[2] : "overview", q };
      return { page: "deployments", q };
    case "new": return { page: "new", q };
    case "cluster": return { page: "cluster", q };
    case "sessions": return { page: "sessions", q };
    case "playground": return { page: "playground", name: parts[1] || null, q };
    case "models": return { page: "models", q };
    case "settings": return { page: "settings", tab: ["keys", "network", "storage"].includes(parts[1]) ? parts[1] : "keys", q };
    case "system": return { page: "system", q };
    case "overview": return { page: "overview", q };
    default: return { page: "overview", q, unknown: true };
  }
}

export function href(page, ...parts) {
  return "#/" + [page, ...parts.filter((p) => p != null && p !== "")].map((p) => encodeURIComponent(p)).join("/");
}
export const depHref = (name, tab) => href("deployments", name, tab && tab !== "overview" ? tab : null);

export function go(h) { if (location.hash !== h) location.hash = h; }

export function start(onRoute) {
  window.addEventListener("hashchange", () => onRoute(parse()));
  if (!location.hash) history.replaceState(null, "", "#/overview");
  onRoute(parse());
}
