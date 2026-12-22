import { cleanup, computed, Image, keymap, mount, signal, Text, View } from "nsh";
import type { ImageAsset } from "nsh";
import { Button, Tooltip } from "nsh/base";
import { Application, Window, windowState } from "nsh/desktop";
import { ServerHost } from "whizzfer-native";
import overviewIcon from "./assets/icons/overview.svg";
import deploymentsIcon from "./assets/icons/deployments.svg";
import clusterIcon from "./assets/icons/cluster.svg";
import sessionsIcon from "./assets/icons/sessions.svg";
import playgroundIcon from "./assets/icons/playground.svg";
import modelsIcon from "./assets/icons/models.svg";
import settingsIcon from "./assets/icons/settings.svg";
import systemIcon from "./assets/icons/system.svg";
import sunIcon from "./assets/icons/sun.svg";
import moonIcon from "./assets/icons/moon.svg";
import appIcon from "./assets/icon.svg";
import sidebarIcon from "./assets/icons/sidebar.svg";
import arrowLeftIcon from "./assets/icons/arrow-left.svg";
import arrowRightIcon from "./assets/icons/arrow-right.svg";
import searchIcon from "./assets/icons/search.svg";
import plusIcon from "./assets/icons/plus.svg";
import winMinIcon from "./assets/icons/win-min.svg";
import winMaxIcon from "./assets/icons/win-max.svg";
import winRestoreIcon from "./assets/icons/win-restore.svg";
import winCloseIcon from "./assets/icons/win-close.svg";
import { ApiClient, OverviewResp, SchemaResp, SessionsResp } from "./src/api";
import {
  ConflictModal,
  recordTpsHistory,
  showToast,
  startDeploymentAction,
  stopDeploymentAction,
  ToastHost,
} from "./src/components/Shared";
import { CommandPalette, PaletteItem } from "./src/components/CommandPalette";
import { Banner, Btn, Dot, MeterBar, MeterSegment, PageEnter, TITLEBAR_H } from "./src/components/Ui";
import {
  depColor,
  depStateInfo,
  fmtGbNum,
  fmtNum,
  FONT_MONO,
  FONT_SANS,
  mixHex,
  MOTION,
  P,
  RADIUS,
  setThemeMode,
  shortGpu,
  TABULAR,
  themeMode,
} from "./src/theme";
import { ClusterView } from "./src/views/ClusterView";
import { DeploymentDetailView, DetailTab } from "./src/views/DeploymentDetailView";
import { DeploymentsView } from "./src/views/DeploymentsView";
import { ModelsView } from "./src/views/ModelsView";
import { NewDeploymentView } from "./src/views/NewDeploymentView";
import { OverviewView } from "./src/views/OverviewView";
import { PlaygroundView } from "./src/views/PlaygroundView";
import { SessionsView } from "./src/views/SessionsView";
import { SettingsTab, SettingsView } from "./src/views/SettingsView";
import { SystemView } from "./src/views/SystemView";

type PageId =
  | "overview"
  | "deployments"
  | "deployment"
  | "new"
  | "cluster"
  | "sessions"
  | "playground"
  | "models"
  | "settings"
  | "system";

const IS_MACOS = (() => {
  try {
    return typeof (ServerHost as any).osName === "function" && (ServerHost as any).osName() === "macos";
  } catch {
    return false;
  }
})();
const MOD_KEY = IS_MACOS ? "⌘" : "Ctrl+";

function startHostOnce(): { ok: boolean; url: string; error: string } {
  try {
    // 0 = the host's default port (8093, or WHIZZFER_UI_PORT for a dev/demo server).
    const raw = ServerHost.startBundledServer(0);
    const res = JSON.parse(raw || "{}");
    if (res.ok && res.url) {
      return { ok: true, url: res.url, error: "" };
    }
    return {
      ok: false,
      url: "http://127.0.0.1:8093",
      error: res.error || "Failed to start bundled Whizzfer server.",
    };
  } catch (e: any) {
    return { ok: false, url: "http://127.0.0.1:8093", error: String(e?.message || e) };
  }
}

export function WhizzferApp() {
  const initialHost = startHostOnce();

  const page = signal<PageId>("overview");
  const detailName = signal("");
  const detailTab = signal<DetailTab>("overview");
  const playgroundDep = signal("");
  const playgroundSessionId = signal("");
  const newVariantKey = signal("");
  const newDraftModel = signal("");
  const settingsTab = signal<SettingsTab>("keys");

  const apiUrl = signal(initialHost.url);
  const api = computed(() => new ApiClient(apiUrl()));
  const hostError = signal(initialHost.error);
  const serverError = signal("");

  const overview = signal<OverviewResp | null>(null);
  const schema = signal<SchemaResp | null>(null);
  const sessions = signal<SessionsResp | null>(null);

  function bootHost() {
    const res = startHostOnce();
    apiUrl.set(res.url);
    hostError.set(res.error);
    if (res.ok) setTimeout(() => pollTick(), 0);
  }

  function restartHost() {
    ServerHost.stopBundledServer();
    serverError.set("Restarting server…");
    setTimeout(() => {
      bootHost();
      refreshSchema();
      pollTick();
    }, 350);
  }

  async function refreshSchema() {
    try {
      const sc = await api().getSchema();
      schema.set(sc);
    } catch {
      // Server may still be warming up
    }
  }

  let polling = false;
  let lastSessPoll = 0;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  function scheduleNextPoll(fast: boolean) {
    if (disposed) return;
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(() => {
      pollTick();
    }, fast ? 1000 : 3000);
  }

  async function pollTick() {
    if (disposed || polling) return;
    polling = true;
    let fast = false;
    try {
      const ov = await api().getOverview();
      overview.set(ov);
      recordTpsHistory(ov);
      serverError.set("");
      if (hostError()) hostError.set("");

      const activeBusy = (ov.deployments || []).some((d) => {
        const s = depStateInfo(d);
        return s.key === "starting" || s.key === "stopping" || s.key === "live";
      });
      fast = activeBusy;

      if (!schema()) {
        refreshSchema();
      }

      const now = Date.now();
      if (
        now - lastSessPoll >= (activeBusy ? 2000 : 5000) ||
        page() === "sessions" ||
        page() === "playground"
      ) {
        lastSessPoll = now;
        try {
          sessions.set(await api().getSessions());
        } catch {
          // ignore
        }
      }
    } catch (e: any) {
      serverError.set(String(e?.message || "Connection refused"));
    } finally {
      polling = false;
      scheduleNextPoll(fast);
    }
  }

  setTimeout(() => {
    refreshSchema();
    pollTick();
  }, 0);

  const unsubQuit = Application.on("quit", () => {
    ServerHost.stopBundledServer();
  });

  cleanup(() => {
    disposed = true;
    if (pollTimer) clearTimeout(pollTimer);
    unsubQuit();
  });

  // Navigation with back/forward history (the top bar's arrows, Alt+Left / Alt+Right).
  type NavEntry = { page: PageId; detail: string };
  const navHistory = signal<NavEntry[]>([{ page: "overview", detail: "" }]);
  const navIndex = signal(0);
  const canBack = computed(() => navIndex() > 0);
  const canFwd = computed(() => navIndex() < navHistory().length - 1);

  function navigate(p: PageId) {
    const entry: NavEntry = { page: p, detail: p === "deployment" ? detailName() : "" };
    const cur = navHistory()[navIndex()];
    if (!cur || cur.page !== entry.page || cur.detail !== entry.detail) {
      const next = [...navHistory().slice(0, navIndex() + 1), entry].slice(-50);
      navHistory.set(next);
      navIndex.set(next.length - 1);
    }
    page.set(p);
  }

  function goHistory(delta: number) {
    const i = navIndex() + delta;
    const entry = navHistory()[i];
    if (!entry) return;
    navIndex.set(i);
    if (entry.page === "deployment") detailName.set(entry.detail);
    page.set(entry.page);
    setTimeout(() => pollTick(), 0);
  }

  function openDeployment(name: string, tab: DetailTab = "overview") {
    detailName.set(name);
    detailTab.set(tab);
    navigate("deployment");
  }

  function openPlayground(name: string, sessionId = "") {
    playgroundDep.set(name);
    playgroundSessionId.set(sessionId);
    navigate("playground");
  }

  function openNew(variantKey = "", draftModel = "") {
    newVariantKey.set(variantKey);
    newDraftModel.set(draftModel);
    navigate("new");
  }

  function openSettings(tab: SettingsTab = "keys") {
    settingsTab.set(tab);
    navigate("settings");
  }

  const allDeps = computed(() => overview()?.deployments ?? []);
  const servingDeps = computed(() => allDeps().filter((d) => depStateInfo(d).running));
  const servingNames = computed(() => overview()?.serving ?? []);
  const versionText = computed(() => {
    const raw = overview()?.version || "1.0.0";
    return raw.replace(/^whizzfer\s*/i, "");
  });
  const totalSessions = computed(() => overview()?.totals?.sessions ?? sessions()?.sessions.length ?? 0);

  function navActive(id: PageId): boolean {
    const cur = page();
    if (id === "deployments") return cur === "deployments" || cur === "deployment" || cur === "new";
    return cur === id;
  }

  function gpuMeterSegments(g: { mem_total_mb: number; mem_used_mb: number; allocations?: { deployment: string; mb: number }[] }): MeterSegment[] {
    const tot = g.mem_total_mb || 1;
    const names = servingNames();
    let allocated = 0;
    const segs: MeterSegment[] = [];
    for (const a of g.allocations ?? []) {
      if (a.mb <= 0) continue;
      allocated += a.mb;
      segs.push({ key: a.deployment, pct: (100 * a.mb) / tot, color: depColor(a.deployment, names) });
    }
    const other = Math.max(0, (g.mem_used_mb || 0) - allocated);
    if (other > 0) segs.push({ key: "__other", pct: (100 * other) / tot, color: P()["fg-3"] });
    return segs;
  }

  /** System memory split by deployment (same colours as the GPU bars), the rest as "other apps". */
  function ramMeterSegments(): MeterSegment[] {
    const r = overview()?.ram;
    if (!r || !r.total_mb) return [];
    const tot = r.total_mb;
    const names = servingNames();
    let allocated = 0;
    const segs: MeterSegment[] = [];
    for (const a of r.allocations ?? []) {
      if (a.mb <= 0) continue;
      allocated += a.mb;
      segs.push({ key: a.deployment, pct: (100 * a.mb) / tot, color: depColor(a.deployment, names) });
    }
    const other = Math.max(0, tot - r.free_mb - allocated);
    if (other > 0) segs.push({ key: "__other", pct: (100 * other) / tot, color: P()["fg-3"] });
    return segs;
  }

  // One chrome surface: a top bar merged with the sidebar; pages float in an inset, rounded canvas.
  const CANVAS_INSET = 8;
  const SIDEBAR_W = 240;
  const SIDEBAR_RAIL_W = 60;
  const TOP_CLUSTER_W = 180;

  const sidebarCollapsed = signal(false);
  const paletteOpen = signal(false);
  const sidebarW = computed(() => (sidebarCollapsed() ? SIDEBAR_RAIL_W : SIDEBAR_W));

  const serverOnline = computed(() => !serverError() && !hostError() && overview() != null);
  const serverPort = computed(() => overview()?.endpoint?.port ?? 8092);
  const hoverChrome = () => mixHex(P()["seg-active"], P()["bg-side"], 0.45);

  const PAGE_LABEL: Record<PageId, string> = {
    overview: "Overview",
    deployments: "Deployments",
    deployment: "Deployments",
    new: "Deployments",
    cluster: "Cluster",
    sessions: "Sessions",
    playground: "Playground",
    models: "Models",
    settings: "Settings",
    system: "System",
  };

  const crumbs = computed<{ label: string; to?: PageId; mono?: boolean }[]>(() => {
    const p = page();
    if (p === "deployment") return [{ label: "Deployments", to: "deployments" }, { label: detailName(), mono: true }];
    if (p === "new") return [{ label: "Deployments", to: "deployments" }, { label: "New deployment" }];
    return [{ label: "Whizzfer", to: p === "overview" ? undefined : "overview" }, { label: PAGE_LABEL[p] }];
  });

  // App-wide shortcuts (bound while the shell is mounted).
  keymap.bind({
    "mod+k": () => paletteOpen.set(!paletteOpen()),
    "mod+b": () => sidebarCollapsed.set(!sidebarCollapsed()),
    "alt+left": () => goHistory(-1),
    "alt+right": () => goHistory(1),
  });

  const paletteItems = computed<PaletteItem[]>(() => {
    const items: PaletteItem[] = [];
    const pages: [PageId, string][] = [
      ["overview", "Overview"],
      ["deployments", "Deployments"],
      ["cluster", "Cluster"],
      ["sessions", "Sessions"],
      ["playground", "Playground"],
      ["models", "Models"],
      ["settings", "Settings"],
      ["system", "System"],
    ];
    for (const [id, label] of pages) items.push({ id: `page:${id}`, label, group: "Go to", keywords: ["page", "open"], hint: "Page" });
    for (const d of allDeps()) {
      const s = depStateInfo(d);
      items.push({ id: `open:${d.name}`, label: d.name, group: "Deployments", keywords: [d.model_label || d.model], hint: s.label });
      if (s.running && s.key !== "starting" && s.key !== "stopping") {
        items.push({ id: `chat:${d.name}`, label: `Chat with ${d.name}`, group: "Deployments", keywords: ["playground"], hint: "Playground" });
        items.push({ id: `stop:${d.name}`, label: `Stop ${d.name}`, group: "Deployments", hint: "Action" });
      } else if (!s.running && d.installed) {
        items.push({ id: `start:${d.name}`, label: `Start ${d.name}`, group: "Deployments", keywords: ["run", "serve"], hint: "Action" });
      }
    }
    items.push({ id: "act:new", label: "New deployment", group: "Actions", keywords: ["create", "add"], hint: "Action" });
    items.push({ id: "act:copy-url", label: "Copy endpoint URL", group: "Actions", keywords: ["base url", "api"], hint: "Action" });
    items.push({
      id: "act:theme",
      label: themeMode() === "dark" ? "Switch to light theme" : "Switch to dark theme",
      group: "Actions",
      keywords: ["theme", "appearance", "dark", "light"],
      hint: "Appearance",
    });
    items.push({ id: "act:sidebar", label: sidebarCollapsed() ? "Expand sidebar" : "Collapse sidebar", group: "Actions", hint: `${MOD_KEY}B` });
    return items;
  });

  function runPalette(id: string) {
    paletteOpen.set(false);
    const [kind, arg] = [id.slice(0, id.indexOf(":")), id.slice(id.indexOf(":") + 1)];
    if (kind === "page") {
      if (arg === "settings") openSettings("keys");
      else navigate(arg as PageId);
    } else if (kind === "open") openDeployment(arg);
    else if (kind === "chat") openPlayground(arg);
    else if (kind === "start") startDeploymentAction(api(), arg, false, () => pollTick());
    else if (kind === "stop") stopDeploymentAction(api(), arg, () => pollTick());
    else if (id === "act:new") openNew();
    else if (id === "act:copy-url") {
      const ep = overview()?.endpoint;
      const url = ep?.urls?.[0]?.url || ep?.url || `http://127.0.0.1:${serverPort()}/v1`;
      ServerHost.copyText(url);
      showToast("Copied endpoint URL");
    } else if (id === "act:theme") setThemeMode(themeMode() === "dark" ? "light" : "dark");
    else if (id === "act:sidebar") sidebarCollapsed.set(!sidebarCollapsed());
    setTimeout(() => pollTick(), 0);
  }

  function ChromeTip(tip: { text: string }) {
    return (
      <Tooltip
        placement="bottom"
        offset={6}
        style={{
          paddingHorizontal: 8,
          paddingVertical: 4,
          borderRadius: RADIUS.sm,
          backgroundColor: P()["surface-3"],
          borderWidth: 1,
          borderColor: P()["line-strong"],
          boxShadow: P()["shadow-pop"],
        }}
      >
        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P().fg }}>{tip.text}</Text>
      </Tooltip>
    );
  }

  /** Compact caption button drawn by the app; the platform hit-tests it as the real one (snap layouts on maximize). */
  function WindowControlBtn(ctl: { control: "minimize" | "maximize" | "close"; icon: ImageAsset; label: string }) {
    const hovered = signal(false);
    const isClose = ctl.control === "close";
    return (
      <View
        desktop={{ windowControl: ctl.control }}
        accessibilityLabel={ctl.label}
        tooltip={<ChromeTip text={ctl.label} />}
        onMouseEnter={() => hovered.set(true)}
        onMouseLeave={() => hovered.set(false)}
        style={{
          width: 28,
          height: 26,
          borderRadius: RADIUS.sm,
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: hovered() ? (isClose ? "#C42B1C" : hoverChrome()) : "transparent",
          transitionProperty: "colors",
          transitionDuration: MOTION.dur_ms,
        }}
      >
        <Image
          src={ctl.icon}
          style={{ width: 14, height: 14, tintColor: hovered() && isClose ? "#FFFFFF" : P()["fg-2"] }}
        />
      </View>
    );
  }

  function ChromeIconBtn(btn: { icon: ImageAsset; label: string; onPress: () => void; disabled?: boolean; active?: boolean }) {
    return (
      <Button
        accessibilityLabel={btn.label}
        tooltip={<ChromeTip text={btn.label} />}
        disabled={btn.disabled}
        onPress={() => btn.onPress()}
        hoverStyle={{ backgroundColor: hoverChrome() }}
        activeStyle={{ opacity: 0.8 }}
        style={{
          width: 28,
          height: 26,
          borderRadius: RADIUS.sm,
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: btn.active ? hoverChrome() : "transparent",
          opacity: btn.disabled ? 0.35 : 1,
          transitionProperty: "colors, opacity",
          transitionDuration: MOTION.dur_ms,
        }}
      >
        <Image src={btn.icon} style={{ width: 14, height: 14, tintColor: P()["fg-2"] }} />
      </Button>
    );
  }

  function NavBtn(navProps: { id: PageId; label: string; icon: ImageAsset; count?: number }) {
    const active = () => navActive(navProps.id);
    return (
      <Button
        accessibilityLabel={navProps.label}
        onPress={() => {
          if (navProps.id === "settings") openSettings(settingsTab());
          else navigate(navProps.id);
          setTimeout(() => pollTick(), 0);
        }}
        hoverStyle={{ backgroundColor: active() ? P()["seg-active"] : hoverChrome() }}
        activeStyle={{ opacity: 0.85 }}
        style={{
          flexDirection: "row",
          alignItems: "center",
          justifyContent: sidebarCollapsed() ? "center" : "space-between",
          height: 34,
          paddingHorizontal: sidebarCollapsed() ? 0 : 10,
          borderRadius: RADIUS.md,
          borderWidth: 1,
          borderColor: active() ? P().line : "transparent",
          backgroundColor: active() ? P()["seg-active"] : "transparent",
          boxShadow: active() ? P()["shadow-card"] : undefined,
          transitionProperty: "colors",
          transitionDuration: MOTION.dur_ms,
        }}
      >
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10, minWidth: 0, flexShrink: 1 }}>
          <Image
            src={navProps.icon}
            style={{ width: 16, height: 16, tintColor: active() ? P().accent : P()["fg-3"], flexShrink: 0 }}
          />
          <If when={!sidebarCollapsed()}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, letterSpacing: -0.05, color: active() ? P().fg : P()["fg-2"] }}>
              {navProps.label}
            </Text>
          </If>
        </View>
        <If when={!sidebarCollapsed() && navProps.count != null && navProps.count > 0}>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: active() ? P()["fg-2"] : P()["fg-3"], fontVariant: TABULAR }}>
            {String(navProps.count ?? 0)}
          </Text>
        </If>
      </Button>
    );
  }

  function NavGroupLabel(labelProps: { text: string }) {
    return (
      <If
        when={!sidebarCollapsed()}
        else={<View style={{ height: 1, marginHorizontal: 12, marginVertical: 8, backgroundColor: P().line }} />}
      >
        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"], paddingHorizontal: 11, paddingTop: 4, paddingBottom: 6 }}>
          {labelProps.text}
        </Text>
      </If>
    );
  }

  return (
    <View style={{ flex: 1, backgroundColor: P()["bg-side"] }}>
      {/* Top bar: window chrome merged with the sidebar (drag handle, history, search, breadcrumb, status) */}
      <View
        desktop={{ windowDrag: true }}
        style={{ height: TITLEBAR_H, flexDirection: "row", alignItems: "center", flexShrink: 0 }}
      >
        <View
          style={{
            width: Math.max(sidebarW(), IS_MACOS ? TOP_CLUSTER_W + 66 : TOP_CLUSTER_W),
            paddingLeft: IS_MACOS ? 78 : 12,
            flexDirection: "row",
            alignItems: "center",
            gap: 2,
            flexShrink: 0,
          }}
        >
          <Button
            accessibilityLabel="Whizzfer home"
            onPress={() => navigate("overview")}
            hoverStyle={{ backgroundColor: hoverChrome() }}
            style={{ height: 26, paddingHorizontal: 3, borderRadius: RADIUS.sm, justifyContent: "center", marginRight: 6 }}
          >
            <Image src={appIcon} style={{ width: 20, height: 20, borderRadius: 5 }} />
          </Button>
          <ChromeIconBtn
            icon={sidebarIcon}
            label={sidebarCollapsed() ? "Expand sidebar" : "Collapse sidebar"}
            onPress={() => sidebarCollapsed.set(!sidebarCollapsed())}
          />
          <ChromeIconBtn icon={arrowLeftIcon} label="Back" disabled={!canBack()} onPress={() => goHistory(-1)} />
          <ChromeIconBtn icon={arrowRightIcon} label="Forward" disabled={!canFwd()} onPress={() => goHistory(1)} />
          <ChromeIconBtn icon={searchIcon} label={`Search (${MOD_KEY}K)`} active={paletteOpen()} onPress={() => paletteOpen.set(true)} />
        </View>

        {/* Breadcrumb, aligned with the canvas content */}
        <View style={{ flex: 1, minWidth: 0, flexDirection: "row", alignItems: "center", gap: 8, paddingLeft: sidebarCollapsed() ? 8 : 25 }}>
          <Each of={crumbs()} key={(c) => `${c.label}:${c.to ?? ""}`}>
            {(c, i) => (
              <View style={{ flexDirection: "row", alignItems: "center", gap: 8, minWidth: 0 }}>
                <If when={i() > 0}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-4"] }}>/</Text>
                </If>
                <If
                  when={Boolean(c().to)}
                  else={
                    <Text
                      style={{
                        fontFamily: c().mono ? FONT_MONO : FONT_SANS,
                        fontSize: 13,
                        fontWeight: 500,
                        color: P().fg,
                        numberOfLines: 1,
                      }}
                    >
                      {c().label}
                    </Text>
                  }
                >
                  <Button
                    onPress={() => navigate(c().to!)}
                    hoverStyle={{ backgroundColor: hoverChrome() }}
                    style={{ paddingHorizontal: 6, marginHorizontal: -6, height: 26, borderRadius: RADIUS.sm, justifyContent: "center" }}
                  >
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-2"] }}>{c().label}</Text>
                  </Button>
                </If>
              </View>
            )}
          </Each>
        </View>

        {/* Server status + app-drawn compact window controls */}
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10, paddingRight: 8, flexShrink: 0 }}>
          <View
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 6,
              height: 24,
              paddingHorizontal: 9,
              borderRadius: 12,
              borderWidth: 1,
              borderColor: P().line,
            }}
          >
            <Dot kind={serverOnline() ? "ok" : overview() ? "err" : "warn"} size={6} />
            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-2"], fontVariant: TABULAR }}>
              {serverOnline() ? `Online · ${serverPort()}` : overview() ? "Offline" : "Connecting…"}
            </Text>
            <View style={{ width: 1, height: 12, backgroundColor: P().line }} />
            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR }}>
              {`v${versionText()}`}
            </Text>
          </View>
          <ChromeIconBtn
            icon={themeMode() === "dark" ? sunIcon : moonIcon}
            label={themeMode() === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            onPress={() => setThemeMode(themeMode() === "dark" ? "light" : "dark")}
          />
          <If when={!IS_MACOS}>
            <View style={{ width: 1, height: 16, backgroundColor: P().line, marginHorizontal: 2 }} />
            <View style={{ flexDirection: "row", alignItems: "center", gap: 2 }}>
              <WindowControlBtn control="minimize" icon={winMinIcon} label="Minimize" />
              <WindowControlBtn
                control="maximize"
                icon={windowState()?.mode === "maximized" ? winRestoreIcon : winMaxIcon}
                label={windowState()?.mode === "maximized" ? "Restore" : "Maximize"}
              />
              <WindowControlBtn control="close" icon={winCloseIcon} label="Close" />
            </View>
          </If>
        </View>
      </View>

      <View style={{ flex: 1, flexDirection: "row", minHeight: 0 }}>
        {/* Sidebar: part of the chrome, no borders; collapses to an icon rail */}
        <View
          style={{
            width: sidebarW(),
            paddingLeft: 10,
            paddingRight: CANVAS_INSET,
            paddingTop: 4,
            paddingBottom: 12,
            justifyContent: "space-between",
            gap: 12,
            flexShrink: 0,
          }}
        >
          <View style={{ gap: 16 }}>
            <Button
              accessibilityLabel="New deployment"
              onPress={() => openNew()}
              hoverStyle={{ backgroundColor: P()["seg-active"] }}
              activeStyle={{ opacity: 0.85 }}
              style={{
                height: 36,
                flexDirection: "row",
                alignItems: "center",
                justifyContent: sidebarCollapsed() ? "center" : "flex-start",
                gap: 10,
                paddingHorizontal: sidebarCollapsed() ? 0 : 10,
                borderRadius: RADIUS.md,
                borderWidth: 1,
                borderColor: P().line,
                backgroundColor: mixHex(P()["seg-active"], P()["bg-side"], 0.55),
                boxShadow: P()["shadow-card"],
                transitionProperty: "colors",
                transitionDuration: MOTION.dur_ms,
              }}
            >
              <Image src={plusIcon} style={{ width: 16, height: 16, tintColor: P().fg }} />
              <If when={!sidebarCollapsed()}>
                <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 500, color: P().fg }}>New deployment</Text>
              </If>
            </Button>

            <View style={{ gap: 2 }}>
              <NavBtn id="overview" label="Overview" icon={overviewIcon} />
              <NavBtn id="deployments" label="Deployments" icon={deploymentsIcon} count={overview() ? allDeps().length : undefined} />
              <NavBtn id="cluster" label="Cluster" icon={clusterIcon} count={(overview()?.cluster?.node_count ?? 0) > 0 ? (overview()!.cluster!.online_count ?? overview()!.cluster!.online_nodes ?? 0) : undefined} />
              <NavBtn id="sessions" label="Sessions" icon={sessionsIcon} count={totalSessions() > 0 ? totalSessions() : undefined} />
              <NavBtn id="playground" label="Playground" icon={playgroundIcon} />
            </View>

            <View style={{ gap: 2 }}>
              <NavGroupLabel text="Library" />
              <NavBtn id="models" label="Models" icon={modelsIcon} />
            </View>
          </View>

          <View style={{ gap: 12 }}>
            {/* Live deployments, only while something is serving */}
            <If when={servingDeps().length > 0 && !sidebarCollapsed()}>
              <View style={{ gap: 2 }}>
                <NavGroupLabel text="Serving" />
                <Each of={servingDeps()} key={(d) => d.name}>
                  {(d) => {
                    const s = () => depStateInfo(d());
                    const rt = () =>
                      s().key === "live"
                        ? `${fmtNum(d().status.decode_tps ?? 0, 0)} tok/s`
                        : s().key === "idle"
                        ? "Idle"
                        : `${s().label}…`;
                    return (
                      <Button
                        onPress={() => openDeployment(d().name)}
                        hoverStyle={{ backgroundColor: hoverChrome() }}
                        style={{
                          flexDirection: "row",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 8,
                          paddingHorizontal: 11,
                          height: 30,
                          borderRadius: RADIUS.md,
                          transitionProperty: "colors",
                          transitionDuration: MOTION.dur_ms,
                        }}
                      >
                        <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flex: 1, minWidth: 0 }}>
                          <View style={{ width: 16, alignItems: "center" }}>
                            <Dot kind={s().dot} size={7} />
                          </View>
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg, numberOfLines: 1, flexShrink: 1 }}>
                            {d().name}
                          </Text>
                        </View>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
                          {rt()}
                        </Text>
                      </Button>
                    );
                  }}
                </Each>
              </View>
            </If>

            {/* Hardware meters: the one place GPU and memory usage lives (click for the System page) */}
            <If
              when={
                !sidebarCollapsed() &&
                ((overview()?.gpus?.length ?? 0) > 0 || Boolean(overview()?.ram?.total_mb))
              }
            >
              <View style={{ gap: 2 }}>
                <NavGroupLabel text="Hardware" />
                <Button
                  accessibilityLabel="Hardware details"
                  onPress={() => navigate("system")}
                  hoverStyle={{ backgroundColor: hoverChrome() }}
                  style={{
                    gap: 10,
                    paddingHorizontal: 11,
                    paddingVertical: 8,
                    borderRadius: RADIUS.md,
                    transitionProperty: "colors",
                    transitionDuration: MOTION.dur_ms,
                  }}
                >
                  <Each of={overview()?.gpus ?? []} key={(g) => String(g.index)}>
                    {(g) => (
                      <MeterBar
                        label={g().unified ? `${shortGpu(g().name)} · Wired` : shortGpu(g().name)}
                        rightText={
                          g().unified
                            ? `${fmtGbNum(g().mem_used_mb)} / ${fmtGbNum(g().wired_limit_mb && g().wired_limit_mb! > 0 ? g().wired_limit_mb! : g().mem_total_mb)} GB`
                            : `${fmtGbNum(g().mem_used_mb)} / ${fmtGbNum(g().mem_total_mb)} GB`
                        }
                        subText={
                          g().unified && (g().system_ram_mb ?? overview()?.ram?.total_mb)
                            ? `${fmtGbNum(g().system_ram_mb ?? overview()!.ram!.total_mb)} GB unified memory`
                            : undefined
                        }
                        segments={gpuMeterSegments(g())}
                        height={4}
                      />
                    )}
                  </Each>
                  <If when={!overview()?.gpus?.[0]?.unified && Boolean(overview()?.ram?.total_mb)}>
                    <MeterBar
                      label="Memory"
                      rightText={`${fmtGbNum(overview()!.ram!.total_mb - overview()!.ram!.free_mb)} / ${fmtGbNum(overview()!.ram!.total_mb)} GB`}
                      segments={ramMeterSegments()}
                      height={4}
                    />
                  </If>
                </Button>
              </View>
            </If>

            <View style={{ gap: 2 }}>
              <NavBtn id="settings" label="Settings" icon={settingsIcon} />
              <NavBtn id="system" label="System" icon={systemIcon} />
            </View>
          </View>
        </View>

        {/* Main canvas: inset, rounded, lifted off the chrome */}
        <View
          style={{
            flex: 1,
            minWidth: 0,
            marginRight: CANVAS_INSET,
            marginBottom: CANVAS_INSET,
            borderRadius: RADIUS.lg,
            borderWidth: 1,
            borderColor: P().line,
            overflow: "hidden",
            boxShadow: P()["shadow-card"],
            backgroundColor: P().bg,
            backgroundImage: `linear-gradient(180deg, ${P().wash} 0%, transparent 42%)`,
          }}
        >
        <If when={Boolean(hostError())}>
          <View style={{ padding: 12, borderBottomWidth: 1, borderColor: P().line }}>
            <Banner
              tone="err"
              text={`Bundled server error: ${hostError()}`}
              right={<Btn label="Retry" variant="secondary" compact={true} onPress={bootHost} />}
            />
          </View>
        </If>

        <If when={page() === "overview"}>
          <PageEnter>
          <OverviewView
            api={api}
            ov={overview}
            schema={schema}
            sessions={sessions}
            serverError={serverError}
            onRefresh={() => pollTick()}
            onNavigate={(p) => {
              if (p === "new") openNew();
              else if (p === "settings") openSettings("keys");
              else navigate(p);
            }}
            onOpenDeployment={(n, tab) => openDeployment(n, tab ?? "overview")}
            onChatDeployment={(n) => openPlayground(n)}
            onOpenSettingsTab={(t) => openSettings(t)}
          />
          </PageEnter>
        </If>

        <If when={page() === "deployments"}>
          <PageEnter>
          <DeploymentsView
            api={api}
            ov={overview}
            schema={schema}
            serverError={serverError}
            onRefresh={() => pollTick()}
            onNew={() => openNew()}
            onModels={() => navigate("models")}
            onOpenDeployment={(n, tab) => openDeployment(n, tab ?? "overview")}
            onChatDeployment={(n) => openPlayground(n)}
          />
          </PageEnter>
        </If>

        <If when={page() === "deployment"}>
          <PageEnter>
          <DeploymentDetailView
            api={api}
            name={detailName}
            initialTab={detailTab()}
            ov={overview}
            schema={schema}
            sessions={sessions}
            sidebarCollapsed={sidebarCollapsed}
            onBack={() => navigate("deployments")}
            onRefresh={() => pollTick()}
            onRenamed={(next) => detailName.set(next)}
            onDeleted={() => navigate("deployments")}
            onChat={(n) => openPlayground(n)}
          />
          </PageEnter>
        </If>

        <If when={page() === "new"}>
          <PageEnter>
          <NewDeploymentView
            api={api}
            ov={overview}
            schema={schema}
            preselectVariantKey={newVariantKey()}
            initialMlxDraft={newDraftModel()}
            onCancel={() => navigate("deployments")}
            onModels={() => navigate("models")}
            onCluster={() => navigate("cluster")}
            onCreated={(name) => openDeployment(name, "overview")}
            onRefresh={() => pollTick()}
          />
          </PageEnter>
        </If>

        <If when={page() === "cluster"}>
          <PageEnter>
          <ClusterView
            api={api}
            onNewClusterDeployment={() => openNew("mlx-cluster:")}
            onOpenDeployment={(n) => openDeployment(n, "overview")}
            onRefreshOverview={() => pollTick()}
          />
          </PageEnter>
        </If>

        <If when={page() === "sessions"}>
          <PageEnter>
          <SessionsView
            ov={overview}
            sessions={sessions}
            onOpenPlayground={(dep, sid) => openPlayground(dep, sid || "")}
          />
          </PageEnter>
        </If>

        <If when={page() === "playground"}>
          <PageEnter>
          <PlaygroundView
            api={api}
            ov={overview}
            sessions={sessions}
            initialDeployment={playgroundDep()}
            initialSessionId={playgroundSessionId()}
            onRefresh={() => pollTick()}
          />
          </PageEnter>
        </If>

        <If when={page() === "models"}>
          <PageEnter>
          <ModelsView
            api={api}
            ov={overview}
            onDeployVariant={(key, draft) => openNew(key, draft || "")}
            onChangeStorage={() => openSettings("storage")}
            onRefreshOverview={() => pollTick()}
          />
          </PageEnter>
        </If>

        <If when={page() === "settings"}>
          <PageEnter>
          <SettingsView
            api={api}
            initialTab={settingsTab()}
            onRefreshOverview={() => pollTick()}
            onOpenCluster={() => navigate("cluster")}
          />
          </PageEnter>
        </If>

        <If when={page() === "system"}>
          <PageEnter>
          <SystemView
            api={api}
            ov={overview}
            onRestartHost={restartHost}
          />
          </PageEnter>
        </If>
        </View>
      </View>

      <CommandPalette
        open={paletteOpen()}
        items={paletteItems()}
        onSelect={runPalette}
        onClose={() => paletteOpen.set(false)}
      />
      <ConflictModal api={api} onAfter={() => pollTick()} />
      <ToastHost />
    </View>
  );
}

setThemeMode("dark");

mount(() => (
  <Window
    id="main"
    title="Whizzfer"
    // Native traffic lights on macOS; app-drawn compact window controls on Windows/Linux.
    titleBar={{ style: "hidden", height: TITLEBAR_H, controls: IS_MACOS ? "system" : "app" }}
    defaultSize={{ width: 1380, height: 860 }}
    minSize={{ width: 1080, height: 680 }}
    defaultPosition="center"
    restoreBounds={true}
    onClosePress={() => {
      ServerHost.stopBundledServer();
    }}
  >
    {WhizzferApp}
  </Window>
));
