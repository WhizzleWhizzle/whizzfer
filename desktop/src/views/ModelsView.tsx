import { cleanup, computed, Scroll, signal, Text, View } from "nsh";
import { Input } from "nsh/base";
import { ServerHost } from "whizzfer-native";
import {
  ApiClient,
  DownloadJob,
  LibraryAddon,
  LibraryVariant,
  MlxModelInfo,
  ModelsLibraryResp,
  OverviewResp,
} from "../api";
import { showToast } from "../components/Shared";
import {
  Badge,
  Banner,
  Btn,
  Dot,
  EmptyState,
  MeterBar,
  PageTop,
  Panel,
  SectionTitle,
  Segmented,
} from "../components/Ui";
import {
  fmtBytes,
  fmtDuration,
  fmtGbNum,
  fmtNum,
  fmtSpeed,
  FONT_MONO,
  FONT_SANS,
  P,
  RADIUS,
  shortGpu,
  TABULAR,
} from "../theme";

type LibFilter = "all" | "installed" | "available";
type PlatformTab = "mlx" | "cuda";

function isActiveDownload(dl: DownloadJob | null | undefined): boolean {
  if (!dl) return false;
  const st = dl.status || dl.state || "";
  return st === "downloading" || st === "preparing" || st === "queued" || st === "running";
}

function dlPct(dl: DownloadJob): number {
  if (dl.progress != null) {
    return Math.max(0, Math.min(100, Math.round(dl.progress <= 1 && !dl.percent ? dl.progress * 100 : dl.progress)));
  }
  if (dl.percent != null) return Math.max(0, Math.min(100, Math.round(dl.percent)));
  const done = dl.downloaded_bytes ?? dl.bytes ?? 0;
  const tot = dl.total_bytes ?? 0;
  if (tot > 0) return Math.max(0, Math.min(100, Math.round((100 * done) / tot)));
  return 0;
}

function isMlxInstalled(m: MlxModelInfo): boolean {
  if (m.installed === true) return true;
  if (m.installed === false) return false;
  return m.source === "models_dir" || m.source === "hf_cache";
}

function formatDraftFor(v: string[] | string | null | undefined): string {
  if (!v) return "";
  if (Array.isArray(v)) return v.join(", ");
  return String(v);
}

export function ModelsView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  onDeployVariant: (variantKey: string, draftModel?: string) => void;
  onChangeStorage: () => void;
  onRefreshOverview: () => void;
}) {
  const library = signal<ModelsLibraryResp | null>(null);
  const loadErr = signal("");
  const actionMsg = signal("");
  const actionErr = signal("");
  const filter = signal<LibFilter>("all");
  const query = signal("");
  const platformTab = signal<PlatformTab | null>(null);
  const mlxRepoInput = signal("");
  const mlxDownloading = signal(false);

  async function load() {
    try {
      const data = await props.api().getModels();
      library.set(data);
      loadErr.set("");
    } catch (e: any) {
      loadErr.set(String(e?.message || e));
    }
  }

  setTimeout(load, 0);

  const isDarwin = computed(() => {
    const plat = library()?.platform;
    if (plat === "darwin") return true;
    const g0 = (library()?.hardware.gpus ?? props.ov()?.gpus ?? [])[0];
    return Boolean(g0?.unified);
  });

  const activePlatform = computed<PlatformTab>(() => {
    const explicit = platformTab();
    if (explicit) return explicit;
    return isDarwin() ? "mlx" : "cuda";
  });

  const hasDl = computed(() => {
    if ((library()?.mlx_models ?? []).some((m) => isActiveDownload(m.download))) return true;
    for (const f of library()?.families ?? []) {
      for (const m of f.models ?? []) {
        if (m.variants.some((v) => isActiveDownload(v.download))) return true;
        if (m.addons.some((a) => isActiveDownload(a.download))) return true;
      }
    }
    return false;
  });

  const poll = setInterval(() => {
    if (hasDl()) load();
  }, 1500);
  cleanup(() => clearInterval(poll));

  const mlxAll = computed(() => library()?.mlx_models ?? []);

  const mlxCounts = computed(() => {
    let total = 0;
    let inst = 0;
    for (const m of mlxAll()) {
      total++;
      if (isMlxInstalled(m)) inst++;
    }
    return { total, inst, avail: Math.max(0, total - inst) };
  });

  const cudaCounts = computed(() => {
    let total = 0;
    let inst = 0;
    for (const f of library()?.families ?? []) {
      for (const m of f.models ?? []) {
        for (const v of m.variants ?? []) {
          total++;
          if (v.installed) inst++;
        }
      }
    }
    return { total, inst, avail: Math.max(0, total - inst) };
  });

  const activeCounts = computed(() => (activePlatform() === "mlx" ? mlxCounts() : cudaCounts()));

  const filteredMlx = computed(() => {
    const f = filter();
    const q = query().trim().toLowerCase();
    return mlxAll().filter((m) => {
      const inst = isMlxInstalled(m);
      if (f === "installed" && !inst) return false;
      if (f === "available" && inst) return false;
      if (!q) return true;
      return [
        m.label,
        m.name,
        m.repo_id,
        m.family,
        m.publisher,
        m.params,
        m.description,
        m.model_type,
        m.role,
        ...(m.modalities || []),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  });

  const filteredFamilies = computed(() => {
    const f = filter();
    const q = query().trim().toLowerCase();
    const out: {
      id: string;
      label: string;
      models: {
        id: string;
        label: string;
        meta: string;
        description: string;
        variants: LibraryVariant[];
        addons: LibraryAddon[];
      }[];
    }[] = [];

    for (const fam of library()?.families ?? []) {
      const models = [];
      for (const m of fam.models ?? []) {
        const variants = m.variants.filter((v) => {
          if (f === "installed" && !v.installed) return false;
          if (f === "available" && v.installed) return false;
          if (!q) return true;
          return [fam.label, m.label, m.publisher, v.label, v.format, ...v.engines.map((e) => e.label)]
            .join(" ")
            .toLowerCase()
            .includes(q);
        });
        const addons =
          f === "available"
            ? m.addons.filter((a) => !a.installed)
            : f === "installed"
            ? m.addons.filter((a) => a.installed)
            : m.addons;
        if (variants.length === 0) continue;
        const meta = [m.publisher || fam.publisher, m.license, m.params, (m.modalities || []).join(" + ")]
          .filter(Boolean)
          .join(" · ");
        models.push({ id: m.id, label: m.label, meta, description: m.description, variants, addons });
      }
      if (models.length > 0) out.push({ id: fam.id, label: fam.label, models });
    }
    return out;
  });

  async function addFromFolder() {
    const picked = ServerHost.pickFolder("Select folder containing model files", library()?.hardware.models_dir || "");
    if (!picked) return;
    actionMsg.set("");
    actionErr.set("");
    try {
      const res = await props.api().addModelsFolder(picked);
      if (res.registered.length > 0) {
        showToast(`Added ${res.registered.length} model${res.registered.length === 1 ? "" : "s"}`);
        actionMsg.set(`Registered ${res.registered.join(", ")}.`);
      } else if (res.found.length > 0) {
        actionErr.set(`Found files, but incomplete: ${res.found.map((x) => `${x.label}: ${x.problems.join(", ")}`).join("; ")}`);
      } else {
        actionErr.set("No supported model files were found in that folder.");
      }
      await load();
      props.onRefreshOverview();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function startDownload(v: LibraryVariant) {
    let dest = library()?.hardware.models_dir || "";
    if (!dest) {
      const suggested = ServerHost.defaultModelsDir();
      dest = ServerHost.pickFolder("Choose models folder for download", suggested);
      if (!dest) return;
    }
    actionMsg.set("");
    actionErr.set("");
    try {
      await props.api().startDownload({ variant: v.key, dest_dir: dest });
      showToast(`Downloading ${v.label}`);
      await load();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function startMlxRepoDownload(repoOverride?: string) {
    const repo = (repoOverride ?? mlxRepoInput()).trim();
    if (!repo) {
      actionErr.set("Enter a Hugging Face repo ID (e.g. mlx-community/Qwen3.5-9B-MLX-4bit).");
      return;
    }
    actionMsg.set("");
    actionErr.set("");
    mlxDownloading.set(true);
    try {
      await props.api().startDownload({ repo_id: repo, dest_dir: library()?.hardware.models_dir || undefined });
      showToast(`Downloading ${repo}`);
      if (!repoOverride) mlxRepoInput.set("");
      await load();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    } finally {
      mlxDownloading.set(false);
    }
  }

  async function removeMlxModel(key: string) {
    try {
      await props.api().deleteMlxModel(key);
      showToast("Removed from list");
      await load();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function cancelDownload(key: string, addonId?: string, repoId?: string) {
    try {
      await props.api().cancelDownload(key, addonId, repoId);
      showToast("Download cancelled");
      await load();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  async function changeModelsFolder() {
    const picked = ServerHost.pickFolder("Select default models folder", library()?.hardware.models_dir || "");
    if (!picked) return;
    try {
      await props.api().saveWorkspace({ models_dir: picked });
      showToast("Updated models folder");
      await load();
    } catch (e: any) {
      actionErr.set(String(e?.message || e));
    }
  }

  const gpus = computed(() => library()?.hardware.gpus ?? props.ov()?.gpus ?? []);
  const gpu0 = computed(() => gpus()[0] ?? null);
  const gpuTotMb = computed(() => gpus().reduce((a, g) => a + (g.mem_total_mb || 0), 0));
  const gpuNames = computed(() => gpus().map((g) => shortGpu(g.name)).join(" + "));
  const ram = computed(() => library()?.hardware.ram ?? props.ov()?.ram ?? null);
  const clusterHw = computed(() => library()?.hardware.cluster ?? props.ov()?.cluster ?? null);
  const modelsDir = computed(() => library()?.hardware.models_dir || "");
  const freeMb = computed(() => library()?.hardware.models_dir_free_mb ?? null);
  const hfCacheDir = computed(() => library()?.hardware.hf_cache_dir || "");
  const hfFreeMb = computed(() => library()?.hardware.hf_cache_free_mb ?? null);

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      <PageTop
        title="Models"
        right={<Btn label="Add from folder" variant="secondary" onPress={addFromFolder} />}
      />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <SectionTitle
            title=""
            desc={
              isDarwin()
                ? "Curated Apple Silicon MLX models, Hugging Face cache, and local folders, checked against your wired memory budget and cluster."
                : "Supported models and their variants, checked against this machine. Installed variants can be deployed as many times as you need."
            }
          />

          <If when={Boolean(loadErr())}>
            <Banner tone="err" text={loadErr()} />
          </If>
          <If when={Boolean(actionMsg())}>
            <Banner tone="ok" text={actionMsg()} />
          </If>
          <If when={Boolean(actionErr())}>
            <Banner tone="err" text={actionErr()} />
          </If>

          {/* Machine summary bar */}
          <Panel>
            <If
              when={isDarwin()}
              else={
                <View style={{ flexDirection: "row", alignItems: "center" }}>
                  <View style={{ flex: 1.1, paddingHorizontal: 16, paddingVertical: 12, gap: 2, borderRightWidth: 1, borderColor: P().line }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>GPU memory</Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg, fontVariant: TABULAR, numberOfLines: 1 }}>
                      {gpuTotMb() > 0 ? `${fmtGbNum(gpuTotMb())} GB${gpuNames() ? ` · ${gpuNames()}` : ""}` : "—"}
                    </Text>
                  </View>
                  <View style={{ flex: 0.65, paddingHorizontal: 16, paddingVertical: 12, gap: 2, borderRightWidth: 1, borderColor: P().line }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>System memory</Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg, fontVariant: TABULAR }}>
                      {ram()?.total_mb ? `${fmtGbNum(ram()!.total_mb)} GB` : "—"}
                    </Text>
                  </View>
                  <View style={{ flex: 1.6, paddingHorizontal: 16, paddingVertical: 12, gap: 2, minWidth: 0 }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Models folder</Text>
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                      <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg, numberOfLines: 1, flexShrink: 1 }}>
                        {modelsDir() || "Not set"}
                      </Text>
                      <If when={freeMb() != null}>
                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
                          {`· ${fmtGbNum(freeMb()!, freeMb()! >= 102400 ? 0 : 1)} GB free`}
                        </Text>
                      </If>
                    </View>
                  </View>
                  <View style={{ paddingHorizontal: 14 }}>
                    <Btn label="Change" variant="ghost" compact={true} onPress={changeModelsFolder} />
                  </View>
                </View>
              }
            >
              <View style={{ flexDirection: "row", alignItems: "center" }}>
                <View style={{ flex: 1.25, paddingHorizontal: 16, paddingVertical: 12, gap: 2, borderRightWidth: 1, borderColor: P().line }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Apple Silicon unified memory</Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg, fontVariant: TABULAR, numberOfLines: 1 }}>
                    {gpu0()
                      ? `${shortGpu(gpu0()!.name)} · ${fmtGbNum(gpu0()!.wired_limit_mb && gpu0()!.wired_limit_mb! > 0 ? gpu0()!.wired_limit_mb! : gpu0()!.mem_total_mb)} GB wired / ${fmtGbNum(gpu0()!.system_ram_mb ?? ram()?.total_mb ?? gpu0()!.mem_total_mb)} GB unified`
                      : ram()?.total_mb
                      ? `${fmtGbNum(ram()!.total_mb)} GB unified`
                      : "Apple Silicon"}
                  </Text>
                </View>

                <If when={(clusterHw()?.online_count ?? clusterHw()?.online_nodes ?? 0) >= 2}>
                  <View style={{ flex: 0.9, paddingHorizontal: 16, paddingVertical: 12, gap: 2, borderRightWidth: 1, borderColor: P().line }}>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Whizzfer Cluster</Text>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg, fontVariant: TABULAR, numberOfLines: 1 }}>
                      {`${fmtNum(clusterHw()!.pooled_wired_gb, 1)} GB pooled (${clusterHw()!.online_count ?? clusterHw()!.online_nodes ?? 0} Macs)`}
                    </Text>
                  </View>
                </If>

                <View style={{ flex: 1.15, paddingHorizontal: 16, paddingVertical: 12, gap: 2, borderRightWidth: 1, borderColor: P().line, minWidth: 0 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>HF MLX cache</Text>
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                    <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: P().fg, numberOfLines: 1, flexShrink: 1 }}>
                      {hfCacheDir() || "~/.cache/huggingface/hub"}
                    </Text>
                    <If when={hfFreeMb() != null}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
                        {`· ${fmtGbNum(hfFreeMb()!, hfFreeMb()! >= 102400 ? 0 : 1)} GB free`}
                      </Text>
                    </If>
                  </View>
                </View>

                <View style={{ flex: 1.0, paddingHorizontal: 16, paddingVertical: 12, gap: 2, minWidth: 0 }}>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Models folder</Text>
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                    <Text style={{ fontFamily: FONT_MONO, fontSize: 12, color: modelsDir() ? P().fg : P()["fg-3"], numberOfLines: 1, flexShrink: 1 }}>
                      {modelsDir() || "Optional"}
                    </Text>
                    <If when={Boolean(modelsDir()) && freeMb() != null}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR, flexShrink: 0 }}>
                        {`· ${fmtGbNum(freeMb()!, freeMb()! >= 102400 ? 0 : 1)} GB free`}
                      </Text>
                    </If>
                  </View>
                </View>

                <View style={{ paddingHorizontal: 12 }}>
                  <Btn label="Change" variant="ghost" compact={true} onPress={changeModelsFolder} />
                </View>
              </View>
            </If>
          </Panel>

          {/* Platform switcher + filter + search */}
          <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <View style={{ flexDirection: "row", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <Segmented
                value={activePlatform()}
                onChange={(v) => platformTab.set(v as PlatformTab)}
                options={
                  isDarwin()
                    ? [
                        { value: "mlx", label: "Apple Silicon MLX", count: mlxCounts().total },
                        { value: "cuda", label: "CUDA (NVIDIA)", count: cudaCounts().total },
                      ]
                    : [
                        { value: "cuda", label: "CUDA (NVIDIA)", count: cudaCounts().total },
                        { value: "mlx", label: "Apple Silicon MLX", count: mlxCounts().total },
                      ]
                }
              />
              <Segmented
                value={filter()}
                onChange={(v) => filter.set(v as LibFilter)}
                options={[
                  { value: "all", label: "All", count: activeCounts().total },
                  { value: "installed", label: "Installed", count: activeCounts().inst },
                  { value: "available", label: "Available", count: activeCounts().avail },
                ]}
              />
            </View>
            <Input
              value={query()}
              onChange={(e) => query.set(e.value)}
              placeholder="Search models"
              style={{
                width: 240,
                height: 30,
                paddingHorizontal: 10,
                borderRadius: RADIUS.md,
                backgroundColor: P().input,
                borderWidth: 1,
                borderColor: P()["line-strong"],
                color: P().fg,
                placeholderColor: P()["fg-3"],
                fontFamily: FONT_SANS,
                fontSize: 12.5,
              }}
            />
          </View>

          {/* ---- Apple Silicon MLX Catalog & Installed Models ---- */}
          <If when={activePlatform() === "mlx"}>
            <View style={{ gap: 14 }}>
              {/* Custom HF repo download bar */}
              <Panel>
                <View style={{ paddingHorizontal: 16, paddingVertical: 12, gap: 8 }}>
                  <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                    <View style={{ gap: 1 }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: P().fg }}>
                        Download any Hugging Face MLX repository
                      </Text>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>
                        Pulls into your models folder or Hugging Face cache for Local MLX and Whizzfer Cluster.
                      </Text>
                    </View>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      <Btn label="New MLX" variant="ghost" compact={true} onPress={() => props.onDeployVariant("mlx:")} />
                      <Btn label="New Cluster" variant="ghost" compact={true} onPress={() => props.onDeployVariant("mlx-cluster:")} />
                    </View>
                  </View>
                  <View style={{ flexDirection: "row", gap: 8, alignItems: "center" }}>
                    <Input
                      value={mlxRepoInput()}
                      onChange={(e) => mlxRepoInput.set(e.value)}
                      placeholder="mlx-community/Qwen3.5-9B-MLX-4bit"
                      style={{
                        flex: 1,
                        height: 32,
                        paddingHorizontal: 10,
                        borderRadius: RADIUS.md,
                        backgroundColor: P().input,
                        borderWidth: 1,
                        borderColor: P()["line-strong"],
                        color: P().fg,
                        placeholderColor: P()["fg-3"],
                        fontFamily: FONT_MONO,
                        fontSize: 12,
                      }}
                    />
                    <Btn
                      label={mlxDownloading() ? "Starting…" : "Download HF repo"}
                      variant="primary"
                      compact={true}
                      disabled={mlxDownloading()}
                      onPress={() => startMlxRepoDownload()}
                    />
                  </View>
                </View>
              </Panel>

              {/* MLX Catalog & Installed Table */}
              <Panel>
                <View
                  style={{
                    flexDirection: "row",
                    alignItems: "center",
                    gap: 12,
                    paddingHorizontal: 16,
                    height: 36,
                    borderBottomWidth: 1,
                    borderColor: P().line,
                  }}
                >
                  <Text style={{ flex: 1.8, minWidth: 220, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Model
                  </Text>
                  <Text style={{ width: 78, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Size
                  </Text>
                  <Text style={{ flex: 1.1, minWidth: 150, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Fit
                  </Text>
                  <Text style={{ flex: 0.9, minWidth: 120, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Status
                  </Text>
                  <View style={{ width: 205 }} />
                </View>

                <If
                  when={filteredMlx().length > 0}
                  else={
                    <EmptyState
                      compact={true}
                      title={library() ? "No MLX models match" : "Loading MLX catalog…"}
                      desc={library() ? "Try another filter, search query, or enter a Hugging Face repo ID above." : undefined}
                    />
                  }
                >
                  <Each of={filteredMlx()} key={(m) => m.key || m.repo_id || m.id}>
                    {(m: () => MlxModelInfo, idx) => {
                      const dl = () => m().download;
                      const downloading = () => isActiveDownload(dl());
                      const installed = () => isMlxInstalled(m());
                      const refStr = () => m().repo_id || m().path || m().key;
                      const fit = () => m().fit;
                      const fitCluster = () => m().fit_cluster;
                      const fitLvl = () => fit()?.level || (fit()?.fits === false ? "bad" : "ok");
                      const fitDot = () => (fitLvl() === "ok" ? "ok" : fitLvl() === "tight" ? "warn" : "err");
                      const preferCluster = () => m().recommended_engine === "mlx-cluster";
                      const isDraft = () => m().role === "draft";
                      const draftForText = () => formatDraftFor(m().draft_for);

                      return (
                        <View
                          style={{
                            flexDirection: "row",
                            alignItems: "center",
                            gap: 12,
                            paddingHorizontal: 16,
                            paddingVertical: 12,
                            borderBottomWidth: idx() < filteredMlx().length - 1 ? 1 : 0,
                            borderColor: P().line,
                          }}
                        >
                          {/* Model identity + badges + pairing hint */}
                          <View style={{ flex: 1.8, minWidth: 220, gap: 3 }}>
                            <View style={{ flexDirection: "row", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: P().fg, numberOfLines: 1 }}>
                                {m().label || m().name || m().repo_id}
                              </Text>
                              <If when={Boolean(m().params)}>
                                <Badge label={m().params!} tone="plain" />
                              </If>
                              <If when={m().bits != null}>
                                <Badge label={`${m().bits}-bit`} tone="plain" />
                              </If>
                              <If when={Boolean(m().is_vlm)}>
                                <Badge label="Vision" tone="accent" />
                              </If>
                              <If when={isDraft()}>
                                <Badge label="Draft model" tone="accent" />
                              </If>
                              <If when={m().source === "hf_cache"}>
                                <Badge label="HF cache" tone="plain" />
                              </If>
                              <If when={m().source === "models_dir"}>
                                <Badge label="Models folder" tone="plain" />
                              </If>
                            </View>
                            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"], numberOfLines: 1 }}>
                              {m().repo_id || m().path || ""}
                            </Text>
                            <If when={Boolean(m().description)}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], numberOfLines: 1 }}>
                                {m().description!}
                              </Text>
                            </If>
                            <If when={Boolean(m().draft_model)}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-2"], numberOfLines: 1 }}>
                                {`Pairs with draft: ${m().draft_model}`}
                              </Text>
                            </If>
                            <If when={Boolean(draftForText())}>
                              <Text style={{ fontFamily: FONT_SANS, fontSize: 11, color: P()["fg-2"], numberOfLines: 1 }}>
                                {`Speculative draft for: ${draftForText()}`}
                              </Text>
                            </If>
                          </View>

                          {/* Size */}
                          <Text style={{ width: 78, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                            {m().size_bytes
                              ? fmtBytes(m().size_bytes)
                              : fit()?.est_gb != null
                              ? `~${fmtNum(fit()!.est_gb, 1)} GB`
                              : "—"}
                          </Text>

                          {/* Local + Cluster Fit */}
                          <View style={{ flex: 1.1, minWidth: 150, gap: 3 }}>
                            <If
                              when={fit() != null}
                              else={
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>—</Text>
                              }
                            >
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                                <Dot kind={fitDot()} size={6} />
                                <Text
                                  style={{
                                    fontFamily: FONT_SANS,
                                    fontSize: 12,
                                    color: fitLvl() === "bad" ? P().err : fitLvl() === "tight" ? P().warn : P()["fg-2"],
                                    numberOfLines: 1,
                                    flexShrink: 1,
                                  }}
                                >
                                  {fit()!.reason || (fitLvl() === "ok" ? "Fits locally" : "Tight")}
                                </Text>
                              </View>
                            </If>
                            <If when={fitCluster() != null}>
                              <View style={{ flexDirection: "row", alignItems: "center", gap: 5 }}>
                                <Dot
                                  kind={fitCluster()!.level === "ok" ? "ok" : fitCluster()!.level === "tight" ? "warn" : "err"}
                                  size={5}
                                />
                                <Text
                                  style={{
                                    fontFamily: FONT_SANS,
                                    fontSize: 11,
                                    color: fitCluster()!.level === "ok" ? P()["fg-2"] : fitCluster()!.level === "tight" ? P().warn : P()["fg-3"],
                                    numberOfLines: 1,
                                    flexShrink: 1,
                                  }}
                                >
                                  {`Cluster: ${fitCluster()!.reason}`}
                                </Text>
                              </View>
                            </If>
                          </View>

                          {/* Status / Download progress / used_by */}
                          <View style={{ flex: 0.9, minWidth: 120 }}>
                            <If
                              when={downloading()}
                              else={
                                <If
                                  when={installed()}
                                  else={
                                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                                      Available
                                    </Text>
                                  }
                                >
                                  <If
                                    when={(m().used_by?.length ?? 0) > 0}
                                    else={
                                      <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"] }}>
                                        Installed
                                      </Text>
                                    }
                                  >
                                    <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 4 }}>
                                      <Each of={m().used_by ?? []} key={(n) => n}>
                                        {(name) => <Badge label={name()} mono={true} />}
                                      </Each>
                                    </View>
                                  </If>
                                </If>
                              }
                            >
                              <MeterBar
                                rightText={`${dlPct(dl()!)}%${dl()!.speed_bps ? ` · ${fmtSpeed(dl()!.speed_bps)}` : ""}${dl()!.eta_s ? ` · ${fmtDuration(dl()!.eta_s)}` : ""}`}
                                segments={[{ key: "dl", pct: dlPct(dl()!), color: P().accent }]}
                                height={5}
                              />
                            </If>
                          </View>

                          {/* Actions */}
                          <View style={{ width: 205, flexDirection: "row", justifyContent: "flex-end", alignItems: "center", gap: 6, flexShrink: 0 }}>
                            <If when={downloading()}>
                              <Btn
                                label="Cancel"
                                variant="danger"
                                compact={true}
                                onPress={() => cancelDownload(m().key, undefined, m().repo_id || m().key)}
                              />
                            </If>
                            <If when={!downloading() && installed()}>
                              <Btn
                                label="Deploy MLX"
                                variant={preferCluster() ? "secondary" : "primary"}
                                compact={true}
                                onPress={() => props.onDeployVariant(`mlx:${refStr()}`, m().draft_model || undefined)}
                              />
                              <Btn
                                label="Cluster"
                                variant={preferCluster() ? "primary" : "secondary"}
                                compact={true}
                                onPress={() => props.onDeployVariant(`mlx-cluster:${refStr()}`, m().draft_model || undefined)}
                              />
                              <If when={m().source === "models_dir"}>
                                <Btn label="×" variant="ghost" compact={true} onPress={() => removeMlxModel(m().key)} />
                              </If>
                            </If>
                            <If when={!downloading() && !installed()}>
                              <Btn
                                label="Download"
                                variant="secondary"
                                compact={true}
                                onPress={() => startMlxRepoDownload(m().repo_id)}
                              />
                            </If>
                          </View>
                        </View>
                      );
                    }}
                  </Each>
                </If>
              </Panel>
            </View>
          </If>

          {/* ---- CUDA (NVIDIA) Catalog ---- */}
          <If when={activePlatform() === "cuda"}>
            <View style={{ gap: 12 }}>
              <If when={isDarwin()}>
                <Banner
                  tone="info"
                  text="These CUDA catalog models target NVIDIA GPUs (Linux / Windows). Switch to Apple Silicon MLX for native macOS models."
                />
              </If>
              <Panel>
                <View
                  style={{
                    flexDirection: "row",
                    alignItems: "center",
                    gap: 12,
                    paddingHorizontal: 16,
                    height: 36,
                    borderBottomWidth: 1,
                    borderColor: P().line,
                  }}
                >
                  <Text style={{ flex: 1.5, minWidth: 180, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Model / variant
                  </Text>
                  <Text style={{ width: 82, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Size
                  </Text>
                  <Text style={{ width: 132, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Engine
                  </Text>
                  <Text style={{ flex: 1.1, minWidth: 150, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    On this machine
                  </Text>
                  <Text style={{ flex: 1, minWidth: 140, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                    Status
                  </Text>
                  <View style={{ width: 96 }} />
                </View>

                <If
                  when={filteredFamilies().length > 0}
                  else={
                    <EmptyState
                      compact={true}
                      title={library() ? "No models match" : "Loading model catalog…"}
                      desc={library() ? "Try another filter or search query." : undefined}
                    />
                  }
                >
                  <Each of={filteredFamilies()} key={(f) => f.id}>
                    {(fam) => (
                      <View>
                        <View
                          style={{
                            paddingHorizontal: 16,
                            paddingVertical: 7,
                            backgroundColor: P()["surface-2"],
                            borderBottomWidth: 1,
                            borderColor: P().line,
                          }}
                        >
                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, fontWeight: 600, color: P()["fg-2"] }}>
                            {fam().label}
                          </Text>
                        </View>

                        <Each of={fam().models} key={(m) => m.id}>
                          {(mod) => (
                            <View>
                              <View
                                style={{
                                  paddingHorizontal: 16,
                                  paddingVertical: 10,
                                  borderBottomWidth: 1,
                                  borderColor: P().line,
                                  gap: 2,
                                }}
                              >
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: P().fg }}>
                                  {mod().label}
                                </Text>
                                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                                  {mod().meta}
                                </Text>
                              </View>

                              <Each of={mod().variants} key={(v) => v.key}>
                                {(v) => {
                                  const dl = () => v().download;
                                  const downloading = () => isActiveDownload(dl());
                                  const fitLvl = () => v().fit?.level || (v().fit?.fits ? "ok" : "bad");
                                  const fitDot = () => (fitLvl() === "ok" ? "ok" : fitLvl() === "tight" ? "warn" : "err");
                                  return (
                                    <View
                                      style={{
                                        flexDirection: "row",
                                        alignItems: "center",
                                        gap: 12,
                                        paddingLeft: 32,
                                        paddingRight: 16,
                                        paddingVertical: 11,
                                        borderBottomWidth: 1,
                                        borderColor: P().line,
                                      }}
                                    >
                                      <View style={{ flex: 1.5, minWidth: 164, gap: 2 }}>
                                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 500, color: P().fg }}>
                                          {v().label}
                                        </Text>
                                        <Text style={{ fontFamily: FONT_MONO, fontSize: 11, color: P()["fg-3"] }}>
                                          {v().format || v().id}
                                        </Text>
                                      </View>

                                      <Text style={{ width: 82, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"], fontVariant: TABULAR }}>
                                        {v().size_bytes ? fmtBytes(v().size_bytes) : "—"}
                                      </Text>

                                      <Text style={{ width: 132, fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"], numberOfLines: 1 }}>
                                        {v().engines.map((e) => e.label).join(", ") || "—"}
                                      </Text>

                                      <View style={{ flex: 1.1, minWidth: 150, flexDirection: "row", alignItems: "center", gap: 6 }}>
                                        <Dot kind={fitDot()} size={6} />
                                        <Text
                                          style={{
                                            fontFamily: FONT_SANS,
                                            fontSize: 12,
                                            color: fitLvl() === "bad" ? P().err : fitLvl() === "tight" ? P().warn : P()["fg-2"],
                                            numberOfLines: 1,
                                            flexShrink: 1,
                                          }}
                                        >
                                          {v().fit?.reason || (fitLvl() === "ok" ? "Fits" : "Too large")}
                                        </Text>
                                      </View>

                                      <View style={{ flex: 1, minWidth: 140 }}>
                                        <If
                                          when={downloading()}
                                          else={
                                            <If
                                              when={v().installed}
                                              else={
                                                <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"] }}>
                                                  Not installed
                                                </Text>
                                              }
                                            >
                                              <If
                                                when={v().used_by.length > 0}
                                                else={
                                                  <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-2"] }}>
                                                    Installed · not deployed
                                                  </Text>
                                                }
                                              >
                                                <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 4 }}>
                                                  <Each of={v().used_by} key={(n) => n}>
                                                    {(name) => <Badge label={name()} mono={true} />}
                                                  </Each>
                                                </View>
                                              </If>
                                            </If>
                                          }
                                        >
                                          <MeterBar
                                            rightText={`${dlPct(dl()!)}%${dl()!.speed_bps ? ` · ${fmtSpeed(dl()!.speed_bps)}` : ""}${dl()!.eta_s ? ` · ${fmtDuration(dl()!.eta_s)}` : ""}`}
                                            segments={[{ key: "dl", pct: dlPct(dl()!), color: P().accent }]}
                                            height={5}
                                          />
                                        </If>
                                      </View>

                                      <View style={{ width: 96, alignItems: "flex-end" }}>
                                        <If when={downloading()}>
                                          <Btn
                                            label="Cancel"
                                            variant="danger"
                                            compact={true}
                                            onPress={() => cancelDownload(v().key)}
                                          />
                                        </If>
                                        <If when={!downloading() && v().installed}>
                                          <Btn
                                            label="Deploy"
                                            variant="primary"
                                            compact={true}
                                            onPress={() => props.onDeployVariant(v().key)}
                                          />
                                        </If>
                                        <If when={!downloading() && !v().installed}>
                                          <Btn
                                            label="Download"
                                            variant="secondary"
                                            compact={true}
                                            disabled={fitLvl() === "bad" || Boolean(v().fit?.platform_incompatible)}
                                            onPress={() => startDownload(v())}
                                          />
                                        </If>
                                      </View>
                                    </View>
                                  );
                                }}
                              </Each>

                              <Each of={mod().addons} key={(a) => a.key}>
                                {(a) => {
                                  const dl = () => a().download;
                                  const downloading = () => isActiveDownload(dl());
                                  return (
                                    <View
                                      style={{
                                        flexDirection: "row",
                                        alignItems: "center",
                                        gap: 12,
                                        paddingLeft: 32,
                                        paddingRight: 16,
                                        paddingVertical: 9,
                                        borderBottomWidth: 1,
                                        borderColor: P().line,
                                        opacity: 0.9,
                                      }}
                                    >
                                      <View style={{ flex: 1.5, minWidth: 164, flexDirection: "row", alignItems: "center", gap: 6 }}>
                                        <Badge label="Add-on" />
                                        <Text style={{ fontFamily: FONT_SANS, fontSize: 12.5, color: P()["fg-2"] }}>
                                          {a().label}
                                        </Text>
                                      </View>
                                      <Text style={{ width: 82, textAlign: "right", fontFamily: FONT_SANS, fontSize: 12, color: P()["fg-3"], fontVariant: TABULAR }}>
                                        {a().size_bytes ? fmtBytes(a().size_bytes) : "—"}
                                      </Text>
                                      <View style={{ width: 132 }} />
                                      <View style={{ flex: 1.1, minWidth: 150 }} />
                                      <View style={{ flex: 1, minWidth: 140 }}>
                                        <If when={downloading()}>
                                          <MeterBar
                                            rightText={`${dlPct(dl()!)}%`}
                                            segments={[{ key: "adl", pct: dlPct(dl()!), color: P().accent }]}
                                            height={5}
                                          />
                                        </If>
                                        <If when={!downloading()}>
                                          <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: a().installed ? P()["fg-2"] : P()["fg-3"] }}>
                                            {a().installed ? "Installed" : "Not installed"}
                                          </Text>
                                        </If>
                                      </View>
                                      <View style={{ width: 96, alignItems: "flex-end" }}>
                                        <If when={downloading()}>
                                          <Btn
                                            label="Cancel"
                                            variant="danger"
                                            compact={true}
                                            onPress={() => cancelDownload(mod().id, a().id)}
                                          />
                                        </If>
                                      </View>
                                    </View>
                                  );
                                }}
                              </Each>
                            </View>
                          )}
                        </Each>
                      </View>
                    )}
                  </Each>
                </If>
              </Panel>
            </View>
          </If>
        </View>
      </Scroll>
    </View>
  );
}
