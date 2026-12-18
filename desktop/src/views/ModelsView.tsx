import { Scroll, signal, Text, View } from "nsh";
import { Button, Input, Progress } from "nsh/base";
import { ServerHost } from "modelator-native";
import { ApiClient, ModelCatalogItem, ModelsCatalog, UiState } from "../api";
import { ActionButton, Pill, SectionCard, ToggleSwitch } from "../components/Ui";
import { C, FONT_MONO, FONT_SANS, fmtBytes, fmtEta, fmtSpeed } from "../theme";

export function ModelsView(props: {
  api: () => ApiClient;
  catalog: () => ModelsCatalog | null;
  uiState: () => UiState | null;
  configValues: () => Record<string, any>;
  onRefresh: () => void;
  onLoadModel: (id: "qwen4" | "m5") => void;
}) {
  const defaultBase = ServerHost.defaultModelsDir();
  const qwenDest = signal(`${defaultBase}\\qwen4`);
  const m5Dest = signal(`${defaultBase}\\mistral5-nano`);
  const includeVision = signal(true);
  const hfToken = signal("");
  const showToken = signal(false);
  const notice = signal<{ tone: "mint" | "red" | "blue"; text: string } | null>(null);
  const scanning = signal(false);

  function setNotice(tone: "mint" | "red" | "blue", text: string) {
    notice.set({ tone, text });
  }

  async function pickAndScanExisting() {
    const dir = ServerHost.pickFolder("Select folder containing existing Qwen4 or Mistral 5 Nano models", defaultBase);
    if (!dir) return;
    scanning.set(true);
    try {
      const res = await props.api().scanFolder(dir, true);
      const applied = Object.keys(res.applied || {});
      if (applied.length > 0) {
        setNotice("mint", `Detected & linked ${applied.join(", ")} from ${dir}`);
      } else {
        setNotice("blue", `Scanned ${dir} — no Qwen4 GGUF or Mistral 5 safetensors index found.`);
      }
      props.onRefresh();
    } catch (e: any) {
      setNotice("red", String(e?.message || e));
    } finally {
      scanning.set(false);
    }
  }

  async function pickModelFile(key: string, title: string, isFolder: boolean, exts = "") {
    const cur = props.configValues()[key] || defaultBase;
    const picked = isFolder
      ? ServerHost.pickFolder(title, cur)
      : ServerHost.pickFile(title, cur, "Model files", exts);
    if (!picked) return;
    try {
      await props.api().saveConfig({ [key]: picked });
      setNotice("mint", `Saved ${key}: ${picked}`);
      props.onRefresh();
    } catch (e: any) {
      setNotice("red", String(e?.message || e));
    }
  }

  async function saveToken() {
    try {
      await props.api().saveConfig({ hf_token: hfToken().trim() });
      setNotice("mint", hfToken().trim() ? "Hugging Face token saved to modelator.json." : "Cleared Hugging Face token.");
      props.onRefresh();
    } catch (e: any) {
      setNotice("red", String(e?.message || e));
    }
  }

  async function triggerDownload(id: "qwen4" | "m5") {
    const dest = (id === "qwen4" ? qwenDest() : m5Dest()).trim();
    if (!dest) {
      setNotice("red", "Choose a destination folder first.");
      return;
    }
    try {
      await props.api().startDownload({
        model_id: id,
        dest_dir: dest,
        include_vision: id === "qwen4" ? includeVision() : false,
        hf_token: hfToken().trim() || undefined,
        save_token: hfToken().trim().length > 0,
      });
      setNotice("blue", `Started resumable Hugging Face download for ${id === "m5" ? "Mistral 5 Nano" : "Qwen4-35B-A3B"} → ${dest}`);
      props.onRefresh();
    } catch (e: any) {
      setNotice("red", String(e?.message || e));
    }
  }

  async function cancelDl(id: "qwen4" | "m5") {
    try {
      await props.api().cancelDownload(id);
      setNotice("blue", `Paused/cancelled download for ${id}. Partial .part files are kept for instant resume.`);
      props.onRefresh();
    } catch (e: any) {
      setNotice("red", String(e?.message || e));
    }
  }

  function renderModelCard(item: () => ModelCatalogItem) {
    const isM5 = () => item().id === "m5";
    const destSig = () => (isM5() ? m5Dest : qwenDest);
    const dl = () => item().download;
    const isDownloading = () => dl()?.status === "downloading" || dl()?.status === "preparing";
    const pct = () => {
      const d = dl();
      if (!d || !d.total_bytes) return 0;
      return Math.min(100, (d.downloaded_bytes / d.total_bytes) * 100);
    };
    const needGb = () => item().size_gb + (!isM5() && includeVision() ? item().vision_gb : 0);
    const freeGb = () => ServerHost.driveFreeGb(destSig()());
    const lowDisk = () => freeGb() >= 0 && freeGb() < needGb();
    const isLoaded = () => props.uiState()?.engine === "ready" && props.uiState()?.loaded_model === item().id;

    return (
      <SectionCard
        title={isM5() ? "Mistral 5 Nano · 95B-A7B (m5 engine)" : "Qwen4-35B-A3B (modelator engine)"}
        accent={isM5() ? C.mint : C.blue}
        right={
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
            <Pill
              label={
                isDownloading()
                  ? `DOWNLOADING ${pct().toFixed(1)}%`
                  : isLoaded()
                  ? "LOADED & READY"
                  : item().ready
                  ? "READY TO LOAD"
                  : "FILES NEEDED"
              }
              tone={isDownloading() ? "blue" : isLoaded() ? "mint" : item().ready ? "green" : "amber"}
              dot={true}
            />
            <ActionButton
              label={isLoaded() ? "Loaded" : "Load Model"}
              variant={item().ready && !isLoaded() ? "primary" : "secondary"}
              disabled={!item().ready || isLoaded() || props.uiState()?.engine === "loading"}
              compact={true}
              onPress={() => props.onLoadModel(item().id)}
            />
          </View>
        }
      >
        <View style={{ gap: 16 }}>
          {/* Summary */}
          <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <View style={{ gap: 3 }}>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 14, fontWeight: 600, color: C.text }}>
                {item().subtitle}
              </Text>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textMuted }}>
                {`Format: ${item().format} · ~${item().size_gb.toFixed(1)} GB`}
              </Text>
            </View>
            <Button
              onPress={() =>
                ServerHost.openUrl(
                  isM5()
                    ? "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview"
                    : "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
                )
              }
              style={{
                paddingHorizontal: 10,
                paddingVertical: 5,
                borderRadius: 7,
                backgroundColor: C.bgCard2,
                borderWidth: 1,
                borderColor: C.border,
              }}
            >
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.blue }}>
                Open on Hugging Face ↗
              </Text>
            </Button>
          </View>

          {/* Local File Locations */}
          <View style={{ backgroundColor: C.bgInput, borderRadius: 10, borderWidth: 1, borderColor: C.border, padding: 14, gap: 10 }}>
            <Text style={{ fontFamily: FONT_MONO, fontSize: 11, letterSpacing: 1.2, color: C.textSub }}>
              LOCAL MODEL LOCATION (CHOOSE EXISTING FILES)
            </Text>

            <If
              when={isM5()}
              else={
                <View style={{ gap: 8 }}>
                  <Each
                    of={[
                      { key: "model", label: "Weights GGUF", ok: item().checks.model, folder: false, exts: "gguf", path: item().paths.model },
                      { key: "ngram", label: "N-gram Engram", ok: item().checks.ngram, folder: false, exts: "gguf_file,gguf", path: item().paths.ngram },
                      { key: "tokenizer", label: "Tokenizer Folder", ok: item().checks.tokenizer, folder: true, exts: "", path: item().paths.tokenizer },
                      { key: "mmproj", label: "Vision (Optional)", ok: item().checks.vision, folder: false, exts: "gguf", path: item().paths.mmproj },
                    ]}
                    key={(r) => r.key}
                  >
                    {(row) => (
                      <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
                        <View
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: 4,
                            backgroundColor: row().ok ? C.green : row().key === "mmproj" ? C.textMuted : C.amber,
                          }}
                        />
                        <Text style={{ width: 122, fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: C.textSub }}>
                          {row().label}
                        </Text>
                        <Text
                          style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: row().path ? C.text : C.textMuted, numberOfLines: 1 }}
                        >
                          {row().path || "(not set)"}
                        </Text>
                        <ActionButton
                          label="Browse…"
                          compact={true}
                          onPress={() => pickModelFile(row().key, `Choose ${row().label}`, row().folder, row().exts)}
                        />
                        <If when={Boolean(row().path)}>
                          <ActionButton
                            label="Open"
                            compact={true}
                            variant="ghost"
                            onPress={() => ServerHost.openFolder(row().path)}
                          />
                        </If>
                      </View>
                    )}
                  </Each>
                </View>
              }
            >
              <View style={{ gap: 8 }}>
                <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
                  <View
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: 4,
                      backgroundColor: item().checks.safetensors && item().checks.tekken ? C.green : C.amber,
                    }}
                  />
                  <Text style={{ width: 138, fontFamily: FONT_SANS, fontSize: 12.5, fontWeight: 600, color: C.textSub }}>
                    Safetensors Folder
                  </Text>
                  <Text
                    style={{ flex: 1, fontFamily: FONT_MONO, fontSize: 11.5, color: item().paths.m5_model ? C.text : C.textMuted, numberOfLines: 1 }}
                  >
                    {item().paths.m5_model || "(not set — choose folder with consolidated.safetensors.index.json & tekken.json)"}
                  </Text>
                  <ActionButton
                    label="Choose Folder…"
                    compact={true}
                    onPress={() => pickModelFile("m5_model", "Choose Mistral 5 Nano safetensors folder", true)}
                  />
                  <If when={Boolean(item().paths.m5_model)}>
                    <ActionButton
                      label="Open"
                      compact={true}
                      variant="ghost"
                      onPress={() => ServerHost.openFolder(item().paths.m5_model)}
                    />
                  </If>
                </View>
                <View style={{ flexDirection: "row", gap: 14, paddingLeft: 18 }}>
                  <Pill label={item().checks.safetensors ? "safetensors index OK" : "safetensors missing"} tone={item().checks.safetensors ? "green" : "amber"} />
                  <Pill label={item().checks.tekken ? "tekken.json OK" : "tekken.json missing"} tone={item().checks.tekken ? "green" : "amber"} />
                  <Pill label={item().checks.dll ? "m5.dll OK" : "m5.dll missing"} tone={item().checks.dll ? "green" : "red"} />
                </View>
              </View>
            </If>
          </View>

          {/* Direct Hugging Face Download Panel */}
          <View style={{ backgroundColor: C.bgInput, borderRadius: 10, borderWidth: 1, borderColor: C.border, padding: 14, gap: 12 }}>
            <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11, letterSpacing: 1.2, color: C.textSub }}>
                DOWNLOAD DIRECTLY FROM HUGGING FACE (RESUMABLE)
              </Text>
              <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: lowDisk() ? C.amber : C.textSub }}>
                {freeGb() >= 0
                  ? `${freeGb().toFixed(1)} GB free on target drive (needs ~${needGb().toFixed(1)} GB)`
                  : `Needs ~${needGb().toFixed(1)} GB`}
              </Text>
            </View>

            <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
              <Input
                value={destSig()()}
                placeholder="Destination folder for model files…"
                onChange={(e) => destSig().set(e.value)}
                style={{
                  flex: 1,
                  height: 36,
                  paddingHorizontal: 11,
                  borderRadius: 8,
                  backgroundColor: C.bgCard,
                  borderWidth: 1,
                  borderColor: C.borderStrong,
                  color: C.text,
                  fontFamily: FONT_MONO,
                  fontSize: 12,
                }}
              />
              <ActionButton
                label="Choose Folder…"
                compact={true}
                onPress={() => {
                  const p = ServerHost.pickFolder("Choose download destination folder", destSig()());
                  if (p) destSig().set(p);
                }}
              />
              <If
                when={isDownloading()}
                else={
                  <ActionButton
                    label={dl()?.status === "cancelled" || dl()?.status === "error" ? "Resume Download" : "Download"}
                    variant="primary"
                    compact={true}
                    onPress={() => triggerDownload(item().id)}
                  />
                }
              >
                <ActionButton label="Pause / Cancel" variant="danger" compact={true} onPress={() => cancelDl(item().id)} />
              </If>
            </View>

            <If when={!isM5()}>
              <ToggleSwitch
                checked={includeVision()}
                onChange={(v) => includeVision.set(v)}
                label="Include vision encoder (mmproj-BF16.gguf, +0.9 GB) for image input in Chat"
              />
            </If>

            {/* Live Download Progress */}
            <If when={Boolean(dl())}>
              <View style={{ gap: 8, paddingTop: 4 }}>
                <Progress
                  value={pct()}
                  indeterminate={dl()?.status === "preparing"}
                  trackStyle={{ height: 8, borderRadius: 4, backgroundColor: "rgba(255,255,255,0.08)" }}
                  indicatorStyle={{
                    height: 8,
                    borderRadius: 4,
                    backgroundColor:
                      dl()?.status === "error" ? C.red : dl()?.status === "completed" ? C.green : C.mint,
                  }}
                />
                <View style={{ flexDirection: "row", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.text }}>
                    {`${dl()?.current_file || ""} (${dl()?.files_done ?? 0}/${dl()?.files_total ?? 0} files)`}
                  </Text>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.mint }}>
                    {`${fmtBytes(dl()?.downloaded_bytes ?? 0)} / ${fmtBytes(dl()?.total_bytes ?? 0)} · ${fmtSpeed(dl()?.speed_bps ?? 0)} · ETA ${fmtEta(dl()?.eta_s)}`}
                  </Text>
                </View>
                <If when={Boolean(dl()?.error)}>
                  <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.red }}>
                    {`Download error: ${dl()?.error ?? ""}`}
                  </Text>
                </If>
              </View>
            </If>
          </View>
        </View>
      </SectionCard>
    );
  }

  return (
    <Scroll style={{ flex: 1, backgroundColor: C.bg }} contentStyle={{ padding: 24, gap: 18 }}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end", gap: 16 }}>
        <View style={{ gap: 4 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, letterSpacing: 1.5, color: C.mint }}>
            MODEL MANAGER
          </Text>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 26, fontWeight: 700, color: C.text }}>
            Models &amp; Downloads
          </Text>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, color: C.textSub }}>
            Download official weights straight from Hugging Face or point Modelator to your existing local folders.
          </Text>
        </View>
        <ActionButton
          label={scanning() ? "Scanning…" : "Scan Existing Folder…"}
          variant="primary"
          disabled={scanning()}
          onPress={pickAndScanExisting}
        />
      </View>

      <If when={Boolean(notice())}>
        <View
          style={{
            padding: 12,
            borderRadius: 10,
            backgroundColor: notice()?.tone === "red" ? C.redBg : notice()?.tone === "blue" ? C.blueBg : C.mintBg,
            borderWidth: 1,
            borderColor: notice()?.tone === "red" ? "rgba(248,81,73,0.35)" : C.borderMint,
            flexDirection: "row",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          <Text
            style={{
              fontFamily: FONT_MONO,
              fontSize: 12,
              color: notice()?.tone === "red" ? C.red : notice()?.tone === "blue" ? C.blue : C.mint,
            }}
          >
            {notice()?.text ?? ""}
          </Text>
          <ActionButton label="Dismiss" compact={true} variant="ghost" onPress={() => notice.set(null)} />
        </View>
      </If>

      {/* Model Cards (Mistral 5 Nano first, then Qwen4-35B-A3B) */}
      <Each of={[...(props.catalog()?.models ?? [])].reverse()} key={(m) => m.id}>
        {(item) => renderModelCard(item)}
      </Each>

      {/* Hugging Face Access Token Card */}
      <SectionCard title="Hugging Face Authentication (Optional)">
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
          <Input
            value={hfToken()}
            masked={!showToken()}
            placeholder={props.configValues().hf_token ? "Token saved in modelator.json (enter new token to replace)" : "hf_... (optional; only needed for gated repos or higher rate limits)"}
            onChange={(e) => hfToken.set(e.value)}
            style={{
              flex: 1,
              height: 36,
              paddingHorizontal: 11,
              borderRadius: 8,
              backgroundColor: C.bgInput,
              borderWidth: 1,
              borderColor: C.borderStrong,
              color: C.text,
              fontFamily: FONT_MONO,
              fontSize: 12,
            }}
          />
          <ActionButton
            label={showToken() ? "Hide" : "Show"}
            compact={true}
            onPress={() => showToken.set(!showToken())}
          />
          <ActionButton label="Save Token" compact={true} variant="secondary" onPress={saveToken} />
        </View>
      </SectionCard>
    </Scroll>
  );
}
