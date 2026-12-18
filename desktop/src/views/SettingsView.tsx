import { computed, Scroll, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { ServerHost } from "modelator-native";
import { ApiClient, SchemaResp, SettingDef, UiState } from "../api";
import { ActionButton, ChoiceChips, Pill, SectionCard, ToggleSwitch } from "../components/Ui";
import { C, FONT_MONO, FONT_SANS } from "../theme";

type TabId = "m5" | "drafting" | "context" | "gpus" | "server" | "files";

const TABS: { id: TabId; label: string; groups: string[]; accent: string }[] = [
  { id: "m5", label: "Mistral 5 Nano", groups: ["m5"], accent: C.mint },
  { id: "drafting", label: "Drafting (MTP)", groups: ["drafting"], accent: C.blue },
  { id: "context", label: "Context & Cache", groups: ["context"], accent: C.purple },
  { id: "gpus", label: "GPUs & MoE", groups: ["gpus", "moe"], accent: C.orange },
  { id: "server", label: "Server & API", groups: ["server"], accent: C.green },
  { id: "files", label: "Paths & Kernels", groups: ["files", "kernels"], accent: C.amber },
];

export function SettingsView(props: {
  api: () => ApiClient;
  schema: () => SchemaResp | null;
  configValues: () => Record<string, any>;
  uiState: () => UiState | null;
  onRefresh: () => void;
  onReloadModel: (m?: "qwen4" | "m5") => void;
}) {
  const activeTab = signal<TabId>("m5");
  const showAdvanced = signal(false);
  const edits = signal<Record<string, any>>({});
  const saving = signal(false);
  const notice = signal<{ tone: "mint" | "red" | "blue"; text: string } | null>(null);

  const dirtyCount = computed(() => Object.keys(edits()).length);

  const visibleSettings = computed<SettingDef[]>(() => {
    const sc = props.schema();
    if (!sc) return [];
    const tab = TABS.find((t) => t.id === activeTab()) ?? TABS[0];
    return sc.settings.filter((s) => {
      if (!tab.groups.includes(s.group)) return false;
      if (s.advanced && !showAdvanced()) return false;
      return true;
    });
  });

  const presetList = computed(() => {
    const ps = props.schema()?.presets ?? {};
    return Object.entries(ps).map(([id, p]) => ({ id, ...p }));
  });

  function setField(key: string, val: any) {
    edits.set({ ...edits(), [key]: val });
  }

  function applyPreset(values: Record<string, any>, label: string) {
    edits.set({ ...edits(), ...values });
    notice.set({ tone: "blue", text: `Applied preset "${label}" to form. Click Save (or Save & Reload) to persist.` });
  }

  function discardEdits() {
    edits.set({});
    notice.set(null);
  }

  function buildPayload(): Record<string, any> {
    const sc = props.schema();
    const defs = new Map((sc?.settings ?? []).map((s) => [s.key, s]));
    const out: Record<string, any> = {};
    const e = edits();
    for (const key of Object.keys(e)) {
      const def = defs.get(key);
      let val = e[key];
      if (def?.kind === "int") {
        const n = parseInt(String(val), 10);
        if (Number.isNaN(n)) throw new Error(`${def.label}: expected an integer`);
        val = n;
      } else if (def?.kind === "float") {
        const n = parseFloat(String(val));
        if (Number.isNaN(n)) throw new Error(`${def.label}: expected a number`);
        val = n;
      }
      out[key] = val;
    }
    return out;
  }

  async function save(reloadAfter = false) {
    saving.set(true);
    try {
      const payload = buildPayload();
      if (Object.keys(payload).length > 0) {
        await props.api().saveConfig(payload);
        edits.set({});
      }
      props.onRefresh();
      if (reloadAfter) {
        notice.set({ tone: "blue", text: "Settings saved. Reloading active engine…" });
        props.onReloadModel();
      } else {
        notice.set({ tone: "mint", text: `Saved ${Object.keys(payload).length || "all"} setting(s) to modelator.json.` });
      }
    } catch (e: any) {
      notice.set({ tone: "red", text: String(e?.message || e) });
    } finally {
      saving.set(false);
    }
  }

  function renderEditor(def: () => SettingDef) {
    const key = () => def().key;
    const val = () => {
      const e = edits();
      if (key() in e) return e[key()];
      const v = props.configValues();
      return key() in v ? v[key()] : def().default;
    };

    if (def().kind === "bool") {
      return (
        <ToggleSwitch
          checked={Boolean(val())}
          onChange={(checked) => setField(key(), checked)}
          label={Boolean(val()) ? "Enabled" : "Disabled"}
        />
      );
    }

    if (def().kind === "choice" && def().choices) {
      const opts = () =>
        (def().choices ?? []).map((c) => ({
          value: String(c.value),
          label: c.label,
        }));
      return (
        <ChoiceChips
          options={opts()}
          value={String(val() ?? "")}
          onChange={(v) => {
            const matched = (def().choices ?? []).find((c) => String(c.value) === v);
            setField(key(), matched ? matched.value : v);
          }}
        />
      );
    }

    if (def().kind === "path") {
      const isFolder = () => key() === "tokenizer" || key() === "m5_model";
      return (
        <View style={{ flexDirection: "row", alignItems: "center", gap: 8, width: 420 }}>
          <Input
            value={String(val() ?? "")}
            placeholder="(not set)"
            onChange={(e) => setField(key(), e.value)}
            style={{
              flex: 1,
              height: 34,
              paddingHorizontal: 10,
              borderRadius: 7,
              backgroundColor: C.bgInput,
              borderWidth: 1,
              borderColor: C.borderStrong,
              color: C.text,
              fontFamily: FONT_MONO,
              fontSize: 12,
            }}
          />
          <ActionButton
            label="Browse…"
            compact={true}
            onPress={() => {
              const cur = String(val() ?? "");
              const picked = isFolder()
                ? ServerHost.pickFolder(`Choose ${def().label}`, cur)
                : ServerHost.pickFile(`Choose ${def().label}`, cur, "Modelator files", "gguf,gguf_file,dll,exe,bin,txt");
              if (picked) setField(key(), picked);
            }}
          />
        </View>
      );
    }

    const isNum = () => def().kind === "int" || def().kind === "float";
    return (
      <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
        <Input
          value={String(val() ?? "")}
          masked={key() === "hf_token"}
          onChange={(e) => setField(key(), e.value)}
          style={{
            width: isNum() ? 130 : 320,
            height: 34,
            paddingHorizontal: 10,
            borderRadius: 7,
            backgroundColor: C.bgInput,
            borderWidth: 1,
            borderColor: C.borderStrong,
            color: C.text,
            fontFamily: FONT_MONO,
            fontSize: 12.5,
          }}
        />
        <If when={Boolean(def().unit)}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textMuted }}>
            {def().unit ?? ""}
          </Text>
        </If>
      </View>
    );
  }

  return (
    <Scroll style={{ flex: 1, backgroundColor: C.bg }} contentStyle={{ padding: 24, gap: 18 }}>
      {/* Header */}
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: 14 }}>
        <View style={{ gap: 4 }}>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, letterSpacing: 1.5, color: C.mint }}>
            CONFIGURATION
          </Text>
          <Text style={{ fontFamily: FONT_SANS, fontSize: 26, fontWeight: 700, color: C.text }}>
            Engine Settings
          </Text>
          <Text style={{ fontFamily: FONT_MONO, fontSize: 11.5, color: C.textMuted }}>
            {props.schema()?.config_path ? `Stored in ${props.schema()?.config_path}` : "Loading schema…"}
          </Text>
        </View>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
          <If when={dirtyCount() > 0}>
            <ActionButton label={`Discard (${dirtyCount()})`} variant="ghost" compact={true} onPress={discardEdits} />
          </If>
          <ActionButton
            label={saving() ? "Saving…" : dirtyCount() > 0 ? `Save (${dirtyCount()})` : "Save"}
            variant="secondary"
            disabled={saving() || dirtyCount() === 0}
            onPress={() => save(false)}
          />
          <ActionButton
            label="Save & Reload Engine"
            variant="primary"
            disabled={saving() || props.uiState()?.engine === "loading"}
            onPress={() => save(true)}
          />
        </View>
      </View>

      {/* Notice */}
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

      {/* Quick Presets */}
      <If when={presetList().length > 0}>
        <SectionCard title="Quick Tuning Presets" padding={14}>
          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10 }}>
            <Each of={presetList()} key={(p) => p.id}>
              {(preset) => (
                <Button
                  onPress={() => applyPreset(preset().values, preset().label)}
                  style={{
                    paddingHorizontal: 13,
                    paddingVertical: 9,
                    borderRadius: 9,
                    backgroundColor: C.bgInput,
                    borderWidth: 1,
                    borderColor: C.borderStrong,
                    gap: 3,
                    maxWidth: 280,
                  }}
                >
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 13, fontWeight: 600, color: C.text }}>
                    {preset().label}
                  </Text>
                  <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: C.textMuted, numberOfLines: 2 }}>
                    {preset().desc}
                  </Text>
                </Button>
              )}
            </Each>
          </View>
        </SectionCard>
      </If>

      {/* Tabs + Advanced Toggle */}
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6 }}>
          <Each of={TABS} key={(t) => t.id}>
            {(tab) => {
              const selected = () => activeTab() === tab().id;
              return (
                <Button
                  onPress={() => activeTab.set(tab().id)}
                  style={{
                    paddingHorizontal: 13,
                    paddingVertical: 7,
                    borderRadius: 8,
                    backgroundColor: selected() ? C.bgCard2 : "transparent",
                    borderWidth: 1,
                    borderColor: selected() ? tab().accent : C.border,
                  }}
                >
                  <Text
                    style={{
                      fontFamily: FONT_SANS,
                      fontSize: 12.5,
                      fontWeight: selected() ? 700 : 500,
                      color: selected() ? tab().accent : C.textSub,
                    }}
                  >
                    {tab().label}
                  </Text>
                </Button>
              );
            }}
          </Each>
        </View>
        <ToggleSwitch
          checked={showAdvanced()}
          onChange={(v) => showAdvanced.set(v)}
          label="Show advanced & kernel switches"
        />
      </View>

      {/* Settings List */}
      <SectionCard
        title={TABS.find((t) => t.id === activeTab())?.label ?? "Settings"}
        accent={TABS.find((t) => t.id === activeTab())?.accent ?? C.mint}
      >
        <View style={{ gap: 14 }}>
          <Each of={visibleSettings()} key={(s) => s.key}>
            {(def) => {
              const applyTone = () =>
                def().apply === "live" ? "mint" : def().apply === "server" ? "blue" : "amber";
              const applyLabel = () =>
                def().apply === "live" ? "LIVE" : def().apply === "server" ? "SERVER" : "ON LOAD";
              const isEdited = () => def().key in edits();
              return (
                <View
                  style={{
                    flexDirection: "row",
                    justifyContent: "space-between",
                    alignItems: "center",
                    flexWrap: "wrap",
                    gap: 16,
                    paddingVertical: 10,
                    paddingHorizontal: 12,
                    borderRadius: 9,
                    backgroundColor: isEdited() ? "rgba(69,227,192,0.06)" : C.bgElev,
                    borderWidth: 1,
                    borderColor: isEdited() ? C.borderMint : C.border,
                  }}
                >
                  <View style={{ flex: 1, minWidth: 280, gap: 4 }}>
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <Text style={{ fontFamily: FONT_SANS, fontSize: 13.5, fontWeight: 600, color: C.text }}>
                        {def().label}
                      </Text>
                      <Pill label={applyLabel()} tone={applyTone()} />
                      <If when={Boolean(def().experimental)}>
                        <Pill label="EXPERIMENTAL" tone="purple" />
                      </If>
                      <If when={isEdited()}>
                        <Pill label="MODIFIED" tone="mint" />
                      </If>
                    </View>
                    <Text style={{ fontFamily: FONT_SANS, fontSize: 12, color: C.textSub }}>
                      {def().help}
                    </Text>
                    <If when={def().lo != null || def().hi != null}>
                      <Text style={{ fontFamily: FONT_MONO, fontSize: 10.5, color: C.textMuted }}>
                        {`Range: ${def().lo ?? "—"} .. ${def().hi ?? "—"} · Default: ${String(def().default)}`}
                      </Text>
                    </If>
                  </View>
                  <View>{renderEditor(def)}</View>
                </View>
              );
            }}
          </Each>
        </View>
      </SectionCard>
    </Scroll>
  );
}
