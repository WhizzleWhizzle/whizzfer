import { computed, Scroll, signal, Text, View } from "nsh";
import { Input } from "nsh/base";
import { ApiClient, OverviewResp, SchemaResp } from "../api";
import {
  DeploymentRow,
  startDeploymentAction,
  stopDeploymentAction,
} from "../components/Shared";
import {
  Banner,
  Btn,
  EmptyState,
  PageTop,
  Panel,
  SectionTitle,
  Segmented,
} from "../components/Ui";
import { depStateInfo, FONT_SANS, P, RADIUS } from "../theme";

type DepFilter = "all" | "serving" | "stopped";

export function DeploymentsView(props: {
  api: () => ApiClient;
  ov: () => OverviewResp | null;
  schema: () => SchemaResp | null;
  serverError: () => string;
  onRefresh: () => void;
  onNew: () => void;
  onModels: () => void;
  onOpenDeployment: (name: string, tab?: "overview" | "logs") => void;
  onChatDeployment: (name: string) => void;
}) {
  const filter = signal<DepFilter>("all");
  const query = signal("");

  const all = computed(() => props.ov()?.deployments ?? []);
  const servingCount = computed(() => all().filter((d) => depStateInfo(d).running).length);
  const stoppedCount = computed(() => all().length - servingCount());

  const filtered = computed(() => {
    const f = filter();
    const q = query().trim().toLowerCase();
    return all().filter((d) => {
      const running = depStateInfo(d).running;
      if (f === "serving" && !running) return false;
      if (f === "stopped" && running) return false;
      if (!q) return true;
      return [d.name, d.model_label, d.model, d.variant_label, d.engine_label, d.engine]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  });

  return (
    <View style={{ flex: 1, backgroundColor: "transparent" }}>
      {/* "New deployment" lives in the sidebar, so the header carries the title only */}
      <PageTop title="Deployments" />

      <Scroll style={{ flex: 1 }}>
        <View style={{ padding: 24, gap: 16, maxWidth: 1220, width: "100%", alignSelf: "center" }}>
          <SectionTitle
            title=""
            desc="Each deployment pairs an installed model, its engine, and its settings under one name. Clients pick a deployment with the model field."
          />

          <If when={Boolean(props.serverError())}>
            <Banner tone="err" text={`The Modelator server is not answering (${props.serverError()}). Retrying…`} />
          </If>

          <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <Segmented
              value={filter()}
              onChange={(v) => filter.set(v as DepFilter)}
              options={[
                { value: "all", label: "All", count: all().length },
                { value: "serving", label: "Serving", count: servingCount() },
                { value: "stopped", label: "Stopped", count: stoppedCount() },
              ]}
            />
            <Input
              value={query()}
              onChange={(e) => query.set(e.value)}
              placeholder="Search deployments"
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

          <Panel>
            {/* Header row */}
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
              <Text style={{ flex: 1.5, minWidth: 160, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                Deployment
              </Text>
              <Text style={{ flex: 1.3, minWidth: 120, fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                Placement
              </Text>
              <Text style={{ width: 130, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                Decode speed
              </Text>
              <Text style={{ width: 52, textAlign: "right", fontFamily: FONT_SANS, fontSize: 11.5, fontWeight: 500, color: P()["fg-3"] }}>
                Sessions
              </Text>
              <View style={{ width: 112 }} />
            </View>

            <If
              when={all().length > 0}
              else={
                <EmptyState
                  title="No deployments yet"
                  desc="Create a deployment from any installed model variant to start serving it on the OpenAI endpoint."
                  action={
                    <>
                      <Btn label="New deployment" glyph="+" variant="primary" onPress={props.onNew} />
                      <Btn label="Open models" variant="secondary" onPress={props.onModels} />
                    </>
                  }
                />
              }
            >
              <If
                when={filtered().length > 0}
                else={
                  <EmptyState
                    compact={true}
                    title="No deployments match"
                    desc="Try a different filter or search query."
                  />
                }
              >
                <Each of={filtered()} key={(d) => d.name}>
                  {(dep, idx) => (
                    <DeploymentRow
                      dep={dep()}
                      ov={props.ov()}
                      schema={props.schema()}
                      borderBottom={idx() < filtered().length - 1}
                      onOpen={(n) => props.onOpenDeployment(n)}
                      onChat={(n) => props.onChatDeployment(n)}
                      onStart={(n) => startDeploymentAction(props.api(), n, false, props.onRefresh)}
                      onStop={(n) => stopDeploymentAction(props.api(), n, props.onRefresh)}
                      onOpenLogs={(n) => props.onOpenDeployment(n, "logs")}
                    />
                  )}
                </Each>
              </If>
            </If>
          </Panel>
        </View>
      </Scroll>
    </View>
  );
}
