import { expect, open, test } from "nsh/test";
import { ServerHost } from "modelator-native";

test("renders shell and navigates across all views", async () => {
  const app = await open("./App.tsx");
  try {
    const texts = app.texts();
    expect(texts).toContain("MODELATOR");
    expect(texts).toContain("Chat");
    expect(texts).toContain("Models & Downloads");
    expect(texts).toContain("Engine Settings");
    expect(texts).toContain("Live Telemetry");
    expect(texts).toContain("Diagnostics & Logs");

    await app.press("Models & Downloads");
    expect(app.texts()).toContain("MODEL MANAGER");

    await app.press("Engine Settings");
    expect(app.texts()).toContain("CONFIGURATION");

    await app.press("Live Telemetry");
    expect(app.texts()).toContain("Live Performance");

    await app.press("Diagnostics & Logs");
    expect(app.texts()).toContain("Diagnostics & Console");

    await app.press("Chat");
    expect(app.texts()).toContain("MODELATOR");
  } finally {
    ServerHost.stopBundledServer();
  }
});
