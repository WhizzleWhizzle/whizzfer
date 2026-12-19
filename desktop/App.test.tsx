import { expect, open, test } from "nsh/test";
import { ServerHost } from "modelator-native";

test("renders redesigned shell and navigates across all views", async () => {
  const app = await open("./App.tsx", {
    width: 1380,
    height: 860,
    platform: "windows",
    colorScheme: "dark",
  });
  try {
    await app.wait(400);
    const texts = app.texts();
    // The Overview shows the live metrics strip, the deployment list, or the no-deployments empty state.
    expect(
      texts.includes("Serving") || texts.includes("Deployments") || texts.includes("No deployments yet"),
    ).toBe(true);
    expect(texts).toContain("Overview");
    expect(texts).toContain("Deployments");
    expect(texts).toContain("Sessions");
    expect(texts).toContain("Playground");
    expect(texts).toContain("Models");
    expect(texts).toContain("Settings");
    expect(texts).toContain("System");

    await app.press("Deployments");
    expect(app.texts()).toContain("Each deployment pairs an installed model, its engine, and its settings under one name. Clients pick a deployment with the model field.");

    await app.press("Sessions");
    expect(app.texts()).toContain("Session cache");

    await app.press("Playground");
    expect(app.texts()).toContain("Enter to send · Shift+Enter for a new line");
    expect(app.texts()).toContain("Send");

    await app.press("Models");
    expect(app.texts()).toContain("Add from folder");
    expect(app.texts()).toContain("GPU memory");

    await app.press("Settings");
    expect(app.texts()).toContain("API keys");
    expect(app.texts()).toContain("Network");
    expect(app.texts()).toContain("Storage");

    await app.press("System");
    expect(app.texts()).toContain("GPU load");
    expect(app.texts()).toContain("Correctness");

    await app.press("Overview");
    expect(app.texts()).toContain("Connect");
    // Hardware meters live in the sidebar and only render once the server reports GPUs/RAM.
  } finally {
    ServerHost.stopBundledServer();
  }
});
