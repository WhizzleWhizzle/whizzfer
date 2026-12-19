import { Text, View } from "nsh";
import type { JSX } from "nsh";
import { Command, Dialog } from "nsh/base";
import type { CommandItem } from "nsh/base";
import { FONT_SANS, P, RADIUS } from "../theme";

export type PaletteItem = CommandItem & { hint?: string };

function Kbd(props: { children?: JSX.Element }) {
  return (
    <View
      style={{
        paddingHorizontal: 5,
        height: 18,
        minWidth: 18,
        borderRadius: 4,
        borderWidth: 1,
        borderColor: P().line,
        backgroundColor: P()["surface-2"],
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <Text style={{ fontFamily: FONT_SANS, fontSize: 10.5, fontWeight: 500, color: P()["fg-2"] }}>{props.children}</Text>
    </View>
  );
}

/** Ctrl+K palette: pages, deployments and actions, filtered natively as you type. */
export function CommandPalette(props: {
  open: boolean;
  items: PaletteItem[];
  onSelect: (id: string) => void;
  onClose: () => void;
}) {
  const hintOf = (id: string) => props.items.find((i) => i.id === id)?.hint ?? "";
  return (
    <Dialog
      open={props.open}
      animation="fade"
      accessibilityLabel="Command menu"
      onOpenChange={(e) => {
        if (!e.open) props.onClose();
      }}
      backdropStyle={{ backgroundColor: P().scrim }}
      style={{
        marginTop: 96,
        alignSelf: "center",
        width: 600,
        maxWidth: "90%",
        backgroundColor: P().surface,
        borderRadius: RADIUS.lg + 2,
        borderWidth: 1,
        borderColor: P()["line-strong"],
        boxShadow: P()["shadow-pop"],
        overflow: "hidden",
      }}
    >
      <Command
        items={props.items}
        autoFocus={true}
        placeholder="Search pages, deployments and actions…"
        accessibilityLabel="Commands"
        onSelect={(e) => props.onSelect(e.id)}
        onCancel={() => props.onClose()}
        searchBarStyle={{
          flexDirection: "row",
          alignItems: "center",
          gap: 10,
          height: 52,
          paddingHorizontal: 18,
          borderBottomWidth: 1,
          borderColor: P().line,
        }}
        searchStyle={{
          flex: 1,
          fontFamily: FONT_SANS,
          fontSize: 14.5,
          color: P().fg,
          placeholderColor: P()["fg-3"],
          backgroundColor: "transparent",
          borderWidth: 0,
        }}
        searchSuffix={<Kbd>Esc</Kbd>}
        listStyle={{ maxHeight: 380, padding: 6 }}
        itemClass={`rounded-lg focus:bg-[${P()["surface-2"]}]`}
        itemStyle={{
          height: 38,
          paddingHorizontal: 12,
          flexDirection: "row",
          alignItems: "center",
          fontFamily: FONT_SANS,
          fontSize: 13,
          color: P().fg,
        }}
        groupStyle={{
          paddingHorizontal: 12,
          paddingTop: 10,
          paddingBottom: 4,
          fontFamily: FONT_SANS,
          fontSize: 11.5,
          fontWeight: 500,
          color: P()["fg-3"],
        }}
        separator={false}
        renderItem={(entry) => (
          <View style={{ flex: 1, flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P().fg, numberOfLines: 1, flexShrink: 1 }}>
              {entry.label}
            </Text>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"], flexShrink: 0 }}>{hintOf(entry.id)}</Text>
          </View>
        )}
        empty={
          <View style={{ paddingVertical: 28, alignItems: "center" }}>
            <Text style={{ fontFamily: FONT_SANS, fontSize: 13, color: P()["fg-3"] }}>No matches</Text>
          </View>
        }
        footer={
          <View
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 14,
              height: 38,
              paddingHorizontal: 16,
              borderTopWidth: 1,
              borderColor: P().line,
            }}
          >
            <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
              <Kbd>↑</Kbd>
              <Kbd>↓</Kbd>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Navigate</Text>
            </View>
            <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
              <Kbd>Enter</Kbd>
              <Text style={{ fontFamily: FONT_SANS, fontSize: 11.5, color: P()["fg-3"] }}>Open</Text>
            </View>
          </View>
        }
      />
    </Dialog>
  );
}
