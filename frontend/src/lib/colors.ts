// Object types: the first three slots of the validated dark categorical
// palette (blue / orange / aqua pass every all-pairs check on the night
// surfaces). Risk uses the reserved status colours, always with an icon
// and a label, never colour alone.
export const TYPE_COLORS: Record<string, string> = {
  PAY: "#338ced",
  "R/B": "#00a888",
  DEB: "#e76624",
  UNK: "#6b7590",
};
export const TYPE_LABEL: Record<string, string> = { PAY: "Payload", "R/B": "Rocket body", DEB: "Debris", UNK: "Unknown" };
export const RISK = { red: "#dc3c3d", yellow: "#fbb315", green: "#0aac23" } as const;
export const RISK_LABEL = { red: "High", yellow: "Watch", green: "Low" } as const;
export const SERIES = { before: "#338ced", after: "#00a888" };
export const GRID = "rgba(230,234,242,0.10)";
export const AXIS = "rgba(230,234,242,0.28)";
export const INK2 = "#a3adc2";
