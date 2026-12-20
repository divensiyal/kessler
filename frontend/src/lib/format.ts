export function fmtPc(p: number): string {
  if (!isFinite(p) || p <= 0) return "0";
  if (p >= 0.01) return `${(p * 100).toFixed(p >= 0.1 ? 0 : 1)}%`;
  const [m, e] = p.toExponential(1).split("e");
  return `${m}×10${superscript(e)}`;
}

export function fmtOdds(p: number): string {
  if (!isFinite(p) || p <= 0) return "—";
  const n = 1 / p;
  if (n < 1.5) return "near certain";
  return `1 in ${n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)} million` : Math.round(n).toLocaleString()}`;
}

function superscript(s: string): string {
  const map: Record<string, string> = { "-": "⁻", "+": "", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  return s.split("").map((c) => map[c] ?? c).join("");
}

export function fmtDist(km: number): string {
  if (!isFinite(km)) return "—";
  const a = Math.abs(km);
  if (a < 1) return `${Math.round(km * 1000)} m`;
  if (a < 100) return `${km.toFixed(2)} km`;
  return `${Math.round(km).toLocaleString()} km`;
}

export function fmtUTC(iso: string | number, withDate = true): string {
  const d = new Date(iso);
  const time = d.toISOString().slice(11, 19);
  if (!withDate) return `${time} UTC`;
  return `${d.getUTCDate()} ${d.toLocaleString("en", { month: "short", timeZone: "UTC" })} ${time} UTC`;
}

export function fmtRel(ms: number, now = Date.now()): string {
  const s = (ms - now) / 1000;
  const a = Math.abs(s);
  let txt: string;
  if (a < 90) txt = `${Math.round(a)} s`;
  else if (a < 5400) txt = `${Math.round(a / 60)} min`;
  else if (a < 172800) {
    const m = Math.round(a / 60); // round once, then split, so 14 h 59.6 min reads 15 h 0 min
    txt = `${Math.floor(m / 60)} h ${m % 60} min`;
  } else {
    const h = Math.round(a / 3600);
    txt = `${Math.floor(h / 24)} d ${h % 24} h`;
  }
  return s >= 0 ? `in ${txt}` : `${txt} ago`;
}

export function fmtAge(iso: string): string {
  return fmtRel(Date.parse(iso));
}

export function pct(x: number | null | undefined, digits = 0): string {
  return x == null ? "—" : `${(x * 100).toFixed(digits)}%`;
}

export function num(x: number | null | undefined, digits = 0): string {
  return x == null || !isFinite(x) ? "—" : x.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
