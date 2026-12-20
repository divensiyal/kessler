// Small SVG charts (line, scatter, bars, encounter plane). Thin marks, a
// recessive grid, one axis, legends for 2+ series plus a hover crosshair /
// tooltip, following the dataviz rules. Colours come from lib/colors.
import { useMemo, useRef, useState } from "react";
import { AXIS, GRID, INK2 } from "../lib/colors";

export interface Series {
  name: string;
  color: string;
  points: [number, number][];
  dashed?: boolean;
}

interface LineProps {
  series: Series[];
  height?: number;
  logY?: boolean;
  xFormat?: (x: number) => string;
  yFormat?: (y: number) => string;
  yLabel?: string;
  xMarkers?: { x: number; label: string }[];
  hLines?: { y: number; label: string; color: string }[];
  cursorX?: number | null;
  yMin?: number;
  yMax?: number;
  bands?: { x0: number; x1: number; label?: string }[];
}

function ticks(lo: number, hi: number, n = 4): number[] {
  const span = hi - lo || 1;
  const step = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (span / n) / step;
  const mult = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
  const s = step * mult;
  const out: number[] = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9 * span; v += s) out.push(Math.abs(v) < 1e-12 ? 0 : v);
  return out;
}

export function LineChart(p: LineProps) {
  const W = 360;
  const H = p.height ?? 150;
  const M = { l: 44, r: 10, t: 8, b: 22 };
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const all = p.series.flatMap((s) => s.points);
  const xs = all.map((d) => d[0]);
  const ysRaw = all.map((d) => d[1]).filter((y) => (p.logY ? y > 0 : isFinite(y)));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = p.yMin ?? Math.min(...ysRaw), y1 = p.yMax ?? Math.max(...ysRaw);
  if (!p.logY && p.yMin === undefined) y0 = Math.min(0, y0);
  if (y0 === y1) y1 = y0 + 1;
  const ty = (y: number) => (p.logY ? Math.log10(Math.max(y, 1e-30)) : y);
  const ly0 = ty(y0), ly1 = ty(y1);
  const sx = (x: number) => M.l + ((x - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
  const sy = (y: number) => H - M.b - ((ty(y) - ly0) / (ly1 - ly0 || 1)) * (H - M.t - M.b);
  const yt = p.logY
    ? Array.from({ length: Math.floor(ly1) - Math.ceil(ly0) + 1 }, (_, k) => Math.pow(10, Math.ceil(ly0) + k)).filter((_, k, a) => a.length < 6 || k % 2 === 0)
    : ticks(y0, y1);
  const xt = ticks(x0, x1, 4);
  const fx = p.xFormat ?? ((x: number) => String(x));
  const fy = p.yFormat ?? ((y: number) => String(y));
  if (!all.length || !isFinite(x0)) return <p className="small faint">No data yet.</p>;
  const onMove = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    setHover(x0 + ((px - M.l) / (W - M.l - M.r)) * (x1 - x0));
  };
  const nearest = (s: Series, x: number) =>
    s.points.reduce((b, d) => (Math.abs(d[0] - x) < Math.abs(b[0] - x) ? d : b), s.points[0]);
  return (
    <div className="chart">
      {p.series.length > 1 && (
        <div className="legend-row">
          {p.series.map((s) => (
            <span key={s.name} className="small muted">
              <span className="swatch line" style={{ background: s.color }} /> {s.name}
            </span>
          ))}
        </div>
      )}
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.yLabel} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {p.bands?.map((b, k) => (
          <g key={k}>
            <rect x={sx(Math.max(b.x0, x0))} y={M.t} width={Math.max(1, sx(Math.min(b.x1, x1)) - sx(Math.max(b.x0, x0)))} height={H - M.t - M.b} fill="rgba(251,179,21,0.10)" />
            {b.label && <text x={sx(Math.max(b.x0, x0)) + 3} y={M.t + 10} fontSize="9" fill={INK2}>{b.label}</text>}
          </g>
        ))}
        {yt.map((v) => (
          <g key={v}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke={GRID} />
            <text x={M.l - 5} y={sy(v) + 3} fontSize="9" textAnchor="end" fill={INK2}>{fy(v)}</text>
          </g>
        ))}
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={H - 6} fontSize="9" textAnchor="middle" fill={INK2}>{fx(v)}</text>
        ))}
        <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} stroke={AXIS} />
        {p.hLines?.map((h) => (
          <g key={h.label}>
            <line x1={M.l} x2={W - M.r} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color} strokeDasharray="4 3" />
            <text x={W - M.r - 2} y={sy(h.y) - 3} fontSize="9" textAnchor="end" fill={INK2}>{h.label}</text>
          </g>
        ))}
        {p.xMarkers?.map((m) => (
          <g key={m.label}>
            <line x1={sx(m.x)} x2={sx(m.x)} y1={M.t} y2={H - M.b} stroke={AXIS} strokeDasharray="2 3" />
            <text x={sx(m.x) + 3} y={M.t + 9} fontSize="9" fill={INK2}>{m.label}</text>
          </g>
        ))}
        {p.series.map((s) => (
          <polyline
            key={s.name}
            fill="none"
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dashed ? "5 4" : undefined}
            strokeLinejoin="round"
            points={s.points.filter((d) => !p.logY || d[1] > 0).map((d) => `${sx(d[0])},${sy(d[1])}`).join(" ")}
          />
        ))}
        {p.cursorX != null && p.cursorX >= x0 && p.cursorX <= x1 && (
          <line x1={sx(p.cursorX)} x2={sx(p.cursorX)} y1={M.t} y2={H - M.b} stroke="#e6eaf2" strokeWidth={1} />
        )}
        {hover != null && hover >= x0 && hover <= x1 && (
          <g pointerEvents="none">
            <line x1={sx(hover)} x2={sx(hover)} y1={M.t} y2={H - M.b} stroke={AXIS} />
            {p.series.map((s) => {
              const d = nearest(s, hover);
              return <circle key={s.name} cx={sx(d[0])} cy={sy(d[1])} r={4} fill={s.color} stroke="#15223d" strokeWidth={2} />;
            })}
          </g>
        )}
      </svg>
      {hover != null && hover >= x0 && hover <= x1 && (
        <div className="tooltip small">
          <span className="faint">{fx(hover)}</span>
          {p.series.map((s) => (
            <span key={s.name}>
              <span className="swatch" style={{ background: s.color }} /> {p.series.length > 1 ? `${s.name}: ` : ""}
              <b className="data">{fy(nearest(s, hover)[1])}</b>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function Bars({ rows, format, color = "#338ced" }: { rows: { label: string; value: number }[]; format?: (v: number) => string; color?: string }) {
  const max = Math.max(...rows.map((r) => r.value), 1e-12);
  const f = format ?? ((v: number) => v.toLocaleString());
  return (
    <div className="bars" role="list">
      {rows.map((r) => (
        <div key={r.label} className="bar-row" role="listitem" title={`${r.label}: ${f(r.value)}`}>
          <span className="small muted bar-label">{r.label}</span>
          <span className="bar-track">
            <span className="bar-fill" style={{ width: `${Math.max(1.5, (100 * r.value) / max)}%`, background: color }} />
          </span>
          <span className="small data bar-val">{f(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

export function Scatter({ points, xLabel, yLabel, color = "#338ced" }: { points: [number, number][]; xLabel: string; yLabel: string; color?: string }) {
  const W = 320, H = 220, M = 34;
  const [hover, setHover] = useState<number | null>(null);
  const max = Math.max(...points.flat(), 1);
  const s = (v: number) => M + (v / max) * (W - M - 8);
  const sy = (v: number) => H - M + 6 - (v / max) * (H - M - 8);
  const t = ticks(0, max, 4);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} vs ${xLabel}`}>
        {t.map((v) => (
          <g key={v}>
            <line x1={M} x2={W - 8} y1={sy(v)} y2={sy(v)} stroke={GRID} />
            <text x={M - 4} y={sy(v) + 3} fontSize="9" textAnchor="end" fill={INK2}>{v}</text>
            <text x={s(v)} y={H - M + 18} fontSize="9" textAnchor="middle" fill={INK2}>{v}</text>
          </g>
        ))}
        <line x1={s(0)} y1={sy(0)} x2={s(max)} y2={sy(max)} stroke={AXIS} strokeDasharray="4 3" />
        {points.map((p, k) => (
          <circle key={k} cx={s(p[0])} cy={sy(p[1])} r={hover === k ? 5 : 3} fill={color} fillOpacity={0.75} stroke="#15223d" strokeWidth={1}
            onMouseEnter={() => setHover(k)} onMouseLeave={() => setHover(null)} />
        ))}
        <text x={W / 2} y={H - 2} fontSize="10" textAnchor="middle" fill={INK2}>{xLabel}</text>
        <text x={10} y={H / 2} fontSize="10" textAnchor="middle" fill={INK2} transform={`rotate(-90 10 ${H / 2})`}>{yLabel}</text>
      </svg>
      {hover != null && (
        <div className="tooltip small">
          {xLabel}: <b className="data">{points[hover][0].toFixed(3)}</b> · {yLabel}: <b className="data">{points[hover][1].toFixed(3)}</b>
        </div>
      )}
    </div>
  );
}

/** Encounter plane: covariance ellipses (1-3 sigma), miss point(s), hard-body disc. */
export function BPlane({ miss, C2, hbrKm, after }: { miss: [number, number]; C2: number[][]; hbrKm: number; after?: [number, number] | null }) {
  const W = 300, H = 230;
  const geom = useMemo(() => {
    const a = C2[0][0], b = C2[0][1], d = C2[1][1];
    const tr = a + d, det = a * d - b * b;
    const l1 = tr / 2 + Math.sqrt(Math.max(tr * tr / 4 - det, 0));
    const l2 = tr / 2 - Math.sqrt(Math.max(tr * tr / 4 - det, 0));
    const ang = Math.atan2(l1 - a, b || 1e-30);
    return { s1: Math.sqrt(Math.max(l1, 0)), s2: Math.sqrt(Math.max(l2, 0)), ang };
  }, [C2]);
  const extent = Math.max(3 * geom.s1, Math.hypot(...miss) * 1.25, after ? Math.hypot(...after) * 1.15 : 0, hbrKm * 4);
  const scale = (Math.min(W, H) / 2 - 14) / extent;
  const cx = W / 2, cy = H / 2;
  const P = (v: [number, number]) => [cx + v[0] * scale, cy - v[1] * scale];
  const unit = extent < 2 ? 1000 : 1;
  const unitLabel = unit === 1000 ? "m" : "km";
  const tickV = ticks(0, extent * unit, 3).filter((v) => v > 0);
  const [mx, my] = P(miss);
  const deg = (-geom.ang * 180) / Math.PI;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="bplane" role="img" aria-label="Encounter plane: uncertainty ellipses, miss vector and hard-body radius">
      <line x1={0} x2={W} y1={cy} y2={cy} stroke={GRID} />
      <line x1={cx} x2={cx} y1={0} y2={H} stroke={GRID} />
      {tickV.map((v) => (
        <text key={v} x={cx + (v / unit) * scale} y={cy + 11} fontSize="8" textAnchor="middle" fill={INK2}>{v}{unitLabel}</text>
      ))}
      {[3, 2, 1].map((k) => (
        <ellipse key={k} cx={mx} cy={my} rx={k * geom.s1 * scale} ry={k * geom.s2 * scale} transform={`rotate(${deg} ${mx} ${my})`}
          fill={k === 1 ? "rgba(51,140,237,0.16)" : "none"} stroke="#338ced" strokeOpacity={0.9 - k * 0.2} strokeWidth={1.2} />
      ))}
      <circle cx={cx} cy={cy} r={Math.max(hbrKm * scale, 2.5)} fill="#dc3c3d" stroke="#0d1830" strokeWidth={1} />
      <line x1={cx} y1={cy} x2={mx} y2={my} stroke="#e6eaf2" strokeWidth={1} strokeDasharray="3 3" />
      <circle cx={mx} cy={my} r={4} fill="#e6eaf2" stroke="#0d1830" strokeWidth={2} />
      {after && (() => {
        const [ax, ay] = P(after);
        return (
          <g>
            <line x1={mx} y1={my} x2={ax} y2={ay} stroke="#00a888" strokeWidth={1.5} markerEnd="url(#arr)" />
            <circle cx={ax} cy={ay} r={4.5} fill="#00a888" stroke="#0d1830" strokeWidth={2} />
          </g>
        );
      })()}
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#00a888" />
        </marker>
      </defs>
    </svg>
  );
}
