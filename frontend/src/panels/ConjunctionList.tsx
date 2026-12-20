import { useMemo, useState } from "react";
import type { Conjunction, Summary } from "../lib/data";
import { RISK, RISK_LABEL } from "../lib/colors";
import { fmtDist, fmtPc, fmtRel, num } from "../lib/format";

interface Props {
  events: Conjunction[];
  summary: Summary | null;
  selected: string | null;
  onSelect: (c: Conjunction) => void;
  now: number;
}

type RiskFilter = "all" | "red" | "yellow";
type PairFilter = "all" | "debris" | "payloads";

export function RiskBadge({ risk }: { risk: Conjunction["risk"] }) {
  const icon = risk === "red" ? "▲" : risk === "yellow" ? "●" : "○";
  return (
    <span className={`risk-badge ${risk}`} style={{ color: RISK[risk] }}>
      <span aria-hidden="true">{icon}</span> {RISK_LABEL[risk]}
    </span>
  );
}

export default function ConjunctionList({ events, summary, selected, onSelect, now }: Props) {
  const [risk, setRisk] = useState<RiskFilter>("all");
  const [pair, setPair] = useState<PairFilter>("all");
  const [fleet, setFleet] = useState(false);
  const [q, setQ] = useState("");
  const [limit, setLimit] = useState(150);
  const rows = useMemo(() => {
    const needle = q.trim().toUpperCase();
    return events.filter((c) => {
      if (!fleet && c.intra_fleet) return false;
      if (risk !== "all" && c.risk !== risk) return false;
      if (pair === "debris" && !c.pair_type.includes("DEB")) return false;
      if (pair === "payloads" && c.pair_type !== "PAY-PAY") return false;
      if (needle && !(`${c.name_1} ${c.name_2} ${c.norad_1} ${c.norad_2}`.toUpperCase().includes(needle))) return false;
      return true;
    });
  }, [events, risk, pair, fleet, q]);
  return (
    <div className="tab-body">
      {summary && (
        <div className="kpis">
          <div><span className="kpi data">{num(summary.encounters_total)}</span><span className="small muted">close approaches &lt; 10 km in 7 days</span></div>
          <div><span className="kpi data" style={{ color: RISK.red }}>{num(summary.by_risk.red ?? 0)}</span><span className="small muted">▲ high (Pc ≥ 10⁻⁴)</span></div>
          <div><span className="kpi data" style={{ color: RISK.yellow }}>{num(summary.by_risk.yellow ?? 0)}</span><span className="small muted">● watch (Pc ≥ 10⁻⁶)</span></div>
          <div><span className="kpi data">{summary.expected_collisions_week.toFixed(3)}</span><span className="small muted">expected collisions (ΣPc)</span></div>
        </div>
      )}
      <div className="filters">
        <input className="input" placeholder="Search name or NORAD id" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search conjunctions" />
        <div className="chips" role="group" aria-label="Risk">
          {(["all", "red", "yellow"] as RiskFilter[]).map((r) => (
            <button key={r} className="chip" aria-pressed={risk === r} onClick={() => setRisk(r)}>
              {r === "all" ? "All risks" : RISK_LABEL[r]}
            </button>
          ))}
        </div>
        <div className="chips" role="group" aria-label="Pair type">
          {(["all", "debris", "payloads"] as PairFilter[]).map((r) => (
            <button key={r} className="chip" aria-pressed={pair === r} onClick={() => setPair(r)}>
              {r === "all" ? "All pairs" : r === "debris" ? "Involves debris" : "Satellite–satellite"}
            </button>
          ))}
        </div>
        <label className="check small">
          <input type="checkbox" checked={fleet} onChange={(e) => setFleet(e.target.checked)} /> Include same-constellation pairs
          (operators like Starlink coordinate these themselves)
        </label>
      </div>
      <p className="small faint">{num(rows.length)} shown, highest collision probability first</p>
      <ul className="conj-list">
        {rows.slice(0, limit).map((c) => (
          <li key={c.id}>
            <button className="conj" aria-pressed={selected === c.id} onClick={() => onSelect(c)}>
              <span className="conj-top">
                <RiskBadge risk={c.risk} />
                <span className="small faint">{fmtRel(Date.parse(c.tca), now)}</span>
              </span>
              <span className="conj-names">{c.name_1} <span className="faint">×</span> {c.name_2}</span>
              <span className="conj-nums small">
                <span>miss <b className="data">{fmtDist(c.miss_km)}</b></span>
                <span>Pc <b className="data">{fmtPc(c.pc)}</b></span>
                <span className="faint">{c.pair_type}</span>
                {c.plan?.feasible && <span className="tag">Δv {(c.plan.dv_m_s * 1000).toFixed(0)} mm/s</span>}
              </span>
            </button>
          </li>
        ))}
      </ul>
      {rows.length > limit && <button className="btn" onClick={() => setLimit(limit + 200)}>Show more</button>}
    </div>
  );
}
