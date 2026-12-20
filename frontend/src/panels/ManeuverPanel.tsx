import { useState } from "react";
import type { ManeuversFile } from "../lib/data";
import { Bars } from "../components/charts";
import { fmtAge, fmtUTC, num } from "../lib/format";

export default function ManeuverPanel({ data, onFind }: { data: ManeuversFile | null; onFind: (norad: number) => void }) {
  const [unexpected, setUnexpected] = useState(true);
  if (!data) return <p className="small faint tab-body">No manoeuvre data yet.</p>;
  const events = data.events.filter((e) => !unexpected || !e.routine);
  const s = data.stats;
  return (
    <div className="tab-body">
      <p className="small muted">
        Every 2 hours, each new element set is compared with where the previous one said the object would be. A jump much
        larger than normal TLE noise (Mahalanobis distance against the fitted uncertainty), together with a change in orbit
        size or tilt that drag can't explain, is flagged; an Isolation Forest ranks how unusual each change is. Updated {fmtAge(data.updated)}.
      </p>
      <div className="kpis">
        <div><span className="kpi data">{num(s.checked_this_run)}</span><span className="small muted">new element sets checked</span></div>
        <div><span className="kpi data">{num(s.flagged_this_run)}</span><span className="small muted">flagged this run</span></div>
        <div><span className="kpi data">{num(s.flagged_30d)}</span><span className="small muted">flagged in 30 days</span></div>
        <div><span className="kpi data">{num(s.non_routine_30d)}</span><span className="small muted">outside constellations</span></div>
      </div>
      {Object.keys(s.by_kind).length > 0 && (
        <Bars rows={Object.entries(s.by_kind).map(([label, value]) => ({ label, value }))} />
      )}
      <label className="check small">
        <input type="checkbox" checked={unexpected} onChange={(e) => setUnexpected(e.target.checked)} /> Hide routine constellation station-keeping
      </label>
      {events.length === 0 && <p className="small faint">Nothing flagged yet: the watch needs two element sets per object, so detections start after its first runs.</p>}
      <ul className="man-list">
        {events.slice(0, 200).map((e) => (
          <li key={`${e.NORAD_CAT_ID}-${e.epoch_new}`}>
            <button className="conj" onClick={() => onFind(e.NORAD_CAT_ID)}>
              <span className="conj-top">
                <span className="tag">{e.kind}</span>
                <span className="small faint">{fmtUTC(e.epoch_new)}</span>
              </span>
              <span className="conj-names">{e.OBJECT_NAME} <span className="faint small">#{e.NORAD_CAT_ID}</span></span>
              <span className="conj-nums small">
                <span>Δv ≈ <b className="data">{e.dv_est_m_s < 1 ? `${(e.dv_est_m_s * 100).toFixed(0)} cm/s` : `${e.dv_est_m_s.toFixed(1)} m/s`}</b></span>
                <span>Δa <b className="data">{e.da_km.toFixed(2)} km</b></span>
                <span>Δi <b className="data">{e.di_deg.toFixed(3)}°</b></span>
                <span className="faint">{e.mahalanobis.toFixed(0)}σ · seen {e.latency_h.toFixed(1)} h after epoch</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
