import type { Validation } from "../lib/data";
import { Scatter } from "../components/charts";
import { fmtAge, num, pct } from "../lib/format";

export default function ValidationPanel({ v }: { v: Validation | null }) {
  if (!v) return <p className="small faint tab-body">No validation yet.</p>;
  if (v.error) return <p className="notice error small tab-body">SOCRATES unavailable: {v.error}</p>;
  const same = v.range_diff_m_same_tle;
  return (
    <div className="tab-body">
      <p className="small muted">
        CelesTrak SOCRATES screens active satellites against the catalog for 7 days and lists every approach under 5 km.
        Kessler's events are matched to SOCRATES's by object pair and time of closest approach (±2 min). Updated {fmtAge(v.updated)}.
      </p>
      <div className="kpis">
        <div><span className="kpi data">{pct(v.recall_same_tle, 0)}</span><span className="small muted">found, when both used the same element sets ({num(v.same_tle_events)})</span></div>
        <div><span className="kpi data">{same ? `${same.median_abs.toFixed(2)} m` : "—"}</span><span className="small muted">median miss-distance difference, same element sets</span></div>
        <div><span className="kpi data">{pct(v.recall_fast, 0)}</span><span className="small muted">found overall (SOCRATES ran on older element sets)</span></div>
        <div><span className="kpi data">{pct(v.coverage, 0)}</span><span className="small muted">of SOCRATES events whose objects are in our catalog</span></div>
      </div>
      <table className="data-table">
        <tbody>
          <tr><td>SOCRATES events in our window</td><td className="num">{num(v.socrates_events_in_window)}</td></tr>
          <tr><td>…with both objects in our catalog</td><td className="num">{num(v.covered_events)}</td></tr>
          <tr><td>…matched by Kessler</td><td className="num">{num(v.matched)}</td></tr>
          <tr><td>TCA difference (median, all matches)</td><td className="num">{v.tca_diff_s ? `${v.tca_diff_s.median_abs.toFixed(2)} s` : "—"}</td></tr>
          <tr><td>Miss difference, same element sets (median / 90th pct)</td><td className="num">{same ? `${same.median_abs.toFixed(2)} / ${same.p90_abs.toFixed(2)} m` : "—"}</td></tr>
          <tr><td>Miss difference, different element sets (median)</td><td className="num">{v.range_diff_m_different_tle ? `${num(v.range_diff_m_different_tle.median_abs)} m` : "—"}</td></tr>
          <tr><td>Replay with SOCRATES's own element sets (from our history)</td><td className="num">{v.replay?.events ? `${num(v.replay.events)} events, median ${v.replay.range_diff_m?.median_abs.toFixed(2)} m` : v.replay?.note ?? "—"}</td></tr>
          {v.max_prob_same_tle && <tr><td>Max-Pc rank correlation (Spearman)</td><td className="num">{v.max_prob_same_tle.spearman.toFixed(2)}</td></tr>}
        </tbody>
      </table>
      <p className="small muted">
        Reading it: with identical inputs the two screenings agree to fractions of a metre, so the remaining differences come
        from input data. SOCRATES runs on its own schedule with element sets up to a few days old, and Starlink and others
        manoeuvre in between, so approaches move or disappear.
      </p>
      {v.scatter && v.scatter.length > 0 && (
        <Scatter points={v.scatter.map((s) => [s.socrates_km, s.ours_km])} xLabel="SOCRATES miss (km)" yLabel="Kessler miss (km)" />
      )}
    </div>
  );
}
