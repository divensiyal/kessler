import type { LaunchesFile, LaunchResult } from "../lib/data";
import { RISK } from "../lib/colors";
import { fmtUTC } from "../lib/format";

function WindowBar({ l }: { l: LaunchResult }) {
  const n = l.timeline.length;
  return (
    <div className="window-bar" role="img" aria-label={`${l.closed_minutes} of ${l.screened_minutes} minutes closed`}>
      {l.timeline.map((m) => (
        <span
          key={m.t}
          className="window-min"
          style={{ background: m.closed ? RISK.red : RISK.green, width: `${100 / n}%` }}
          title={`${fmtUTC(m.t, false)} ${m.closed ? "closed" : "open"}${m.min_km != null ? ` · nearest ${m.min_km} km (${m.closest})` : ""}${m.crewed_km != null ? ` · crewed station ${m.crewed_km} km` : ""}`}
        />
      ))}
    </div>
  );
}

export default function LaunchPanel({ data }: { data: LaunchesFile | null }) {
  if (!data) return <p className="small faint tab-body">No launch data yet.</p>;
  return (
    <div className="tab-body">
      <p className="small muted">
        For each launch in the next 7 days (Launch Library 2), an estimated trajectory is flown from every minute of its window
        and screened against the catalog over the first orbit: stand-off of {data.launches[0]?.radii_km.crewed ?? 200} km from
        crewed stations, {data.launches[0]?.radii_km.active ?? 25} km from active satellites,{" "}
        {data.launches[0]?.radii_km.other ?? 5} km from everything else. Hover a minute for the nearest object. Trajectories are
        estimates from the target orbit class, not the real flight plan.
      </p>
      {data.error && <p className="notice error small">Launch data unavailable: {data.error}</p>}
      {data.launches.map((l) => (
        <div key={l.id} className="launch">
          <div className="launch-head">
            <b>{l.name}</b>
            <span className="small faint">{l.status}</span>
          </div>
          <span className="small muted">{l.location} · {l.orbit_class} · NET {fmtUTC(l.net)}</span>
          <span className="small muted data">
            assumed: {Math.round(l.assumed_orbit.alt)} km, {l.assumed_orbit.inclination_deg.toFixed(1)}° ({l.assumed_orbit.why}), azimuth {l.assumed_orbit.azimuth_deg.toFixed(0)}°
          </span>
          <WindowBar l={l} />
          <span className="small">
            <span style={{ color: RISK.green }}>■</span> open {l.screened_minutes - l.closed_minutes} min ·{" "}
            <span style={{ color: RISK.red }}>■</span> closed {l.closed_minutes} min
            {l.instantaneous ? " · instantaneous window: shown ±20 min to illustrate a slip" : ""}
          </span>
        </div>
      ))}
      {data.launches.length === 0 && !data.error && <p className="small faint">No launches with a firm window in the next 7 days.</p>}
    </div>
  );
}
