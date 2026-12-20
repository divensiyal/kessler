import type { Conjunction, EventDetail as Detail } from "../lib/data";
import { BPlane, LineChart } from "../components/charts";
import { RISK, SERIES, TYPE_LABEL } from "../lib/colors";
import { fmtDist, fmtOdds, fmtPc, fmtRel, fmtUTC } from "../lib/format";
import { RiskBadge } from "./ConjunctionList";

interface Props {
  conj: Conjunction;
  detail: Detail | null;
  loading: boolean;
  simMs: number;
  onClose: () => void;
  onPlay: () => void;
  onAtTca: () => void;
  onFly: (mode: "overview" | "close") => void;
}

function dirLabel(dv: number[]): string {
  const [r, t, n] = dv;
  const a = [Math.abs(r), Math.abs(t), Math.abs(n)];
  const k = a.indexOf(Math.max(...a));
  return k === 1 ? (t > 0 ? "prograde (along-track, speeding up)" : "retrograde (along-track, slowing down)") : k === 0 ? (r > 0 ? "radial out" : "radial in") : "cross-track";
}

export default function EventDetail({ conj, detail, loading, simMs, onClose, onPlay, onAtTca, onFly }: Props) {
  const tca = Date.parse(conj.tca);
  const plan = detail?.plan;
  const curve = detail
    ? detail.distance_km.map((d, k) => [(Date.parse(detail.t0) + k * detail.step_s * 1000 - tca) / 1000, d] as [number, number])
    : [];
  const objs = detail?.objects;
  return (
    <aside className="panel detail" aria-label="Conjunction detail">
      <div className="detail-head">
        <div>
          <RiskBadge risk={conj.risk} />
          <h2>{conj.name_1} <span className="faint">×</span> {conj.name_2}</h2>
          <p className="small muted">
            Closest approach {fmtUTC(conj.tca)} · {fmtRel(tca, simMs)}
          </p>
        </div>
        <button className="btn" onClick={onClose} aria-label="Close detail">✕</button>
      </div>
      <div className="detail-actions">
        <button className="btn primary" onClick={onPlay}>▶ Play the approach</button>
        <button className="btn" onClick={onAtTca}>At TCA</button>
        <button className="btn" onClick={() => onFly("close")}>Zoom to encounter</button>
        <button className="btn" onClick={() => onFly("overview")}>Overview</button>
      </div>

      <dl className="kv big">
        <div><dt>Miss distance</dt><dd className="data">{fmtDist(conj.miss_km)}</dd></div>
        <div><dt>Collision probability</dt><dd className="data" style={{ color: RISK[conj.risk] }}>{fmtPc(conj.pc)}</dd></div>
        <div><dt>Relative speed</dt><dd className="data">{conj.rel_speed_km_s.toFixed(2)} km/s</dd></div>
        <div><dt>Odds</dt><dd className="data">{fmtOdds(conj.pc)}</dd></div>
      </dl>
      <dl className="kv">
        <div><dt>Radial / in-track / cross-track</dt><dd className="data">{fmtDist(conj.dR_km)} / {fmtDist(conj.dT_km)} / {fmtDist(conj.dN_km)}</dd></div>
        <div><dt>Hard-body radius (combined)</dt><dd className="data">{conj.hbr_m.toFixed(1)} m</dd></div>
        <div><dt>Pc without storm widening</dt><dd className="data">{fmtPc(conj.pc_no_storm)}{conj.storm_km ? ` (storm adds up to ${fmtDist(conj.storm_km)} in-track)` : ""}</dd></div>
        {conj.pc < conj.pc_no_storm * 0.95 && (
          <div><dt className="small">Why lower with the storm?</dt><dd className="small muted">the miss is small next to the uncertainty, so widening spreads probability away from the hard body ("dilution")</dd></div>
        )}
        {conj.miss_ml_km != null && <div><dt>Miss after ML error correction</dt><dd className="data">{fmtDist(conj.miss_ml_km)}</dd></div>}
        <div><dt>1σ position error at TCA (R/T/N)</dt><dd className="data">
          {fmtDist(conj.sig1_R)}/{fmtDist(conj.sig1_T)}/{fmtDist(conj.sig1_N)} · {fmtDist(conj.sig2_R)}/{fmtDist(conj.sig2_T)}/{fmtDist(conj.sig2_N)}
        </dd></div>
        <div><dt>Element-set age at TCA</dt><dd className="data">{conj.dt1_days.toFixed(1)} d · {conj.dt2_days.toFixed(1)} d</dd></div>
      </dl>
      {objs && (
        <div className="obj-pair">
          {objs.map((o, k) => (
            <div key={o.norad} className="obj-card">
              <span className="small faint">{k === 0 ? "Object 1 (white)" : "Object 2 (amber)"}</span>
              <b>{o.name}</b>
              <span className="small muted">
                NORAD {o.norad} · {[...new Set([TYPE_LABEL[o.type] ?? o.type, o.category, o.operator].filter(Boolean))].join(" · ")}
              </span>
              <span className="small muted data">{Math.round(o.perigee_km)}–{Math.round(o.apogee_km)} km · {o.inclination.toFixed(1)}° · {o.maneuverable ? "can manoeuvre" : "cannot manoeuvre"}</span>
            </div>
          ))}
        </div>
      )}
      {loading && <p className="small faint">Loading encounter geometry…</p>}
      {!conj.detail && <p className="small faint">3D geometry is published for the top events only.</p>}
      {detail && (
        <>
          <section className="sub-section">
            <h3>Approach timeline</h3>
            <p className="small muted">Distance between the two objects in the 15 minutes either side of closest approach (SGP4).</p>
            <LineChart
              series={[{ name: "distance", color: SERIES.before, points: curve }]}
              logY
              yFormat={(y) => fmtDist(y)}
              xFormat={(x) => `${x > 0 ? "+" : ""}${Math.round(x / 60)} min`}
              xMarkers={[{ x: 0, label: "TCA" }]}
              cursorX={(simMs - tca) / 1000}
              yLabel="distance"
            />
          </section>
          <section className="sub-section">
            <h3>Encounter plane</h3>
            <p className="small muted">
              Looking along the relative velocity. The ellipses are 1, 2 and 3σ of where object 2 may really be; the red disc is the
              hard-body radius around object 1. Pc is the share of the probability inside the disc.
              {plan?.feasible ? " Green: position after the avoidance burn." : ""}
            </p>
            <BPlane miss={detail.bplane.miss} C2={detail.bplane.C2} hbrKm={detail.bplane.hbr_km} after={plan?.feasible ? plan.bplane.after : null} />
          </section>
        </>
      )}
      {plan && (
        <section className="sub-section maneuver">
          <h3>Smallest avoidance manoeuvre</h3>
          {plan.feasible ? (
            <>
              <p className="small muted">
                Object {plan.maneuvering} burns <b className="data">{(plan.dv_m_s * 1000).toFixed(1)} mm/s</b> {dirLabel(plan.dv_rtn_m_s)}{" "}
                {plan.lead_orbits} orbit{plan.lead_orbits === 1 ? "" : "s"} before closest approach ({fmtUTC(plan.burn_unix * 1000)}).
              </p>
              <dl className="kv">
                <div><dt>Collision probability</dt><dd className="data">{fmtPc(plan.pc_before)} → <span style={{ color: RISK.green }}>{fmtPc(plan.pc_after)}</span></dd></div>
                <div><dt>Miss distance</dt><dd className="data">{fmtDist(plan.miss_before_km)} → {fmtDist(plan.miss_after_km)}</dd></div>
                <div><dt>Burn (radial, in-track, cross-track)</dt><dd className="data">{plan.dv_rtn_m_s.map((v) => (v * 1000).toFixed(1)).join(", ")} mm/s</dd></div>
                <div><dt>TCA shift</dt><dd className="data">{plan.tca_shift_s.toFixed(1)} s</dd></div>
              </dl>
              <LineChart
                series={[
                  { name: "before", color: SERIES.before, points: plan.curve.t_s.map((t, k) => [t, plan.curve.before_km[k]]) },
                  { name: "after burn", color: SERIES.after, points: plan.curve.t_s.map((t, k) => [t, plan.curve.after_km[k]]) },
                ]}
                logY
                yFormat={(y) => fmtDist(y)}
                xFormat={(x) => `${x > 0 ? "+" : ""}${Math.round(x / 60)} min`}
                xMarkers={[{ x: 0, label: "TCA" }]}
                yLabel="distance before and after the burn"
              />
              {plan.tradeoff.length > 1 && (
                <>
                  <p className="small muted">Earlier burns need less Δv (half-orbit leads move the satellite radially, the most effective direction):</p>
                  <LineChart
                    series={[{ name: "Δv needed", color: SERIES.after, points: plan.tradeoff.map((d) => [d.lead_orbits, d.dv_mm_s]) }]}
                    xFormat={(x) => `${x} orb`}
                    yFormat={(y) => `${y.toFixed(0)} mm/s`}
                    height={120}
                    yLabel="delta-v vs lead time"
                  />
                </>
              )}
            </>
          ) : (
            <p className="small muted">No burn before TCA reaches the target (too late to act, or neither object can manoeuvre).</p>
          )}
        </section>
      )}
      {!plan && conj.risk !== "green" && !conj.maneuverable && (
        <p className="notice small">Neither object can manoeuvre: nobody can act on this one. Encounters like this are what drives the Kessler syndrome.</p>
      )}
    </aside>
  );
}
