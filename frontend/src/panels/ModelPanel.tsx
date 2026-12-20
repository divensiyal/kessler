import type { ModelFile, SpaceWeatherFile } from "../lib/data";
import { Bars, LineChart } from "../components/charts";
import { RISK, SERIES } from "../lib/colors";
import { num, pct } from "../lib/format";

function sigma(p: [number, number, number], dt: number) {
  return Math.sqrt(p[0] ** 2 + (p[1] * dt) ** 2 + (p[2] * dt * dt) ** 2);
}

const PRIORS: Record<string, Record<"R" | "T" | "N", [number, number, number]>> = {
  "LEO-mid|PAY": { R: [0.08, 0.04, 0.006], T: [0.3, 0.3, 0.15], N: [0.08, 0.03, 0] },
};

export default function ModelPanel({ m, sw }: { m: ModelFile | null; sw: SpaceWeatherFile | null }) {
  const em = m?.error_model;
  const key = m && Object.keys(m.uncertainty.params).length ? (m.uncertainty.params["LEO-mid|PAY"] ? "LEO-mid|PAY" : Object.keys(m.uncertainty.params)[0]) : "LEO-mid|PAY";
  const params = m?.uncertainty.params[key] ?? PRIORS["LEO-mid|PAY"];
  const fitted = !!m?.uncertainty.params[key];
  const dts = Array.from({ length: 29 }, (_, k) => k * 0.25);
  const now = Date.now();
  const kp = sw?.series.map((s) => [(Date.parse(s.time) - now) / 86400000, s.kp] as [number, number]) ?? [];
  return (
    <div className="tab-body">
      <h3>Space weather</h3>
      {sw ? (
        <>
          <p className="small muted">
            Kp index, observed and forecast (source: {sw.source}). Storms heat and expand the upper atmosphere; drag rises and
            low satellites fall behind their predictions, so in-track uncertainty is widened during forecast storms.
            {sw.notes.length ? ` ${sw.notes.join(" ")}` : ""}
          </p>
          <LineChart
            series={[{ name: "Kp", color: SERIES.before, points: kp }]}
            xFormat={(x) => (Math.abs(x) < 0.05 ? "now" : `${x > 0 ? "+" : ""}${x.toFixed(0)} d`)}
            yFormat={(y) => y.toFixed(0)}
            yMin={0}
            yMax={9}
            hLines={[{ y: 5, label: "G1 storm (Kp 5)", color: RISK.yellow }]}
            xMarkers={[{ x: 0, label: "now" }]}
            bands={sw.storms.map((s) => ({ x0: (Date.parse(s.start) - now) / 86400000, x1: (Date.parse(s.end) - now) / 86400000, label: `G${s.g_scale}` }))}
            yLabel="Kp index"
          />
        </>
      ) : (
        <p className="small faint">No space-weather data yet.</p>
      )}
      <h3>Uncertainty from TLE history</h3>
      <p className="small muted">
        Public TLEs carry no error bars, so each object's recent element sets are compared with each other: the older one,
        propagated to the newer one's epoch, misses by a few hundred metres to kilometres. Fitting σ(Δt)² = a² + (bΔt)² + (cΔt²)²
        per orbit class gives the covariance used for Pc. Class {key}: {fitted ? `fitted from ${num(m?.uncertainty.n_pairs[key])} pairs` : "literature-scale prior (history still accumulating)"}.
      </p>
      <LineChart
        series={(["R", "T", "N"] as const).map((ax, k) => ({
          name: ax === "R" ? "radial" : ax === "T" ? "in-track" : "cross-track",
          color: ["#338ced", "#e76624", "#00a888"][k],
          points: dts.map((d) => [d, sigma(params[ax], d)] as [number, number]),
        }))}
        logY
        xFormat={(x) => `${x} d`}
        yFormat={(y) => (y < 1 ? `${Math.round(y * 1000)} m` : `${y.toFixed(1)} km`)}
        yLabel="1-sigma position error vs propagation time"
      />
      <h3>ML error correction</h3>
      {em?.status === "active" || em?.test_after ? (
        <>
          <p className="small muted">
            Gradient-boosted trees learn the typical SGP4 error (radial / in-track / cross-track) from the older TLE, propagation time
            and space weather, tested on later observations it never saw. Status: <b>{em.status}</b>.
          </p>
          <div className="kpis">
            <div><span className="kpi data">{pct(em.improvement_median, 0)}</span><span className="small muted">smaller median error on held-out later data</span></div>
            <div><span className="kpi data">{em.test_before?.median_km.toFixed(2)} → {em.test_after?.median_km.toFixed(2)} km</span><span className="small muted">median position error</span></div>
          </div>
          {em.test_before && em.test_after && (
            <table className="data-table">
              <thead><tr><th>Propagation time</th><th className="num">SGP4</th><th className="num">SGP4 + ML</th><th className="num">pairs</th></tr></thead>
              <tbody>
                {em.test_before.by_dt.map((b, k) => (
                  <tr key={b.dt}><td>{b.dt}</td><td className="num">{b.median_km?.toFixed(2) ?? "—"} km</td><td className="num">{em.test_after!.by_dt[k].median_km?.toFixed(2) ?? "—"} km</td><td className="num">{num(b.n)}</td></tr>
                ))}
              </tbody>
            </table>
          )}
          {em.feature_importance && (
            <Bars rows={Object.entries(em.feature_importance).slice(0, 8).map(([label, value]) => ({ label, value }))} format={(v) => `${(v * 1000).toFixed(0)} m`} />
          )}
        </>
      ) : (
        <p className="small muted">
          Collecting training data: {num(em?.rows_available ?? 0)} of {num(em?.min_rows ?? 3000)} TLE pairs so far. The model trains once
          the 2-hourly watch has archived enough consecutive element sets (a couple of days), and is only switched on if it beats plain SGP4
          on held-out later data.
        </p>
      )}
    </div>
  );
}
