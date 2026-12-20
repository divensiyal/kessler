import type { RunRec } from "../lib/data";
import { Bars } from "../components/charts";
import { CSV_URL, REPO_URL } from "../lib/data";
import { fmtAge, num } from "../lib/format";

export default function SystemPanel({ runs }: { runs: RunRec[] }) {
  const lastDaily = [...runs].reverse().find((r) => r.kind === "daily");
  const sc = lastDaily?.info.screening as Record<string, unknown> | undefined;
  const cat = lastDaily?.info.catalog as Record<string, unknown> | undefined;
  return (
    <div className="tab-body">
      <p className="small muted">
        Heavy computation runs as scheduled batch jobs on GitHub Actions (daily screening; manoeuvre watch every 2 hours) and the
        site serves the precomputed files. Screening jobs are spread over workers through a Redis queue (or Modal containers).
      </p>
      {lastDaily && (
        <>
          <h3>Last daily run · {fmtAge(lastDaily.started)} · {lastDaily.ok ? "OK" : "FAILED"}</h3>
          <Bars rows={lastDaily.stages.map((s) => ({ label: `${s.ok ? "" : "✕ "}${s.name}`, value: s.seconds }))} format={(v) => `${v.toFixed(1)} s`} />
          <table className="data-table">
            <tbody>
              {cat && <tr><td>Catalog</td><td className="num">{num(cat.objects as number)} objects ({String(cat.gp_source)}), {Math.round((cat.coverage as number) * 100)}% of on-orbit SATCAT</td></tr>}
              {sc && <tr><td>Executor</td><td className="num">{String(sc.executor)} · {String(sc.workers)} workers · {String(sc.jobs)} jobs</td></tr>}
              {sc && <tr><td>Screening wall time / CPU time</td><td className="num">{String(sc.wall_seconds ?? "—")} s / {String(sc.job_seconds_total ?? "—")} s</td></tr>}
              {sc && <tr><td>Kernel candidates → encounters</td><td className="num">{num(sc.candidates as number)}</td></tr>}
              {sc?.jobs_by_worker ? <tr><td>Jobs per worker</td><td className="num">{Object.entries(sc.jobs_by_worker as Record<string, number>).map(([w, n]) => `${w}: ${n}`).join(" · ")}</td></tr> : null}
            </tbody>
          </table>
        </>
      )}
      <h3>Recent runs</h3>
      <table className="data-table">
        <thead><tr><th>Run</th><th>Started</th><th className="num">Duration</th><th>Status</th></tr></thead>
        <tbody>
          {[...runs].reverse().slice(0, 25).map((r) => (
            <tr key={r.run_id + r.kind}>
              <td>{r.kind}</td>
              <td>{fmtAge(r.started)}</td>
              <td className="num">{r.seconds.toFixed(0)} s</td>
              <td>
                {!r.ok
                  ? `✕ ${r.stages.find((s) => !s.ok)?.name ?? "failed"}`
                  : r.info?.skipped
                    ? "✓ no new data"
                    : "✓ ok"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="small">
        <a href={CSV_URL}>Download the full conjunction list (CSV)</a> · <a href={REPO_URL}>Source on GitHub</a> ·{" "}
        <a href={`${REPO_URL}/actions`}>Pipeline runs</a>
      </p>
    </div>
  );
}
