import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Globe, { GlobeBoundary, simNow, type ClockState } from "./globe/Globe";
import TimeControl from "./components/TimeControl";
import ConjunctionList from "./panels/ConjunctionList";
import EventDetailPanel from "./panels/EventDetail";
import ManeuverPanel from "./panels/ManeuverPanel";
import LaunchPanel from "./panels/LaunchPanel";
import ValidationPanel from "./panels/ValidationPanel";
import ModelPanel from "./panels/ModelPanel";
import SystemPanel from "./panels/SystemPanel";
import {
  REPO_URL,
  getJSON,
  getObjects,
  type Conjunction,
  type ConjunctionsFile,
  type EventDetail,
  type LaunchesFile,
  type ManeuversFile,
  type ModelFile,
  type Objects,
  type RunRec,
  type SpaceWeatherFile,
  type Summary,
  type Validation,
} from "./lib/data";
import { TYPE_COLORS, TYPE_LABEL } from "./lib/colors";
import { fmtAge, fmtDist, num } from "./lib/format";

type Tab = "conjunctions" | "maneuvers" | "launches" | "validation" | "models" | "system";
const TABS: { id: Tab; label: string }[] = [
  { id: "conjunctions", label: "Conjunctions" },
  { id: "maneuvers", label: "Manoeuvres" },
  { id: "launches", label: "Launches" },
  { id: "validation", label: "Validation" },
  { id: "models", label: "Models" },
  { id: "system", label: "System" },
];
const TYPE_CODES: Record<string, number> = { PAY: 0, "R/B": 1, DEB: 2, UNK: 3 };

function optional<T>(p: Promise<T>): Promise<T | null> {
  return p.catch(() => null);
}

export default function App() {
  const [objects, setObjects] = useState<Objects | null>(null);
  const [conj, setConj] = useState<ConjunctionsFile | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [maneuvers, setManeuvers] = useState<ManeuversFile | null>(null);
  const [launches, setLaunches] = useState<LaunchesFile | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [sw, setSw] = useState<SpaceWeatherFile | null>(null);
  const [model, setModel] = useState<ModelFile | null>(null);
  const [runs, setRuns] = useState<RunRec[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("conjunctions");
  const [selected, setSelected] = useState<Conjunction | null>(null);
  const [detail, setDetail] = useState<EventDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [focus, setFocus] = useState<{ token: number; mode: "overview" | "close" }>({ token: 0, mode: "overview" });
  const [types, setTypes] = useState<Record<string, boolean>>({ PAY: true, "R/B": true, DEB: true, UNK: true });
  const [onlyRisky, setOnlyRisky] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [hover, setHover] = useState<{ index: number; x: number; y: number } | null>(null);
  const [simMs, setSimMs] = useState(Date.now());
  const [speed, setSpeedState] = useState(1);
  const [panelOpen, setPanelOpen] = useState(true);
  const clock = useRef<ClockState>({ anchorWall: performance.now(), anchorSim: Date.now(), speed: 1 });

  useEffect(() => {
    getObjects().then(setObjects).catch((e) => setError(String(e)));
    optional(getJSON<ConjunctionsFile>("conjunctions.json")).then(setConj);
    optional(getJSON<Summary>("summary.json")).then(setSummary);
    optional(getJSON<ManeuversFile>("maneuvers.json")).then(setManeuvers);
    optional(getJSON<LaunchesFile>("launches.json")).then(setLaunches);
    optional(getJSON<Validation>("validation.json")).then(setValidation);
    optional(getJSON<SpaceWeatherFile>("spaceweather.json")).then(setSw);
    optional(getJSON<ModelFile>("model.json")).then(setModel);
    optional(getJSON<RunRec[]>("runs.json")).then((r) => setRuns(r ?? []));
  }, []);

  const setClock = useCallback((simTime: number, s: number) => {
    clock.current = { anchorWall: performance.now(), anchorSim: simTime, speed: s };
    setSpeedState(s);
    setSimMs(simTime);
  }, []);
  const setSpeed = (s: number) => setClock(simNow(clock.current), s);
  const goLive = () => setClock(Date.now(), 1);
  const shift = (sec: number) => setClock(simNow(clock.current) + sec * 1000, clock.current.speed);

  // Load the selected encounter's geometry and jump the clock to just before TCA.
  useEffect(() => {
    setDetail(null);
    if (!selected) return;
    if (!selected.detail) return;
    setLoadingDetail(true);
    getJSON<EventDetail>(`events/${selected.id}.json`)
      .then((d) => {
        setDetail(d);
        setClock(Date.parse(d.tca) - 120_000, 1);
        setFocus((f) => ({ token: f.token + 1, mode: "overview" }));
      })
      .catch(() => setDetail(null))
      .finally(() => setLoadingDetail(false));
  }, [selected, setClock]);

  // Per-object visibility for the GPU layer (type filters, "risky only",
  // and hide the selected pair's approximate dots - they are drawn exactly).
  const state = useMemo(() => {
    if (!objects) return null;
    const n = objects.meta.count;
    const s = new Float32Array(n);
    const el = objects.elements;
    const stride = objects.meta.stride;
    const typeOn = [types.PAY, types["R/B"], types.DEB, types.UNK];
    for (let k = 0; k < n; k++) {
      const t = el[k * stride + 9];
      const flags = el[k * stride + 10];
      const risky = Math.floor(flags / 2) % 2 === 1 || Math.floor(flags / 8) % 2 === 1;
      if (!typeOn[Math.min(3, Math.round(t))]) s[k] = 0;
      else if (onlyRisky && !risky) s[k] = 2;
      else s[k] = 1;
    }
    if (selected && detail) {
      s[objects.byNorad.get(selected.norad_1) ?? -1] = 0;
      s[objects.byNorad.get(selected.norad_2) ?? -1] = 0;
    }
    return s;
  }, [objects, types, onlyRisky, selected, detail]);

  const counts = useMemo(() => {
    if (!objects) return null;
    const c = [0, 0, 0, 0];
    for (let k = 0; k < objects.meta.count; k++) c[Math.min(3, Math.round(objects.elements[k * objects.meta.stride + 9]))]++;
    return c;
  }, [objects]);

  const pickedConj = useMemo(() => {
    if (picked === null || !objects || !conj) return [];
    const nid = objects.meta.norad[picked];
    return conj.events.filter((c) => c.norad_1 === nid || c.norad_2 === nid);
  }, [picked, objects, conj]);

  const findObject = (norad: number) => {
    if (!objects) return;
    const k = objects.byNorad.get(norad);
    if (k !== undefined) setPicked(k);
  };

  const storm = sw?.storms.find((s) => Date.parse(s.end) > Date.now());
  const lastRun = runs.length ? runs[runs.length - 1] : null;
  const isLive = speed === 1 && Math.abs(simMs - Date.now()) < 5000;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="wordmark">KESSLER</span>
          <span className="small muted tagline">collision prediction for everything in Earth orbit</span>
        </div>
        <div className="top-stats small">
          {objects && <span><b className="data">{num(objects.meta.count)}</b> objects</span>}
          {summary && <span><b className="data">{num(summary.encounters_total)}</b> approaches &lt; 10 km · 7 days</span>}
          {storm && (
            <span className="storm-badge" title={`Kp ${storm.max_kp} forecast`}>
              ⚡ G{storm.g_scale} storm {Date.parse(storm.start) > Date.now() ? fmtAge(storm.start) : "now"}: drag uncertainty widened
            </span>
          )}
          {lastRun && <span className="muted">updated {fmtAge(lastRun.started)}</span>}
          <a href={REPO_URL} className="muted">GitHub</a>
        </div>
      </header>

      <main className={`layout ${panelOpen ? "" : "collapsed"} ${selected ? "with-detail" : ""}`}>
        <aside className="panel side" aria-label="Kessler data">
          <div className="tabs" role="tablist">
            {TABS.map((t) => (
              <button key={t.id} role="tab" aria-selected={tab === t.id} className="tab" onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
            <button className="tab collapse" onClick={() => setPanelOpen(!panelOpen)} aria-label="Collapse panel">{panelOpen ? "‹" : "›"}</button>
          </div>
          {error && <p className="notice error small">Couldn't load the catalog: {error}. The first pipeline run may still be publishing.</p>}
          {tab === "conjunctions" && (
            <ConjunctionList events={conj?.events ?? []} summary={summary} selected={selected?.id ?? null} onSelect={setSelected} now={simMs} />
          )}
          {tab === "maneuvers" && <ManeuverPanel data={maneuvers} onFind={findObject} />}
          {tab === "launches" && <LaunchPanel data={launches} />}
          {tab === "validation" && <ValidationPanel v={validation} />}
          {tab === "models" && <ModelPanel m={model} sw={sw} />}
          {tab === "system" && <SystemPanel runs={runs} />}
        </aside>

        <section className="globe-wrap">
          <GlobeBoundary>
          <Globe
            objects={objects}
            state={state}
            event={detail}
            clock={clock}
            focus={focus}
            onPick={(k) => {
              setPicked(k);
            }}
            onHover={setHover}
            onTick={setSimMs}
          />
          </GlobeBoundary>
          <div className="panel legend small">
            {counts &&
              (["PAY", "R/B", "DEB", "UNK"] as const).map((t) => (
                <button key={t} className="legend-item" aria-pressed={types[t]} onClick={() => setTypes({ ...types, [t]: !types[t] })}>
                  <span className="swatch" style={{ background: TYPE_COLORS[t] }} /> {TYPE_LABEL[t]} <span className="faint data">{num(counts[TYPE_CODES[t]])}</span>
                </button>
              ))}
            <label className="check">
              <input type="checkbox" checked={onlyRisky} onChange={(e) => setOnlyRisky(e.target.checked)} /> Only objects in risky pairs
            </label>
            <span className="faint">
              <span className="ring red" /> high risk · <span className="ring yellow" /> watch · <span className="ring white" /> manoeuvred
            </span>
          </div>
          <TimeControl time={simMs} speed={speed} isLive={isLive} setSpeed={setSpeed} goLive={goLive} shift={shift} />
          {picked !== null && objects && (
            <div className="panel object-card-float small">
              <div className="detail-head">
                <b>{objects.meta.name[picked]}</b>
                <button className="btn" onClick={() => setPicked(null)} aria-label="Close">✕</button>
              </div>
              <span className="muted">
                NORAD {objects.meta.norad[picked]} · {objects.meta.cat[picked]}
                {objects.meta.operator[picked] ? ` · ${objects.meta.operator[picked]}` : ""}
              </span>
              <span className="muted data">
                {Math.round(objects.meta.perigee[picked])}–{Math.round(objects.meta.apogee[picked])} km · {objects.meta.incl[picked]}° · TLE age {objects.meta.epoch_age_d[picked].toFixed(1)} d
              </span>
              {pickedConj.length > 0 ? (
                <>
                  <span>{pickedConj.length} listed conjunction{pickedConj.length > 1 ? "s" : ""}:</span>
                  {pickedConj.slice(0, 4).map((c) => (
                    <button key={c.id} className="link-btn" onClick={() => { setSelected(c); setTab("conjunctions"); }}>
                      {c.norad_1 === objects.meta.norad[picked] ? c.name_2 : c.name_1} · {fmtDist(c.miss_km)}
                    </button>
                  ))}
                </>
              ) : (
                <span className="faint">No conjunction in the published top list.</span>
              )}
            </div>
          )}
          {hover && objects && (
            <div className="hover-tip small" style={{ left: hover.x + 14, top: hover.y + 10 }}>
              {objects.meta.name[hover.index]} <span className="faint">#{objects.meta.norad[hover.index]}</span>
            </div>
          )}
        </section>

        {selected && (
          <EventDetailPanel
            conj={selected}
            detail={detail}
            loading={loadingDetail}
            simMs={simMs}
            onClose={() => setSelected(null)}
            onPlay={() => detail && setClock(Date.parse(detail.tca) - 90_000, 1)}
            onAtTca={() => detail && setClock(Date.parse(detail.tca), 0)}
            onFly={(mode) => setFocus((f) => ({ token: f.token + 1, mode }))}
          />
        )}
      </main>
    </div>
  );
}
