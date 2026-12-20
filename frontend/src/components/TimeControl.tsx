// Adapted from Overhead's time control: the simulated clock can run faster
// than real time; GPU propagation keeps every object smooth at any speed.
interface Props {
  time: number;
  speed: number;
  isLive: boolean;
  setSpeed: (s: number) => void;
  goLive: () => void;
  shift: (seconds: number) => void;
}

const SPEEDS = [
  { v: 0, label: "Pause" },
  { v: 1, label: "1×" },
  { v: 60, label: "60×" },
  { v: 600, label: "600×" },
  { v: 3600, label: "1 h/s" },
];

export default function TimeControl({ time, speed, isLive, setSpeed, goLive, shift }: Props) {
  const d = new Date(time || Date.now());
  return (
    <div className="panel time-control" role="group" aria-label="Simulation time">
      <div className="time-read">
        <span className="data time-big">{d.toISOString().slice(11, 19)} UTC</span>
        <span className="small muted">
          {isLive ? (
            <>
              <span className="live-dot" aria-hidden="true" /> Live
            </>
          ) : (
            d.toLocaleDateString("en", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" })
          )}
        </span>
      </div>
      <div className="speed-buttons">
        <button className="btn" onClick={() => shift(-3600)} aria-label="Back one hour">−1 h</button>
        {SPEEDS.map((s) => (
          <button key={s.v} className="btn" aria-pressed={speed === s.v} onClick={() => setSpeed(s.v)}>
            {s.label}
          </button>
        ))}
        <button className="btn" onClick={() => shift(3600)} aria-label="Forward one hour">+1 h</button>
        <button className="btn" onClick={goLive} disabled={isLive}>Now</button>
      </div>
    </div>
  );
}
