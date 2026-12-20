// Types and loaders for the precomputed files the pipeline publishes.
// Everything is static JSON/binary served next to the app (GitHub Pages).

export const DATA_URL = `${import.meta.env.BASE_URL}data/`;
export const REPO_URL = "https://github.com/divensiyal/kessler";
export const CSV_URL = `${REPO_URL}/releases/download/latest-data/conjunctions_full.csv.gz`;

export async function getJSON<T>(name: string): Promise<T> {
  const res = await fetch(DATA_URL + name, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

export interface ObjectsMeta {
  t_ref: string;
  count: number;
  stride: number;
  norad: number[];
  name: string[];
  intl: string[];
  cat: string[];
  operator: string[];
  constellation: string[];
  perigee: number[];
  apogee: number[];
  incl: number[];
  epoch_age_d: number[];
}

export interface Objects {
  meta: ObjectsMeta;
  elements: Float32Array; // count x stride
  tRefMs: number;
  byNorad: Map<number, number>;
}

export async function getObjects(): Promise<Objects> {
  const [meta, buf] = await Promise.all([
    getJSON<ObjectsMeta>("objects.json"),
    fetch(DATA_URL + "objects.bin", { cache: "no-cache" }).then((r) => {
      if (!r.ok) throw new Error(`objects.bin: HTTP ${r.status}`);
      return r.arrayBuffer();
    }),
  ]);
  const elements = new Float32Array(buf);
  const byNorad = new Map<number, number>();
  meta.norad.forEach((n, i) => byNorad.set(n, i));
  return { meta, elements, tRefMs: Date.parse(meta.t_ref), byNorad };
}

export interface PlanSummary {
  feasible: boolean;
  maneuvering: number;
  dv_m_s: number;
  lead_orbits: number;
  pc_after: number;
  miss_after_km: number;
}

export interface Conjunction {
  id: string;
  i: number;
  j: number;
  norad_1: number;
  norad_2: number;
  name_1: string;
  name_2: string;
  tca: string;
  risk: "red" | "yellow" | "green";
  pair_type: string;
  intra_fleet: boolean;
  slow: boolean;
  maneuverable: boolean;
  detail: boolean;
  miss_km: number;
  miss_ml_km?: number;
  rel_speed_km_s: number;
  pc: number;
  pc_no_storm: number;
  dR_km: number;
  dT_km: number;
  dN_km: number;
  hbr_m: number;
  dt1_days: number;
  dt2_days: number;
  sig1_R: number;
  sig1_T: number;
  sig1_N: number;
  sig2_R: number;
  sig2_T: number;
  sig2_N: number;
  storm_km?: number;
  plan?: PlanSummary;
}

export interface ConjunctionsFile {
  generated: string;
  horizon_days: number;
  screen_km: number;
  events: Conjunction[];
}

export interface Plan {
  feasible: boolean;
  maneuvering: number;
  lead_orbits: number;
  burn_unix: number;
  dv_rtn_m_s: [number, number, number];
  dv_m_s: number;
  pc_before: number;
  pc_after: number;
  miss_before_km: number;
  miss_after_km: number;
  tca_shift_s: number;
  tradeoff: { lead_orbits: number; dv_mm_s: number }[];
  curve: { t_s: number[]; before_km: number[]; after_km: number[] };
  bplane: { before: [number, number]; after: [number, number]; C2: number[][] };
}

export interface EventObject {
  norad: number;
  name: string;
  type: string;
  category: string;
  operator: string | null;
  perigee_km: number;
  apogee_km: number;
  inclination: number;
  epoch: string;
  hbr_m: number;
  maneuverable: boolean;
}

export interface EventDetail {
  id: string;
  tca: string;
  t0: string;
  step_s: number;
  objects: [EventObject, EventObject];
  path_1: number[]; // TEME km, flattened xyz
  path_2: number[];
  distance_km: number[];
  bplane: { miss: [number, number]; C2: number[][]; hbr_km: number };
  plan: Plan | null;
}

export interface Summary {
  generated: string;
  encounters_total: number;
  encounters_assessed: number;
  intra_fleet: number;
  colocated: number;
  by_risk: Record<string, number>;
  by_pair_type: Record<string, number>;
  under_1km: number;
  expected_collisions_week: number;
  expected_collisions_debris_debris: number;
  storm_effect: {
    pc_sum_with_storm: number;
    pc_sum_without: number;
    events_raised_to_yellow_or_red: number;
    events_lowered: number;
  };
  altitude_hist: { bins: number[]; counts: number[] };
  miss_hist: { bins: number[]; counts: number[] };
  busiest_objects: { name: string; norad: number; encounters: number }[];
}

export interface Maneuver {
  NORAD_CAT_ID: number;
  OBJECT_NAME: string;
  OBJECT_TYPE: string;
  OPERATOR: string | null;
  CONSTELLATION: string | null;
  epoch_prev: string;
  epoch_new: string;
  detected_at: string;
  latency_h: number;
  dt_days: number;
  mahalanobis: number;
  da_km: number;
  di_deg: number;
  dv_est_m_s: number;
  kind: string;
  method: string;
  routine: boolean;
  maneuverable: boolean;
  altitude_km: number;
}

export interface ManeuversFile {
  updated: string;
  stats: {
    checked_this_run: number;
    flagged_this_run: number;
    flagged_30d: number;
    by_kind: Record<string, number>;
    non_routine_30d: number;
    distribution?: { mahalanobis_p50: number; mahalanobis_p99: number };
  };
  events: Maneuver[];
}

export interface LaunchResult {
  id: string;
  name: string;
  mission: string;
  provider: string;
  rocket: string;
  status: string;
  location: string;
  orbit_class: string;
  net: string;
  window_start: string;
  window_end: string;
  instantaneous: boolean;
  assumed_orbit: { kind: string; alt: number; inc: number; why: string; azimuth_deg: number; inclination_deg: number };
  screened_minutes: number;
  closed_minutes: number;
  closed_intervals: [string, string][];
  timeline: { t: string; closed: boolean; min_km: number | null; crewed_km: number | null; closest: string | null }[];
  radii_km: { crewed: number; active: number; other: number };
}

export interface LaunchesFile {
  updated: string;
  source?: string;
  error?: string;
  launches: LaunchResult[];
}

export interface Stat2 {
  median_abs: number;
  p90_abs: number;
}

export interface Validation {
  updated: string;
  error?: string;
  socrates_rows: number;
  socrates_events_in_window: number;
  covered_events: number;
  coverage: number;
  matched: number;
  recall_covered: number | null;
  recall_fast: number | null;
  same_tle_events: number;
  recall_same_tle: number | null;
  recall_different_tle: number | null;
  tca_diff_s?: Stat2;
  range_diff_m?: Stat2;
  range_diff_m_same_tle?: Stat2 | null;
  range_diff_m_different_tle?: Stat2 | null;
  tca_diff_s_same_tle?: Stat2 | null;
  max_prob_same_tle?: { spearman: number; median_log10_ratio: number; n: number; note: string };
  scatter?: { ours_km: number; socrates_km: number; same_tle: boolean }[];
  replay?: { events: number; range_diff_m?: Stat2; tca_diff_s?: { median_abs: number }; note?: string };
  missed_examples?: { names: string; tca: string; range_km: number; same_tle: boolean }[];
}

export interface SpaceWeatherFile {
  source: string;
  issued: string | null;
  f107: number;
  reference_kp: number;
  series: { time: string; kp: number; kind: string }[];
  storms: { start: string; end: string; max_kp: number; g_scale: number }[];
  notes: string[];
}

export interface ModelFile {
  generated: string;
  uncertainty: {
    params: Record<string, Record<"R" | "T" | "N", [number, number, number]>>;
    source: Record<string, string>;
    n_pairs: Record<string, number>;
    fit_table: { class: string; axis: string; dt_days: number; rms_km: number; n: number }[];
  };
  error_model: {
    status?: string;
    rows_available?: number;
    min_rows?: number;
    rows_train?: number;
    rows_test?: number;
    objects?: number;
    improvement_median?: number;
    improvement_rmse?: number;
    test_before?: { median_km: number; rmse_km: number; p90_km: number; by_dt: { dt: string; n: number; median_km: number | null }[] };
    test_after?: { median_km: number; rmse_km: number; p90_km: number; by_dt: { dt: string; n: number; median_km: number | null }[] };
    feature_importance?: Record<string, number>;
    per_axis?: Record<string, { before_km: number; after_km: number }>;
  };
}

export interface StageRec {
  name: string;
  started: string;
  seconds: number;
  ok: boolean;
  counts: Record<string, unknown>;
  error: string | null;
}

export interface RunRec {
  kind: "daily" | "watch";
  run_id: string;
  started: string;
  finished: string | null;
  ok: boolean;
  seconds: number;
  stages: StageRec[];
  info: Record<string, unknown>;
}
