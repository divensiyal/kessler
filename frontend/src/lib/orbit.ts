// Orbit maths shared by the CPU (picking, labels) and mirrored in the GPU
// shader (globe/shaders.ts). Keep the two in sync.

const TWO_PI = Math.PI * 2;
const DEG = Math.PI / 180;

/** Greenwich Mean Sidereal Time (IAU-82, as SGP4 uses for TEME -> Earth-fixed). */
export function gmst(ms: number): number {
  const jd = ms / 86400000 + 2440587.5;
  const t = (jd - 2451545.0) / 36525.0;
  let theta = -6.2e-6 * t * t * t + 0.093104 * t * t + (876600.0 * 3600 + 8640184.812866) * t + 67310.54841;
  theta = ((theta * DEG) / 240.0) % TWO_PI;
  return theta < 0 ? theta + TWO_PI : theta;
}

/** Position (ECI/TEME, km) of object k at dt seconds after t_ref: Kepler + J2 secular drift. */
export function keplerPosition(el: Float32Array, k: number, stride: number, dt: number, out: number[] = [0, 0, 0]) {
  const o = k * stride;
  const a = el[o];
  if (a <= 0) return null;
  const e = el[o + 1];
  const inc = el[o + 2];
  const raan = el[o + 3] + el[o + 6] * dt;
  const argp = el[o + 4] + el[o + 7] * dt;
  let M = (el[o + 5] + el[o + 8] * dt) % TWO_PI;
  if (M < 0) M += TWO_PI;
  let E = M + e * Math.sin(M);
  for (let it = 0; it < 8; it++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  const xp = a * (Math.cos(E) - e);
  const yp = a * Math.sqrt(1 - e * e) * Math.sin(E);
  const cO = Math.cos(raan), sO = Math.sin(raan), cw = Math.cos(argp), sw = Math.sin(argp);
  const ci = Math.cos(inc), si = Math.sin(inc);
  out[0] = (cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp;
  out[1] = (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp;
  out[2] = sw * si * xp + cw * si * yp;
  return out;
}

/** ECI km -> Earth-fixed metres (rotation by GMST about the polar axis). */
export function eciToEcefM(r: number[], g: number): [number, number, number] {
  const c = Math.cos(g), s = Math.sin(g);
  return [(c * r[0] + s * r[1]) * 1000, (-s * r[0] + c * r[1]) * 1000, r[2] * 1000];
}

/** Catmull-Rom interpolation of a flattened xyz path sampled every step_s. */
export function pathAt(path: number[], t0Ms: number, stepS: number, ms: number): number[] | null {
  const n = path.length / 3;
  const x = (ms - t0Ms) / 1000 / stepS;
  if (x < 0 || x > n - 1) return null;
  const k = Math.min(Math.floor(x), n - 2);
  const u = x - k;
  const p = (i: number, a: number) => path[3 * Math.max(0, Math.min(n - 1, i)) + a];
  const out = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    const p0 = p(k - 1, a), p1 = p(k, a), p2 = p(k + 1, a), p3 = p(k + 2, a);
    out[a] = 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u);
  }
  return out;
}
