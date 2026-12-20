// Every tracked object drawn in ONE instanced WebGL draw call.
//
// Overhead (project 1) ran SGP4 for each object in a Web Worker 4x a second
// and copied ~20k positions into Cesium point primitives: fine at real-time
// speed, but steppy when time runs fast. Here the GPU does the orbit maths:
//   - one tiny quad (4 vertices) is the "instance" geometry,
//   - each object's orbital elements are per-instance attributes
//     (12 floats: a, e, i, RAAN, argp, M0, RAAN-dot, argp-dot, n, type, flags, hbr),
//   - the vertex shader solves Kepler's equation for that object at the
//     current time, rotates into the Earth-fixed frame and places the quad.
// The CPU only updates two uniforms per frame (time since t_ref, Earth
// rotation angle), so 30k+ objects stay at 60 fps at any time speed.
//
// Cesium has no public API for custom draw calls, so this uses its renderer
// classes (DrawCommand, VertexArray, ShaderProgram) the way Cesium's own
// primitives do: a primitive is any object with update(frameState) that
// pushes DrawCommands into frameState.commandList.
import * as Cesium from "cesium";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const C = Cesium as any;

const VS = /* glsl */ `
in vec2 a_corner;
in vec4 a_el0;   // a (km), e, i, RAAN0
in vec4 a_el1;   // argp0, M0, RAAN-dot, argp-dot
in vec4 a_el2;   // n (rad/s), type, flags, hbr
in float a_state; // 0 hidden, 1 normal, 2 dimmed by filter
uniform float u_dt;    // seconds since t_ref
uniform float u_gmst;  // Earth rotation angle (rad)
uniform float u_pulse; // 0..1 animation phase for risky objects
out vec3 v_color;
out vec2 v_uv;
out float v_ring;
const float TWO_PI = 6.283185307179586;

float bit(float flags, float b) { return mod(floor(flags / b), 2.0); }

void main() {
  v_uv = a_corner;
  v_ring = 0.0;
  v_color = vec3(0.0);
  if (a_el0.x <= 0.0 || a_state < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float e = a_el0.y;
  float inc = a_el0.z;
  float raan = a_el0.w + a_el1.z * u_dt;
  float argp = a_el1.x + a_el1.w * u_dt;
  float M = mod(a_el1.y + a_el2.x * u_dt, TWO_PI);
  float E = M + e * sin(M);
  for (int k = 0; k < 7; k++) { E -= (E - e * sin(E) - M) / (1.0 - e * cos(E)); }
  float xp = a_el0.x * (cos(E) - e);
  float yp = a_el0.x * sqrt(1.0 - e * e) * sin(E);
  float cO = cos(raan), sO = sin(raan), cw = cos(argp), sw = sin(argp), ci = cos(inc), si = sin(inc);
  vec3 r = vec3((cO * cw - sO * sw * ci) * xp + (-cO * sw - sO * cw * ci) * yp,
                (sO * cw + cO * sw * ci) * xp + (-sO * sw + cO * cw * ci) * yp,
                sw * si * xp + cw * si * yp);
  float cg = cos(u_gmst), sg = sin(u_gmst);
  vec3 ecef = vec3(cg * r.x + sg * r.y, -sg * r.x + cg * r.y, r.z) * 1000.0;

  float type = a_el2.y;
  vec3 col = type < 0.5 ? vec3(0.200, 0.549, 0.929)          // payload  #338ced
           : type < 1.5 ? vec3(0.000, 0.659, 0.533)          // rocket   #00a888
           : type < 2.5 ? vec3(0.906, 0.400, 0.141)          // debris   #e76624
                        : vec3(0.420, 0.459, 0.565);         // unknown  #6b7590
  float size = type < 0.5 ? 1.8 : (type < 1.5 ? 2.4 : 1.7);
  float flags = a_el2.z;
  if (bit(flags, 8.0) > 0.5) { size = 5.5 + 1.5 * u_pulse; v_ring = 1.0; }        // high risk
  else if (bit(flags, 2.0) > 0.5) { size = 3.3; v_ring = 2.0; }                     // watch
  else if (bit(flags, 4.0) > 0.5) { size = 3.6; v_ring = 3.0; }                     // just manoeuvred
  if (a_state > 1.5) { col *= 0.28; size = min(size, 1.8); v_ring = 0.0; }
  v_color = col;

  vec4 clip = czm_modelViewProjection * vec4(ecef, 1.0);
  clip.xy += a_corner * (size * czm_pixelRatio) * 2.0 / czm_viewport.zw * clip.w;
  gl_Position = clip;
}
`;

const FS = /* glsl */ `
in vec3 v_color;
in vec2 v_uv;
in float v_ring;
void main() {
  float d = length(v_uv);
  if (d > 1.0) discard;
  vec3 c = v_color;
  if (v_ring > 0.5) {
    vec3 ring = v_ring < 1.5 ? vec3(0.863, 0.235, 0.239)    // #dc3c3d high
              : v_ring < 2.5 ? vec3(0.984, 0.702, 0.082)    // #fbb315 watch
                             : vec3(0.902, 0.918, 0.949);   // manoeuvre: white ring
    float edge = v_ring < 1.5 ? 0.55 : 0.68;
    c = d > edge ? ring : (v_ring < 1.5 ? mix(vec3(1.0), c, 0.35) : c);
  }
  out_FragColor = vec4(c, 1.0);
}
`;

export class InstancedObjects {
  show = true;
  readonly uniforms = { dt: 0, gmst: 0, pulse: 0 };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private command: any = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private resources: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private stateBuffer: any = null;
  private stateDirty = false;
  private elements: Float32Array;
  private state: Float32Array;
  readonly count: number;

  constructor(elements: Float32Array, count: number, state: Float32Array) {
    this.elements = elements;
    this.count = count;
    this.state = state;
  }

  setState(state: Float32Array) {
    this.state = state;
    this.stateDirty = true;
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  update(frameState: any) {
    if (!this.show || this.count === 0 || !frameState.passes.render) return;
    if (!this.command) this.create(frameState.context);
    if (this.stateDirty) {
      this.stateBuffer.copyFromArrayView(this.state);
      this.stateDirty = false;
    }
    frameState.commandList.push(this.command);
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private create(context: any) {
    const usage = C.BufferUsage;
    const corners = C.Buffer.createVertexBuffer({
      context,
      typedArray: new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]),
      usage: usage.STATIC_DRAW,
    });
    const elements = C.Buffer.createVertexBuffer({ context, typedArray: this.elements, usage: usage.STATIC_DRAW });
    this.stateBuffer = C.Buffer.createVertexBuffer({ context, typedArray: this.state, usage: usage.DYNAMIC_DRAW });
    const indexBuffer = C.Buffer.createIndexBuffer({
      context,
      typedArray: new Uint16Array([0, 1, 2, 0, 2, 3]),
      usage: usage.STATIC_DRAW,
      indexDatatype: C.IndexDatatype.UNSIGNED_SHORT,
    });
    const F = C.ComponentDatatype.FLOAT;
    const stride = 12 * 4;
    const inst = (index: number, offset: number) => ({
      index,
      vertexBuffer: elements,
      componentsPerAttribute: 4,
      componentDatatype: F,
      offsetInBytes: offset,
      strideInBytes: stride,
      instanceDivisor: 1,
    });
    const vertexArray = new C.VertexArray({
      context,
      indexBuffer,
      attributes: [
        { index: 0, vertexBuffer: corners, componentsPerAttribute: 2, componentDatatype: F },
        inst(1, 0),
        inst(2, 16),
        inst(3, 32),
        { index: 4, vertexBuffer: this.stateBuffer, componentsPerAttribute: 1, componentDatatype: F, instanceDivisor: 1 },
      ],
    });
    const shaderProgram = C.ShaderProgram.fromCache({
      context,
      vertexShaderSource: VS,
      fragmentShaderSource: FS,
      attributeLocations: { a_corner: 0, a_el0: 1, a_el1: 2, a_el2: 3, a_state: 4 },
    });
    const renderState = C.RenderState.fromCache({ depthTest: { enabled: true }, depthMask: true });
    const u = this.uniforms;
    this.command = new C.DrawCommand({
      vertexArray,
      shaderProgram,
      renderState,
      primitiveType: C.PrimitiveType.TRIANGLES,
      pass: C.Pass.OPAQUE,
      instanceCount: this.count,
      owner: this,
      cull: false,
      boundingVolume: new Cesium.BoundingSphere(Cesium.Cartesian3.ZERO, 4.3e8),
      modelMatrix: Cesium.Matrix4.IDENTITY,
      uniformMap: {
        u_dt: () => u.dt,
        u_gmst: () => u.gmst,
        u_pulse: () => u.pulse,
      },
    });
    this.resources = [vertexArray, shaderProgram];
  }

  isDestroyed() {
    return false;
  }

  destroy() {
    for (const r of this.resources) r?.destroy?.();
    this.resources = [];
    this.command = null;
  }
}
