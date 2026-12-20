import { Component, useEffect, useRef, useState, type ReactNode } from "react";
import {
  Cartesian2,
  Cartesian3,
  Color,
  EllipsoidalOccluder,
  Ellipsoid,
  HorizontalOrigin,
  ImageryLayer,
  JulianDate,
  LabelCollection,
  LabelStyle,
  Material,
  PointPrimitiveCollection,
  PolylineCollection,
  SceneTransforms,
  ScreenSpaceEventHandler,
  ScreenSpaceEventType,
  TileMapServiceImageryProvider,
  VerticalOrigin,
  Viewer,
  buildModuleUrl,
  type Label,
  type PointPrimitive,
  type Polyline,
} from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import type { EventDetail, Objects } from "../lib/data";
import { eciToEcefM, gmst, keplerPosition, pathAt } from "../lib/orbit";
import { InstancedObjects } from "./InstancedObjects";

export interface ClockState {
  anchorWall: number;
  anchorSim: number;
  speed: number;
}

export function simNow(c: ClockState): number {
  return c.anchorSim + (performance.now() - c.anchorWall) * c.speed;
}

interface Props {
  objects: Objects | null;
  state: Float32Array | null; // per-object visibility (0 hidden, 1 normal, 2 dimmed)
  event: EventDetail | null;
  clock: React.MutableRefObject<ClockState>;
  focus: { token: number; mode: "overview" | "close" };
  onPick: (index: number | null) => void;
  onHover: (h: { index: number; x: number; y: number } | null) => void;
  onTick: (ms: number) => void;
}

/** Open over the viewer's side of Earth (from the browser's UTC offset), as Overhead does. */
function guessLongitude(): number {
  return Math.max(-180, Math.min(180, -new Date().getTimezoneOffset() / 4));
}

export default function Globe(props: Props) {
  const container = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;
  const viewerRef = useRef<Viewer | null>(null);
  const layerRef = useRef<InstancedObjects | null>(null);
  const pairRef = useRef<{ points: PointPrimitive[]; lines: Polyline[]; link: Polyline; label: Label } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);

  // ---- viewer (Overhead's globe setup) ---------------------------------------
  useEffect(() => {
    if (!container.current) return;
    if (!hasWebGL()) {
      setFailed("WebGL is not available");
      return;
    }
    let viewer: Viewer;
    try {
      viewer = new Viewer(container.current, {
      baseLayer: ImageryLayer.fromProviderAsync(
        TileMapServiceImageryProvider.fromUrl(buildModuleUrl("Assets/Textures/NaturalEarthII")),
      ),
      baseLayerPicker: false,
      geocoder: false,
      homeButton: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      animation: false,
      timeline: false,
      fullscreenButton: false,
      infoBox: false,
      selectionIndicator: false,
      shouldAnimate: false,
      });
    } catch (e) {
      // No WebGL (old GPU, disabled hardware acceleration, some headless browsers):
      // keep every panel working and say why the globe is missing.
      setFailed(e instanceof Error ? e.message.split("\n")[0] : String(e));
      container.current.innerHTML = ""; // drop Cesium's half-built widget and its error dialog
      return;
    }
    viewerRef.current = viewer;
    const scene = viewer.scene;
    scene.globe.enableLighting = true;
    scene.globe.showGroundAtmosphere = true;
    if (scene.skyBox) scene.skyBox.show = false;
    if (scene.moon) scene.moon.show = false;
    scene.backgroundColor = Color.fromCssColorString("#070f22");
    viewer.imageryLayers.layerAdded.addEventListener((layer) => {
      layer.brightness = 0.7;
      layer.saturation = 0.6;
    });
    scene.screenSpaceCameraController.minimumZoomDistance = 300;
    scene.screenSpaceCameraController.maximumZoomDistance = 250_000_000;
    viewer.camera.setView({ destination: Cartesian3.fromDegrees(guessLongitude(), 15, 30_000_000) });

    // Selected conjunction: the two objects at their exact (SGP4) positions,
    // their paths through the encounter window, and a line between them.
    const pts = scene.primitives.add(new PointPrimitiveCollection()) as PointPrimitiveCollection;
    const polys = scene.primitives.add(new PolylineCollection()) as PolylineCollection;
    const labels = scene.primitives.add(new LabelCollection()) as LabelCollection;
    const colA = Color.fromCssColorString("#e6eaf2");
    const colB = Color.fromCssColorString("#fbb315");
    const mk = (c: Color) =>
      pts.add({ position: Cartesian3.ZERO, color: c, pixelSize: 9, outlineColor: Color.fromCssColorString("#0d1830"), outlineWidth: 2, show: false, disableDepthTestDistance: Number.POSITIVE_INFINITY });
    const line = (c: Color, w: number) => polys.add({ positions: [], width: w, material: Material.fromType("Color", { color: c }), show: false });
    pairRef.current = {
      points: [mk(colA), mk(colB)],
      lines: [line(colA.withAlpha(0.55), 1.5), line(colB.withAlpha(0.55), 1.5)],
      link: line(Color.fromCssColorString("#dc3c3d"), 2),
      label: labels.add({
        position: Cartesian3.ZERO,
        show: false,
        font: "600 13px 'Archivo Variable', sans-serif",
        fillColor: Color.fromCssColorString("#e6eaf2"),
        outlineColor: Color.fromCssColorString("#0d1830"),
        outlineWidth: 3,
        style: LabelStyle.FILL_AND_OUTLINE,
        pixelOffset: new Cartesian2(14, -12),
        horizontalOrigin: HorizontalOrigin.LEFT,
        verticalOrigin: VerticalOrigin.BOTTOM,
        disableDepthTestDistance: Number.POSITIVE_INFINITY,
      }),
    };

    // Per frame: advance the simulated clock and hand it to the GPU.
    let lastTick = 0;
    const onPreRender = () => {
      const p = propsRef.current;
      const t = simNow(p.clock.current);
      const g = gmst(t);
      const layer = layerRef.current;
      if (layer && p.objects) {
        layer.uniforms.dt = (t - p.objects.tRefMs) / 1000;
        layer.uniforms.gmst = g;
        layer.uniforms.pulse = 0.5 + 0.5 * Math.sin(performance.now() / 260);
      }
      viewer.clock.currentTime = JulianDate.fromDate(new Date(t), viewer.clock.currentTime);
      const pair = pairRef.current;
      const ev = p.event;
      if (pair && ev) {
        const t0 = Date.parse(ev.t0);
        const a = pathAt(ev.path_1, t0, ev.step_s, t);
        const b = pathAt(ev.path_2, t0, ev.step_s, t);
        if (a && b) {
          const A = Cartesian3.fromArray(eciToEcefM(a, g));
          const B = Cartesian3.fromArray(eciToEcefM(b, g));
          pair.points[0].position = A;
          pair.points[1].position = B;
          pair.points[0].show = pair.points[1].show = true;
          pair.link.positions = [A, B];
          pair.link.show = true;
          const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
          pair.label.position = B;
          pair.label.text = d < 1 ? `${Math.round(d * 1000)} m apart` : `${d.toFixed(1)} km apart`;
          pair.label.show = true;
          // paths drawn in the Earth-fixed frame of "now" (Earth turns slowly over the window)
          if (lastTick === 0 || t - lastTick > 250) {
            for (const [k, path] of [ev.path_1, ev.path_2].entries()) {
              const pos: Cartesian3[] = [];
              for (let s = 0; s < path.length; s += 3) pos.push(Cartesian3.fromArray(eciToEcefM([path[s], path[s + 1], path[s + 2]], g)));
              pair.lines[k].positions = pos;
              pair.lines[k].show = true;
            }
          }
        } else {
          pair.points[0].show = pair.points[1].show = pair.link.show = pair.label.show = false;
          pair.lines[0].show = pair.lines[1].show = false;
        }
      } else if (pair) {
        pair.points[0].show = pair.points[1].show = pair.link.show = pair.label.show = false;
        pair.lines[0].show = pair.lines[1].show = false;
      }
      if (t - lastTick > 250 || t < lastTick) {
        lastTick = t;
        p.onTick(t);
      }
    };
    scene.preRender.addEventListener(onPreRender);

    // CPU picking: same orbit maths as the shader, nearest object on screen.
    const occluder = new EllipsoidalOccluder(Ellipsoid.WGS84, Cartesian3.ZERO);
    const pick = (pos: Cartesian2, radiusPx: number): number | null => {
      const p = propsRef.current;
      const objs = p.objects;
      if (!objs) return null;
      occluder.cameraPosition = viewer.camera.positionWC;
      const t = simNow(p.clock.current);
      const dt = (t - objs.tRefMs) / 1000;
      const g = gmst(t);
      const out = [0, 0, 0];
      const win = new Cartesian2();
      let best = -1;
      let bestD = radiusPx * radiusPx;
      const state = p.state;
      for (let k = 0; k < objs.meta.count; k++) {
        if (state && state[k] !== 1) continue;
        const r = keplerPosition(objs.elements, k, objs.meta.stride, dt, out);
        if (!r) continue;
        const w = Cartesian3.fromArray(eciToEcefM(r, g));
        if (!occluder.isPointVisible(w)) continue;
        const s = SceneTransforms.worldToWindowCoordinates(scene, w, win);
        if (!s) continue;
        const d = (s.x - pos.x) ** 2 + (s.y - pos.y) ** 2;
        if (d < bestD) {
          bestD = d;
          best = k;
        }
      }
      return best >= 0 ? best : null;
    };
    const handler = new ScreenSpaceEventHandler(scene.canvas);
    handler.setInputAction((e: { position: Cartesian2 }) => propsRef.current.onPick(pick(e.position, 9)), ScreenSpaceEventType.LEFT_CLICK);
    let pending = false;
    handler.setInputAction((e: { endPosition: Cartesian2 }) => {
      if (pending) return;
      pending = true;
      window.setTimeout(() => {
        pending = false;
        const idx = pick(e.endPosition, 7);
        scene.canvas.style.cursor = idx === null ? "" : "pointer";
        propsRef.current.onHover(idx === null ? null : { index: idx, x: e.endPosition.x, y: e.endPosition.y });
      }, 60);
    }, ScreenSpaceEventType.MOUSE_MOVE);

    return () => {
      scene.preRender.removeEventListener(onPreRender);
      handler.destroy();
      viewer.destroy();
      viewerRef.current = null;
      layerRef.current = null;
    };
  }, []);

  // ---- the instanced layer (rebuilt when a new catalog arrives) -------------
  useEffect(() => {
    const viewer = viewerRef.current;
    const objs = props.objects;
    if (!viewer || !objs) return;
    const layer = new InstancedObjects(objs.elements, objs.meta.count, props.state ?? new Float32Array(objs.meta.count).fill(1));
    viewer.scene.primitives.add(layer);
    layerRef.current = layer;
    return () => {
      viewer.scene.primitives.remove(layer);
      layerRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.objects]);

  useEffect(() => {
    if (props.state && layerRef.current) layerRef.current.setState(props.state);
  }, [props.state]);

  // ---- camera to the selected encounter ------------------------------------------
  useEffect(() => {
    const viewer = viewerRef.current;
    const ev = props.event;
    if (!viewer || !ev || !props.focus.token) return;
    const tca = Date.parse(ev.tca);
    const t0 = Date.parse(ev.t0);
    const a = pathAt(ev.path_1, t0, ev.step_s, tca);
    if (!a) return;
    const A = eciToEcefM(a, gmst(tca));
    const here = new Cartesian3(...A);
    const r = Cartesian3.magnitude(here);
    const up = r + (props.focus.mode === "close" ? 25_000 : 2_500_000);
    viewer.camera.flyTo({ destination: Cartesian3.multiplyByScalar(here, up / r, new Cartesian3()), duration: 1.8 });
  }, [props.focus.token, props.focus.mode, props.event]);

  return (
    <>
      <div ref={container} className="globe" aria-label="3D globe showing every tracked object in Earth orbit" />
      {failed && <GlobeFallback reason={failed} />}
    </>
  );
}

function hasWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

function GlobeFallback({ reason }: { reason: string }) {
  return (
    <div className="globe-fallback">
      <div className="notice small">
        <b>The 3D view needs WebGL, which this browser didn't provide.</b> Turn on hardware acceleration or try another
        browser. All the data panels still work. <span className="faint">({reason})</span>
      </div>
    </div>
  );
}

/** Keeps a globe crash from taking the panels down with it. */
export class GlobeBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(e: unknown) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
  render() {
    return this.state.error ? <GlobeFallback reason={this.state.error} /> : this.props.children;
  }
}
