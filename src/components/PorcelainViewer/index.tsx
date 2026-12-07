import {
  Component,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { MutableRefObject, ReactNode } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Environment,
  Html,
  Lightformer,
  OrbitControls,
  useGLTF,
} from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { createGlazeTexture } from "./textures";
import { createPhotoMaterial, photoSurfaceGeometry } from "./photoMaterial";
import type {
  GlazeStyle,
  PorcelainPart,
  PorcelainShape,
} from "../../types/porcelain";

export interface SyncState {
  position: [number, number, number];
  target: [number, number, number];
  from: string;
}

export interface PorcelainViewerProps {
  /** 未来后端返回的 GLB 地址，优先于 shape 使用；加载失败时回退到程序化轮廓 */
  modelUrl?: string;
  photoTexture?: boolean;
  frontAccurate?: boolean;
  showcase?: boolean;
  /** 不确定性热力图 GLB 地址（与 modelUrl 同坐标系，用于切换显示） */
  heatmapUrl?: string;
  /** true 显示热力图，false 显示原始纹理 */
  showHeatmap?: boolean;
  shape?: PorcelainShape;
  glaze?: GlazeStyle;
  autoRotate?: boolean;
  interactive?: boolean;
  showControls?: boolean;
  /** 部位标注数据（用于点击交互与选中高亮） */
  parts?: PorcelainPart[];
  /** 当前选中的部位 id，查看器据此高亮对应区域 */
  selectedPartId?: string;
  /** 用户点击某部位后的回调 */
  onPartSelect?: (partId: string) => void;
  className?: string;
  /** 外部触发重置（值变化即重置视角） */
  resetToken?: number;
  /** 双模型同步交互 */
  viewId?: string;
  syncEnabled?: boolean;
  syncRef?: MutableRefObject<SyncState | null>;
}

const DEFAULT_SHAPE: PorcelainShape = [
  [3.5, 0],
  [4, 1],
  [4.5, 2.5],
  [6.5, 6],
  [8.6, 11],
  [9.1, 16],
  [7.5, 21],
  [5, 25],
  [3, 28],
  [2.6, 29.5],
  [3.8, 31],
];

const DEFAULT_GLAZE: GlazeStyle = {
  color: "#86a6a6",
  roughness: 0.38,
  metalness: 0.05,
  clearcoat: 0.5,
  decoration: "celadon",
};

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();

// 按需渲染模式下，模型/贴图/高亮这些异步内容到位后主动补几帧，
// 免得画面停在空白或旧状态。
function SceneInvalidator({ token }: { token: string }) {
  const invalidate = useThree((state) => state.invalidate);
  useEffect(() => {
    const timers = [0, 120, 400, 900].map((delay) =>
      setTimeout(invalidate, delay),
    );
    return () => timers.forEach((timer) => clearTimeout(timer));
  }, [token, invalidate]);
  return null;
}

function computeBounds(shape: PorcelainShape): {
  minY: number;
  maxY: number;
  maxR: number;
} {
  let minY = Infinity;
  let maxY = -Infinity;
  let maxR = 0;
  for (const [x, y] of shape) {
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (x > maxR) maxR = x;
  }
  return { minY, maxY, maxR };
}

function radiusAt(shape: PorcelainShape, y: number): number {
  const sorted = [...shape].sort((a, b) => a[1] - b[1]);
  if (y <= sorted[0][1]) return sorted[0][0];
  if (y >= sorted[sorted.length - 1][1]) return sorted[sorted.length - 1][0];
  for (let i = 0; i < sorted.length - 1; i++) {
    const [x0, y0] = sorted[i];
    const [x1, y1] = sorted[i + 1];
    if (y >= y0 && y <= y1) {
      const t = (y - y0) / (y1 - y0 || 1);
      return x0 + (x1 - x0) * t;
    }
  }
  return 0;
}

function segmentProfile(
  shape: PorcelainShape,
  yMin: number,
  yMax: number,
): PorcelainShape {
  const sorted = [...shape].sort((a, b) => a[1] - b[1]);
  const pts: PorcelainShape = [[radiusAt(shape, yMin) * 1.015, yMin]];
  for (const [x, y] of sorted) {
    if (y > yMin && y < yMax) pts.push([x * 1.015, y]);
  }
  pts.push([radiusAt(shape, yMax) * 1.015, yMax]);
  return pts;
}

function findPart(
  parts: PorcelainPart[] | undefined,
  y: number,
): PorcelainPart | undefined {
  if (!parts) return undefined;
  for (const p of parts) {
    if (y >= p.yMin && y <= p.yMax) return p;
  }
  return undefined;
}

function Vessel({
  shape,
  glaze,
  highlightRegion,
  parts,
  onPartSelect,
}: {
  shape: PorcelainShape;
  glaze: GlazeStyle;
  highlightRegion?: { yMin: number; yMax: number };
  parts?: PorcelainPart[];
  onPartSelect?: (partId: string) => void;
}) {
  const geometry = useMemo(() => {
    const points = shape.map(([x, y]) => new THREE.Vector2(x, y));
    return new THREE.LatheGeometry(points, 96);
  }, [shape]);

  const texture = useMemo(
    () => createGlazeTexture(glaze.decoration),
    [glaze.decoration],
  );

  // useMemo 里建的几何和贴图不归 R3F 管，切器型或卸载时要自己回收，
  // 否则来回换几件器物后显存会一直涨。
  useEffect(
    () => () => {
      geometry.dispose();
    },
    [geometry],
  );
  useEffect(
    () => () => {
      texture.dispose();
    },
    [texture],
  );

  const meshRef = useRef<THREE.Mesh>(null);

  const handleClick = (e: { point: THREE.Vector3 }) => {
    if (!onPartSelect || !meshRef.current) return;
    const local = meshRef.current.worldToLocal(e.point.clone());
    const part = findPart(parts, local.y);
    if (part) onPartSelect(part.id);
  };

  return (
    <group>
      <mesh ref={meshRef} geometry={geometry} onClick={handleClick} castShadow>
        <meshPhysicalMaterial
          map={texture}
          color={glaze.color}
          roughness={glaze.roughness}
          metalness={glaze.metalness}
          clearcoat={glaze.clearcoat}
          clearcoatRoughness={0.25}
        />
      </mesh>
      {highlightRegion && (
        <HighlightSegment shape={shape} region={highlightRegion} />
      )}
    </group>
  );
}

function HighlightSegment({
  shape,
  region,
}: {
  shape: PorcelainShape;
  region: { yMin: number; yMax: number };
}) {
  return (
    <group>
      {[region.yMin, region.yMax].map((y) => (
        <mesh
          key={y}
          position={[0, y, 0]}
          rotation={[Math.PI / 2, 0, 0]}
          raycast={() => {}}
          renderOrder={2}
        >
          <torusGeometry args={[radiusAt(shape, y) * 1.005, 0.045, 6, 128]} />
          <meshBasicMaterial color="#c9a96b" toneMapped={false} />
        </mesh>
      ))}
    </group>
  );
}

function GLTFModel({
  url,
  photoGlaze,
  showcase = false,
  visible = true,
  parts,
  onPartSelect,
  region,
}: {
  url: string;
  photoGlaze?: GlazeStyle;
  showcase?: boolean;
  visible?: boolean;
  parts?: PorcelainPart[];
  onPartSelect?: (id: string) => void;
  region?: { yMin: number; yMax: number };
}) {
  const { scene: original } = useGLTF(url);
  const modelPath = useMemo(() => new URL(url, window.location.href).pathname, [url]);
  useFrame(({ gl }) => {
    if (visible && gl.domElement.dataset.renderedModel !== modelPath)
      gl.domElement.dataset.renderedModel = modelPath;
  });
  const { scene, generatedGeometries } = useMemo(() => {
    const cloned = original.clone(true);
    const generatedGeometries = new Map<THREE.BufferGeometry, THREE.BufferGeometry>();
    cloned.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh) {
        const prepareMaterial = (material: THREE.Material) => {
          const photo = material as THREE.MeshBasicMaterial;
          if (!photoGlaze || !photo.isMeshBasicMaterial || !photo.map)
            return material.clone();
          if (!mesh.geometry.getAttribute("normal")) {
            const sourceGeometry = mesh.geometry;
            const geometry = generatedGeometries.get(sourceGeometry) ?? photoSurfaceGeometry(sourceGeometry);
            generatedGeometries.set(sourceGeometry, geometry);
            mesh.geometry = geometry;
          }
          return createPhotoMaterial(photo, photo.map, photoGlaze, showcase);
        };
        mesh.material = Array.isArray(mesh.material)
          ? mesh.material.map(prepareMaterial)
          : prepareMaterial(mesh.material);
      }
    });
    return { scene: cloned, generatedGeometries };
  }, [original, photoGlaze, showcase]);
  useEffect(() => {
    scene.visible = visible;
    scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if ((mesh as { isMesh?: boolean }).isMesh) {
        const mats = Array.isArray(mesh.material)
          ? mesh.material
          : [mesh.material];
        mats.forEach((mat) => {
          const m = mat as THREE.MeshStandardMaterial;
          if (m && m.isMaterial) {
            m.vertexColors = !!mesh.geometry.getAttribute("color");
            m.side = THREE.DoubleSide;
            if ((mat as THREE.MeshBasicMaterial).isMeshBasicMaterial)
              m.toneMapped = false;
            m.onBeforeCompile = (shader) => {
              if (!region) return;
              shader.vertexShader = shader.vertexShader
                .replace(
                  "#include <common>",
                  "#include <common>\nvarying float qjqnY;",
                )
                .replace(
                  "#include <begin_vertex>",
                  "#include <begin_vertex>\nqjqnY=(modelMatrix*vec4(transformed,1.0)).y;",
                );
              shader.fragmentShader = shader.fragmentShader
                .replace(
                  "#include <common>",
                  "#include <common>\nvarying float qjqnY;",
                )
                .replace(
                  "#include <color_fragment>",
                  `#include <color_fragment>\nfloat regionFade = smoothstep(${(region.yMin - .35).toFixed(4)}, ${(region.yMin + .35).toFixed(4)}, qjqnY) * (1.0 - smoothstep(${(region.yMax - .35).toFixed(4)}, ${(region.yMax + .35).toFixed(4)}, qjqnY)); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.79,0.66,0.35), .13 * regionFade);`,
                );
            };
            m.customProgramCacheKey = () =>
              region ? `qjqn-${region.yMin}-${region.yMax}` : "qjqn-base";
            m.needsUpdate = true;
          }
        });
      }
    });
  }, [scene, visible, region?.yMin, region?.yMax]);
  useEffect(
    () => () => {
      generatedGeometries.forEach((geometry) => geometry.dispose());
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh)
          (Array.isArray(mesh.material)
            ? mesh.material
            : [mesh.material]
          ).forEach((m) => m.dispose());
      });
    },
    [scene, generatedGeometries],
  );
  return (
    <primitive
      object={scene}
      onClick={(e: { point: THREE.Vector3; stopPropagation: () => void }) => {
        if (!visible) return;
        e.stopPropagation();
        const part = findPart(parts, e.point.y);
        if (part) onPartSelect?.(part.id);
      }}
    />
  );
}

function LoadingFallback() {
  return (
    <Html center>
      <div className="whitespace-nowrap text-xs text-ink-soft">模型加载中…</div>
    </Html>
  );
}

function CeramicStudio({ showcase }: { showcase: boolean }) {
  if (showcase) {
    return (
      <Environment resolution={128} frames={1}>
        <Lightformer
          intensity={4.3}
          position={[-4, 3, 5]}
          target={[0, 0, 0]}
          scale={[2.6, 6, 1]}
        />
        <Lightformer
          intensity={3.4}
          position={[5, 2, -4]}
          target={[0, 0, 0]}
          scale={[1.8, 6, 1]}
        />
        <Lightformer
          intensity={1.6}
          position={[0, 5, 1]}
          target={[0, 0, 0]}
          scale={[5, 3, 1]}
        />
      </Environment>
    );
  }
  return (
    <Environment resolution={128} frames={1}>
      <Lightformer
        intensity={2.3}
        position={[-4, 4, 6]}
        target={[0, 0, 0]}
        scale={[4, 7, 1]}
      />
      <Lightformer
        intensity={1.5}
        position={[5, 1, -5]}
        target={[0, 0, 0]}
        scale={[2, 7, 1]}
      />
      <Lightformer
        intensity={1.2}
        position={[0, 7, -1]}
        target={[0, 0, 0]}
        scale={[6, 3, 1]}
      />
    </Environment>
  );
}

function ShowcasePedestal({ radius }: { radius: number }) {
  const outline = useMemo(() => [
    new THREE.Vector2(0, -1.24),
    new THREE.Vector2(radius * .96, -1.24),
    new THREE.Vector2(radius * .99, -1.13),
    new THREE.Vector2(radius, -.96),
    new THREE.Vector2(radius, -.22),
    new THREE.Vector2(radius * .99, -.10),
    new THREE.Vector2(radius * .97, -.025),
    new THREE.Vector2(0, -.025),
  ], [radius]);
  return (
    <>
      <mesh>
        <latheGeometry args={[outline, 96]} />
        <meshStandardMaterial color="#454038" roughness={.83} envMapIntensity={.45} />
      </mesh>
      <ContactShadows
        position={[0, .012, 0]}
        opacity={.62}
        scale={radius * 1.95}
        blur={2.4}
        far={4}
        resolution={256}
        frames={1}
        color="#18130e"
      />
    </>
  );
}

class ModelErrorBoundary extends Component<
  { fallback: ReactNode; children: ReactNode },
  { hasError: boolean }
> {
  state = { hasError: false };
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    return this.state.hasError ? this.props.fallback : this.props.children;
  }
}

function Rig({
  bounds,
  resetToken,
  cameraDistance,
  controlsRef,
  syncEnabled,
  syncRef,
  syncingRef,
  viewId,
  focusPoint,
  focusY,
  zoomScale,
}: {
  bounds: { minY: number; maxY: number; maxR: number };
  resetToken: number;
  cameraDistance: number;
  controlsRef: MutableRefObject<OrbitControlsImpl | null>;
  syncEnabled?: boolean;
  syncRef?: MutableRefObject<SyncState | null>;
  syncingRef?: MutableRefObject<boolean>;
  viewId?: string;
  focusPoint?: [number, number, number];
  focusY?: number;
  zoomScale: number;
}) {
  const { camera, invalidate } = useThree();
  const lastFocusY = useRef(focusY);
  useEffect(() => {
    if (
      !controlsRef.current ||
      focusY === undefined ||
      lastFocusY.current === focusY
    )
      return;
    lastFocusY.current = focusY;
    const target = new THREE.Vector3(0, focusY, 0);
    const direction = camera.position
      .clone()
      .sub(controlsRef.current.target)
      .normalize();
    camera.position.copy(
      target
        .clone()
        .addScaledVector(
          direction,
          Math.max(bounds.maxR * 3.4, (bounds.maxY - bounds.minY) * 1.45) * zoomScale,
        ),
    );
    controlsRef.current.target.copy(target);
    controlsRef.current.update();
  }, [focusY, camera, controlsRef, bounds, zoomScale]);
  useEffect(() => {
    if (!focusPoint || !controlsRef.current) return;
    const target = new THREE.Vector3(...focusPoint);
    const direction = camera.position
      .clone()
      .sub(controlsRef.current.target)
      .normalize();
    camera.position.copy(
      target
        .clone()
        .addScaledVector(
          direction,
          Math.max(bounds.maxR * 2.4, (bounds.maxY - bounds.minY) * 0.85) * zoomScale,
        ),
    );
    controlsRef.current.target.copy(target);
    controlsRef.current.update();
  }, [focusPoint, camera, controlsRef, bounds, zoomScale]);

  useEffect(() => {
    if (resetToken <= 0) return;
    const targetY = (bounds.maxY + bounds.minY) / 2;
    camera.position.set(0, targetY, cameraDistance);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, targetY, 0);
      controlsRef.current.update();
    }
  }, [resetToken, bounds, cameraDistance, camera, controlsRef]);

  useFrame(() => {
    if (!syncEnabled || !syncRef?.current || !controlsRef.current) return;
    const s = syncRef.current;
    if (s.from === viewId) return;
    if (syncingRef) syncingRef.current = true;
    const targetPos = _v1.set(s.position[0], s.position[1], s.position[2]);
    const gap = camera.position.distanceTo(targetPos);
    camera.position.lerp(targetPos, 0.35);
    controlsRef.current.target.lerp(
      _v2.set(s.target[0], s.target[1], s.target[2]),
      0.35,
    );
    controlsRef.current.update();
    if (syncingRef) syncingRef.current = false;
    // 按需渲染模式下镜头插值要自己续帧，不然会停在半路。
    if (gap > 0.0005) invalidate();
  });

  return null;
}

function ViewerControls({
  autoRotate,
  frontAccurate,
  onToggleAutoRotate,
  onReset,
}: {
  autoRotate: boolean;
  frontAccurate: boolean;
  onToggleAutoRotate: () => void;
  onReset: () => void;
}) {
  return (
    <div className="absolute bottom-2 left-1/2 z-10 flex -translate-x-1/2 gap-1.5 sm:bottom-3 sm:gap-2">
      <button
        type="button"
        onClick={onReset}
        className="btn-ghost !min-h-9 whitespace-nowrap !bg-paper/95 !px-2 !py-1 !text-[11px] sm:!px-3 sm:!py-1.5 sm:!text-xs"
      >
        {frontAccurate ? "回到正面" : "重置视角"}
      </button>
      <button
        type="button"
        onClick={onToggleAutoRotate}
        className="btn-ghost !min-h-9 whitespace-nowrap !bg-paper/95 !px-2 !py-1 !text-[11px] sm:!px-3 sm:!py-1.5 sm:!text-xs"
      >
        {autoRotate ? "停止旋转" : "自动旋转"}
      </button>
    </div>
  );
}

export function PorcelainViewer(props: PorcelainViewerProps) {
  const {
    modelUrl,
    photoTexture = false,
    frontAccurate = false,
    showcase = false,
    heatmapUrl,
    showHeatmap = false,
    shape,
    glaze,
    interactive = true,
    showControls = false,
    parts,
    selectedPartId,
    onPartSelect,
    className,
    resetToken = 0,
    viewId,
    syncEnabled,
    syncRef,
  } = props;

  const [autoRotate, setAutoRotate] = useState(
    () =>
      !!props.autoRotate &&
      (!showcase || !window.matchMedia("(prefers-reduced-motion: reduce)").matches),
  );
  const [localReset, setLocalReset] = useState(0);
  const [unobservedView, setUnobservedView] = useState(false);
  const [focusPoint, setFocusPoint] = useState<[number, number, number]>();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const unobservedRef = useRef(false);
  const syncingRef = useRef(false);

  const resolvedShape = shape ?? DEFAULT_SHAPE;
  const resolvedGlaze = glaze ?? DEFAULT_GLAZE;

  const bounds = useMemo(() => computeBounds(resolvedShape), [resolvedShape]);
  const targetY = (bounds.maxY + bounds.minY) / 2 - (showcase ? .45 : 0);
  const fieldOfView = showcase ? 28 : (frontAccurate ? 16 : 40);
  const zoomScale = Math.tan(THREE.MathUtils.degToRad(20)) / Math.tan(THREE.MathUtils.degToRad(fieldOfView / 2));
  const cameraDistance = Math.max(bounds.maxR * 4.5, bounds.maxY * 1.9, 38) * zoomScale;

  const selectedPart = parts?.find((p) => p.id === selectedPartId);
  const highlightRegion = selectedPart
    ? { yMin: selectedPart.yMin, yMax: selectedPart.yMax }
    : undefined;

  const handleChange = () => {
    const c = controlsRef.current;
    if (c && photoTexture) {
      // 拖动时每帧都会触发 change，值没变就别 setState，省掉整棵组件重渲染。
      const next = c.object.position.z - c.target.z < 0;
      if (next !== unobservedRef.current) {
        unobservedRef.current = next;
        setUnobservedView(next);
      }
    }
    // 自己正在跟随对端相机时，update() 触发的 change 不能再写回 syncRef，
    // 否则两端会互相覆盖、越拖越飘。
    if (syncingRef.current) return;
    if (!c || !syncEnabled || !syncRef || !viewId) return;
    const cam = c.object as THREE.PerspectiveCamera;
    syncRef.current = {
      position: [cam.position.x, cam.position.y, cam.position.z],
      target: [c.target.x, c.target.y, c.target.z],
      from: viewId,
    };
  };

  const vessel = (
    <Vessel
      shape={resolvedShape}
      glaze={resolvedGlaze}
      highlightRegion={highlightRegion}
      parts={parts}
      onPartSelect={onPartSelect}
    />
  );

  return (
    <div className={"relative " + (className ?? "h-full w-full")}>
      <Canvas
        dpr={[1, 1.25]}
        // 静止时不重绘，滚动页面就不会被两个画布持续占着 GPU；自动旋转需要连续帧才切回 always。
        frameloop={autoRotate ? "always" : "demand"}
        camera={{
          position: [0, targetY + (showcase ? cameraDistance * .095 : 0), cameraDistance],
          fov: fieldOfView,
        }}
        gl={{ antialias: true, alpha: true }}
      >
        {photoTexture && <CeramicStudio showcase={showcase} />}
        {showcase ? (
          <>
            <hemisphereLight args={["#fff7e9", "#807164", .68]} />
            <directionalLight position={[-5, 7, 8]} intensity={1.65} color="#fff8ec" />
            <directionalLight position={[5, 5, -6]} intensity={.65} color="#f4f1e9" />
          </>
        ) : (
          <>
            <ambientLight intensity={photoTexture ? .75 : 1.4} />
            <hemisphereLight args={["#ffffff", "#d8d2c2", photoTexture ? .50 : .7]} />
            <directionalLight position={[6, 10, 6]} intensity={photoTexture ? .9 : 1.9} />
            <directionalLight
              position={[-6, 4, -5]}
              intensity={photoTexture ? .30 : .7}
              color="#cfe0e8"
            />
            <pointLight position={[0, targetY + 6, 6]} intensity={.5} color="#ffffff" />
          </>
        )}

        <SceneInvalidator
          token={`${modelUrl ?? ""}|${heatmapUrl ?? ""}|${showHeatmap}|${String(highlightRegion ?? "")}|${selectedPartId ?? ""}`}
        />
        <Suspense fallback={<LoadingFallback />}>
          <group
            onDoubleClick={(e) => {
              e.stopPropagation();
              setFocusPoint([e.point.x, e.point.y, e.point.z]);
            }}
          >
            {modelUrl && (
              <ModelErrorBoundary
                key={modelUrl}
                fallback={
                  <group>
                    {vessel}
                    <Html center>
                      <span className="whitespace-nowrap text-xs text-ink-soft">
                        模型加载失败，先看轮廓示意
                      </span>
                    </Html>
                  </group>
                }
              >
                <GLTFModel
                  url={modelUrl}
                  photoGlaze={photoTexture ? resolvedGlaze : undefined}
                  showcase={showcase}
                  visible={!showHeatmap}
                  parts={parts}
                  onPartSelect={onPartSelect}
                  region={highlightRegion}
                />
              </ModelErrorBoundary>
            )}
            {heatmapUrl && showHeatmap && (
              <ModelErrorBoundary fallback={null}>
                <GLTFModel
                  url={heatmapUrl}
                  visible={showHeatmap}
                  parts={parts}
                  onPartSelect={onPartSelect}
                  region={highlightRegion}
                />
              </ModelErrorBoundary>
            )}
            {!modelUrl && !(heatmapUrl && showHeatmap) && vessel}
          </group>
          {showcase && <ShowcasePedestal radius={bounds.maxR * 1.17} />}
        </Suspense>

        {!showcase && (
          <>
            <mesh position={[0, -0.45, 0]} receiveShadow>
              <cylinderGeometry
                args={[
                  bounds.maxR * (photoTexture ? 1.16 : 1.35),
                  bounds.maxR * (photoTexture ? 1.23 : 1.6),
                  0.9,
                  64,
                ]}
              />
              <meshStandardMaterial
                color={photoTexture ? "#a69a85" : "#1e2a3a"}
                roughness={0.85}
                metalness={0.08}
              />
            </mesh>
            <ContactShadows
              position={[0, 0.02, 0]}
              opacity={0.35}
              scale={bounds.maxR * 5}
              blur={2.6}
              far={3}
              resolution={256}
              frames={1}
              color="#1e2a3a"
            />
          </>
        )}

        <OrbitControls
          ref={controlsRef}
          makeDefault
          target={[0, targetY, 0]}
          enablePan={interactive}
          enableRotate={interactive}
          enableZoom={interactive}
          minDistance={bounds.maxR * 2.2}
          maxDistance={cameraDistance * 2.2}
          autoRotate={autoRotate}
          autoRotateSpeed={showcase ? .62 : 1.1}
          onChange={handleChange}
        />

        <Rig
          bounds={bounds}
          resetToken={resetToken + localReset}
          cameraDistance={cameraDistance}
          controlsRef={controlsRef}
          syncEnabled={syncEnabled}
          syncRef={syncRef}
          syncingRef={syncingRef}
          viewId={viewId}
          focusPoint={focusPoint}
          zoomScale={zoomScale}
          focusY={
            selectedPart
              ? (selectedPart.yMin + selectedPart.yMax) / 2
              : undefined
          }
        />
      </Canvas>
      {photoTexture && unobservedView && (
        <span className="absolute right-3 top-3 rounded bg-paper/90 px-3 py-2 text-xs text-ink-soft">
          背面采用正面镜像纹理
        </span>
      )}

      {showControls && (
        <ViewerControls
          autoRotate={autoRotate}
          frontAccurate={frontAccurate}
          onToggleAutoRotate={() => setAutoRotate((v) => !v)}
          onReset={() => setLocalReset((v) => v + 1)}
        />
      )}
    </div>
  );
}

export default PorcelainViewer;
