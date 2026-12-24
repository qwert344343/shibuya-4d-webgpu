/**
 * Shibuya-4D WebGPU — Local ENU Damped Orbital Camera & Ray-DEM Picker
 *
 * Coordinate System (TECHNICAL_SPEC.md Chapter 1.1):
 *   Right-handed Local ENU: +X = East, +Y = Up (orthometric meters), +Z = South
 *   Domain: [-1024, +1024] m in X and Z, 1024x1024 DEM grid at 2.0 m/cell.
 *   WebGPU Clip Space: Z in [0, 1] via mat4.perspectiveZO.
 */

import { mat4, vec3, vec4 } from 'gl-matrix';
import {
  SHIBUYA_CONSTANTS,
  type CameraPreset,
  type TerrainPickResult,
} from '../types/sim';

// GRS80 ellipsoid constants for EPSG:6677 (Japan Plane Rectangular CS IX) local inverse
const GRS80_A = 6378137.0;
const GRS80_F = 1.0 / 298.257222101;
const GRS80_E2 = 2 * GRS80_F - GRS80_F * GRS80_F;
const CS9_SCALE = 0.9999;
const CS9_LON0 = 139.0 + 50.0 / 60.0; // 139°50'E

const ORIGIN_LAT_RAD = (SHIBUYA_CONSTANTS.ORIGIN_LAT * Math.PI) / 180;
const SIN_ORIGIN_LAT = Math.sin(ORIGIN_LAT_RAD);
const COS_ORIGIN_LAT = Math.cos(ORIGIN_LAT_RAD);
const W_DENOM = Math.sqrt(1 - GRS80_E2 * SIN_ORIGIN_LAT * SIN_ORIGIN_LAT);
const MERIDIAN_M = (GRS80_A * (1 - GRS80_E2)) / (W_DENOM * W_DENOM * W_DENOM);
const PRIME_N = GRS80_A / W_DENOM;
// Meridian convergence gamma at Shibuya relative to EPSG:6677 central meridian
const CONVERGENCE_RAD =
  (((SHIBUYA_CONSTANTS.ORIGIN_LON - CS9_LON0) * Math.PI) / 180) * SIN_ORIGIN_LAT;
const COS_GAMMA = Math.cos(CONVERGENCE_RAD);
const SIN_GAMMA = Math.sin(CONVERGENCE_RAD);
const RAD_TO_DEG = 180 / Math.PI;

/**
 * Convert Local ENU (x=East, z=South) in meters -> WGS84 (lat, lon) degrees.
 * Matches EPSG:6677 (JGD2011 CS IX) within < 1 cm across the 2km x 2km domain.
 */
export function enuToLatLon(x: number, z: number): { lat: number; lon: number } {
  // Local grid easting dE = x, northing dN = -z; undo scale factor & meridian convergence
  const dE = x / CS9_SCALE;
  const dN = -z / CS9_SCALE;
  const eastTrue = dE * COS_GAMMA - dN * SIN_GAMMA;
  const northTrue = dE * SIN_GAMMA + dN * COS_GAMMA;

  const lat = SHIBUYA_CONSTANTS.ORIGIN_LAT + (northTrue / MERIDIAN_M) * RAD_TO_DEG;
  const lon =
    SHIBUYA_CONSTANTS.ORIGIN_LON + (eastTrue / (PRIME_N * COS_ORIGIN_LAT)) * RAD_TO_DEG;
  return { lat, lon };
}

export const SHIBUYA_CAMERA_PRESETS: readonly CameraPreset[] = [
  {
    id: 'overview',
    label: '涩谷全景',
    target: [0, 18, -30],
    distance: 1420,
    yaw: -0.35,
    pitch: 0.56,
  },
  {
    id: 'dogenzaka',
    label: '道玄坂陡坡',
    target: [-160, 20, -110],
    distance: 520,
    yaw: -1.35,
    pitch: 0.34,
  },
  {
    id: 'hachiko',
    label: '八公口沉浸',
    target: [-95, 18, -155],
    distance: 295,
    yaw: 2.72,
    pitch: 0.48,
  },
  {
    id: 'shibuya_river',
    label: '涩谷川低洼',
    target: [115, 16, 130],
    distance: 420,
    yaw: 0.34,
    pitch: 0.42,
  },
] as const;

interface FlightAnimation {
  startTime: number;
  durationMs: number;
  fromTarget: [number, number, number];
  toTarget: [number, number, number];
  fromDistance: number;
  toDistance: number;
  fromYaw: number;
  toYaw: number;
  fromPitch: number;
  toPitch: number;
}

const MIN_PITCH = 0.09; // ~5.2 deg above horizon
const MAX_PITCH = 1.48; // ~84.8 deg near zenith
const MIN_DISTANCE = 65;
const MAX_DISTANCE = 2500;
const GROUND_CLEARANCE_M = 12.0;
const DAMPING_RATE = 11.0;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function normalizeAngleDelta(from: number, to: number): number {
  let d = (to - from) % (Math.PI * 2);
  if (d > Math.PI) d -= Math.PI * 2;
  if (d < -Math.PI) d += Math.PI * 2;
  return d;
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class CameraController {
  private readonly canvas: HTMLCanvasElement;
  private readonly dem: Float32Array;
  private readonly minElev: number;
  private readonly maxElev: number;
  private readonly gridSize: number;
  private readonly halfWorld: number;
  private readonly cellSize: number;

  // Damped current state
  private target: [number, number, number] = [0, 18, -30];
  private distance = 1420;
  private yaw = -0.35;
  private pitch = 0.56;

  // Desired state (user input updates these; current exponentially damps toward them)
  private desiredTarget: [number, number, number] = [0, 18, -30];
  private desiredDistance = 1420;
  private desiredYaw = -0.35;
  private desiredPitch = 0.56;

  // Smooth landmark flight animation
  private flight: FlightAnimation | null = null;
  private activePresetId: CameraPreset['id'] | null = 'overview';
  private onPresetChange?: (presetId: CameraPreset['id'] | null) => void;

  // Matrices (recomputed per frame)
  private readonly viewMatrix = mat4.create();
  private readonly projMatrix = mat4.create();
  private readonly viewProjMatrix = mat4.create();
  private readonly invViewProjMatrix = mat4.create();
  private readonly eyePos = vec3.create();

  private aspect = 16 / 9;
  private readonly fovY = (46 * Math.PI) / 180;
  private readonly near = 2.0;
  private readonly far = 9000.0;

  // Pointer interaction state
  private dragMode: 'none' | 'orbit' | 'pan' = 'none';
  private activePointerId: number | null = null;
  private lastClientX = 0;
  private lastClientY = 0;
  private interactionEnabled = true;
  private toolModeActive = false;

  // Bound DOM listeners for clean teardown
  private readonly boundPointerDown: (e: PointerEvent) => void;
  private readonly boundPointerMove: (e: PointerEvent) => void;
  private readonly boundPointerUp: (e: PointerEvent) => void;
  private readonly boundWheel: (e: WheelEvent) => void;
  private readonly boundContextMenu: (e: MouseEvent) => void;

  constructor(
    canvas: HTMLCanvasElement,
    dem: Float32Array,
    minElev: number,
    maxElev: number,
    onPresetChange?: (presetId: CameraPreset['id'] | null) => void,
    gridSize: number = SHIBUYA_CONSTANTS.GRID_SIZE,
    worldSize: number = SHIBUYA_CONSTANTS.WORLD_SIZE_M,
  ) {
    this.canvas = canvas;
    this.dem = dem;
    this.minElev = minElev;
    this.maxElev = maxElev;
    this.onPresetChange = onPresetChange;
    this.gridSize = gridSize;
    this.halfWorld = worldSize * 0.5;
    this.cellSize = worldSize / gridSize;

    const initial = SHIBUYA_CAMERA_PRESETS[0];
    this.target = [...initial.target];
    this.desiredTarget = [...initial.target];
    this.distance = initial.distance;
    this.desiredDistance = initial.distance;
    this.yaw = initial.yaw;
    this.desiredYaw = initial.yaw;
    this.pitch = initial.pitch;
    this.desiredPitch = initial.pitch;

    this.boundPointerDown = this.onPointerDown.bind(this);
    this.boundPointerMove = this.onPointerMove.bind(this);
    this.boundPointerUp = this.onPointerUp.bind(this);
    this.boundWheel = this.onWheel.bind(this);
    this.boundContextMenu = (e: MouseEvent) => e.preventDefault();

    this.attachEvents();
    this.updateMatrices();
  }

  private attachEvents(): void {
    this.canvas.addEventListener('pointerdown', this.boundPointerDown);
    window.addEventListener('pointermove', this.boundPointerMove);
    window.addEventListener('pointerup', this.boundPointerUp);
    window.addEventListener('pointercancel', this.boundPointerUp);
    this.canvas.addEventListener('wheel', this.boundWheel, { passive: false });
    this.canvas.addEventListener('contextmenu', this.boundContextMenu);
  }

  public destroy(): void {
    this.canvas.removeEventListener('pointerdown', this.boundPointerDown);
    window.removeEventListener('pointermove', this.boundPointerMove);
    window.removeEventListener('pointerup', this.boundPointerUp);
    window.removeEventListener('pointercancel', this.boundPointerUp);
    this.canvas.removeEventListener('wheel', this.boundWheel);
    this.canvas.removeEventListener('contextmenu', this.boundContextMenu);
  }

  public setInteractionEnabled(enabled: boolean): void {
    this.interactionEnabled = enabled;
    if (!enabled) {
      this.dragMode = 'none';
      this.activePointerId = null;
    }
  }

  /**
   * When a What-If spatial brush or Profile tool is active, yield plain left-click/drag
   * to the editor while keeping Alt+Left (orbit), Right/Middle-drag (pan/orbit), and Wheel (zoom).
   */
  public setToolModeActive(active: boolean): void {
    this.toolModeActive = active;
    if (active && this.dragMode === 'orbit') {
      this.dragMode = 'none';
      this.activePointerId = null;
    }
  }

  public setAspect(width: number, height: number): void {
    if (width > 0 && height > 0) {
      this.aspect = width / height;
    }
  }

  public getActivePresetId(): CameraPreset['id'] | null {
    return this.activePresetId;
  }

  public flyToPreset(presetId: CameraPreset['id'], durationMs = 1150): void {
    const preset = SHIBUYA_CAMERA_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    this.flyTo(preset.target, preset.distance, preset.yaw, preset.pitch, durationMs, preset.id);
  }

  public flyTo(
    toTarget: [number, number, number],
    toDistance: number,
    toYaw: number,
    toPitch: number,
    durationMs = 1100,
    presetId: CameraPreset['id'] | null = null,
  ): void {
    const clampedPitch = clamp(toPitch, MIN_PITCH, MAX_PITCH);
    const clampedDist = clamp(toDistance, MIN_DISTANCE, MAX_DISTANCE);
    const yawDelta = normalizeAngleDelta(this.yaw, toYaw);

    this.flight = {
      startTime: performance.now(),
      durationMs: Math.max(150, durationMs),
      fromTarget: [this.target[0], this.target[1], this.target[2]],
      toTarget: [
        clamp(toTarget[0], -this.halfWorld, this.halfWorld),
        toTarget[1],
        clamp(toTarget[2], -this.halfWorld, this.halfWorld),
      ],
      fromDistance: this.distance,
      toDistance: clampedDist,
      fromYaw: this.yaw,
      toYaw: this.yaw + yawDelta,
      fromPitch: this.pitch,
      toPitch: clampedPitch,
    };

    this.desiredTarget = [...this.flight.toTarget];
    this.desiredDistance = clampedDist;
    this.desiredYaw = this.flight.toYaw;
    this.desiredPitch = clampedPitch;

    this.activePresetId = presetId;
    this.onPresetChange?.(presetId);
  }

  private cancelFlightByUser(): void {
    if (this.flight) {
      this.flight = null;
      this.desiredTarget = [this.target[0], this.target[1], this.target[2]];
      this.desiredDistance = this.distance;
      this.desiredYaw = this.yaw;
      this.desiredPitch = this.pitch;
    }
    if (this.activePresetId !== null) {
      this.activePresetId = null;
      this.onPresetChange?.(null);
    }
  }

  private onPointerDown(e: PointerEvent): void {
    if (!this.interactionEnabled) return;
    if (this.activePointerId !== null) return;

    if (this.toolModeActive) {
      // Yield plain Left-click to WhatIfEditor; allow Alt+Left or Shift+Right for orbit, Right/Middle for pan
      if (e.button === 0 && e.altKey) {
        this.dragMode = 'orbit';
      } else if (e.button === 2 && e.shiftKey) {
        this.dragMode = 'orbit';
      } else if (e.button === 2 || e.button === 1) {
        this.dragMode = 'pan';
      } else {
        return;
      }
    } else {
      // Default navigation: Left -> orbit (Shift+Left -> pan); Right or Middle -> pan
      if (e.button === 0 && !e.shiftKey) {
        this.dragMode = 'orbit';
      } else if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
        this.dragMode = 'pan';
      } else {
        return;
      }
    }

    this.activePointerId = e.pointerId;
    this.lastClientX = e.clientX;
    this.lastClientY = e.clientY;
    this.cancelFlightByUser();

    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic pointer events
    }
  }

  private onPointerMove(e: PointerEvent): void {
    if (this.dragMode === 'none' || e.pointerId !== this.activePointerId) return;

    const dx = e.clientX - this.lastClientX;
    const dy = e.clientY - this.lastClientY;
    this.lastClientX = e.clientX;
    this.lastClientY = e.clientY;

    if (this.dragMode === 'orbit') {
      const orbitSpeed = 0.0052;
      this.desiredYaw -= dx * orbitSpeed;
      this.desiredPitch = clamp(this.desiredPitch + dy * orbitSpeed, MIN_PITCH, MAX_PITCH);
    } else if (this.dragMode === 'pan') {
      // Pan on horizontal ENU plane proportional to distance
      const panScale = this.desiredDistance * 0.00115;
      const cosY = Math.cos(this.yaw);
      const sinY = Math.sin(this.yaw);
      // Camera right vector on XZ plane = (cosY, -sinY); forward on XZ = (-sinY, -cosY)
      const moveX = (-dx * cosY - dy * sinY) * panScale;
      const moveZ = (dx * sinY - dy * cosY) * panScale;

      const limit = this.halfWorld * 0.96;
      const nx = clamp(this.desiredTarget[0] + moveX, -limit, limit);
      const nz = clamp(this.desiredTarget[2] + moveZ, -limit, limit);
      const groundY = this.sampleDemBilinear(nx, nz);

      this.desiredTarget[0] = nx;
      this.desiredTarget[2] = nz;
      this.desiredTarget[1] = Math.max(groundY + 2.0, 12.0);
    }
  }

  private onPointerUp(e: PointerEvent): void {
    if (e.pointerId !== this.activePointerId) return;
    this.dragMode = 'none';
    this.activePointerId = null;
    try {
      this.canvas.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  }

  private onWheel(e: WheelEvent): void {
    if (!this.interactionEnabled) return;
    e.preventDefault();
    this.cancelFlightByUser();

    // Normalize delta across mouse wheel / trackpad
    const delta = clamp(e.deltaY, -180, 180);
    const zoomFactor = Math.exp(delta * 0.0014);
    this.desiredDistance = clamp(this.desiredDistance * zoomFactor, MIN_DISTANCE, MAX_DISTANCE);
  }

  /**
   * Bilinear DEM height sample at Local ENU (x, z) in meters.
   */
  public sampleDemBilinear(x: number, z: number): number {
    const grid = this.gridSize;
    const half = this.halfWorld;
    const cell = this.cellSize;

    // Cell centers are at -halfWorld + (i + 0.5) * cellSize
    const fx = clamp((x + half) / cell - 0.5, 0, grid - 1.0001);
    const fz = clamp((z + half) / cell - 0.5, 0, grid - 1.0001);

    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const x1 = Math.min(grid - 1, x0 + 1);
    const z1 = Math.min(grid - 1, z0 + 1);

    const tx = fx - x0;
    const tz = fz - z0;

    const row0 = z0 * grid;
    const row1 = z1 * grid;
    const h00 = this.dem[row0 + x0];
    const h10 = this.dem[row0 + x1];
    const h01 = this.dem[row1 + x0];
    const h11 = this.dem[row1 + x1];

    const h0 = h00 + (h10 - h00) * tx;
    const h1 = h01 + (h11 - h01) * tx;
    return h0 + (h1 - h0) * tz;
  }

  /**
   * Advance smooth flight or damped orbit state and refresh matrices.
   */
  public update(dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.1);

    if (this.flight) {
      const f = this.flight;
      const rawT = (performance.now() - f.startTime) / f.durationMs;
      if (rawT >= 1.0) {
        this.target = [...f.toTarget];
        this.distance = f.toDistance;
        this.yaw = f.toYaw;
        this.pitch = f.toPitch;
        this.flight = null;
      } else {
        const t = easeInOutCubic(clamp(rawT, 0, 1));
        this.target[0] = f.fromTarget[0] + (f.toTarget[0] - f.fromTarget[0]) * t;
        this.target[1] = f.fromTarget[1] + (f.toTarget[1] - f.fromTarget[1]) * t;
        this.target[2] = f.fromTarget[2] + (f.toTarget[2] - f.fromTarget[2]) * t;
        this.distance = f.fromDistance + (f.toDistance - f.fromDistance) * t;
        this.yaw = f.fromYaw + (f.toYaw - f.fromYaw) * t;
        this.pitch = f.fromPitch + (f.toPitch - f.fromPitch) * t;
      }
    } else {
      const alpha = 1 - Math.exp(-DAMPING_RATE * dt);
      this.target[0] += (this.desiredTarget[0] - this.target[0]) * alpha;
      this.target[1] += (this.desiredTarget[1] - this.target[1]) * alpha;
      this.target[2] += (this.desiredTarget[2] - this.target[2]) * alpha;
      this.distance += (this.desiredDistance - this.distance) * alpha;
      this.yaw += (this.desiredYaw - this.yaw) * alpha;
      this.pitch += (this.desiredPitch - this.pitch) * alpha;
    }

    this.updateMatrices();
  }

  private updateMatrices(): void {
    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);
    const sinY = Math.sin(this.yaw);
    const cosY = Math.cos(this.yaw);

    let ex = this.target[0] + this.distance * cosP * sinY;
    let ey = this.target[1] + this.distance * sinP;
    let ez = this.target[2] + this.distance * cosP * cosY;

    // Ground collision prevention: never let the camera clip below Shibuya DEM
    const half = this.halfWorld;
    if (Math.abs(ex) <= half && Math.abs(ez) <= half) {
      const demY = this.sampleDemBilinear(ex, ez);
      const minEyeY = demY + GROUND_CLEARANCE_M;
      if (ey < minEyeY) {
        ey = minEyeY;
      }
    } else {
      ey = Math.max(ey, this.minElev + GROUND_CLEARANCE_M);
    }

    vec3.set(this.eyePos, ex, ey, ez);

    mat4.lookAt(
      this.viewMatrix,
      this.eyePos,
      vec3.fromValues(this.target[0], this.target[1], this.target[2]),
      vec3.fromValues(0, 1, 0),
    );
    // WebGPU NDC Z is [0, 1] -> MUST use perspectiveZO
    mat4.perspectiveZO(this.projMatrix, this.fovY, this.aspect, this.near, this.far);
    mat4.multiply(this.viewProjMatrix, this.projMatrix, this.viewMatrix);
    mat4.invert(this.invViewProjMatrix, this.viewProjMatrix);
  }

  public getViewProjMatrix(): Float32Array {
    return this.viewProjMatrix as Float32Array;
  }

  public getInvViewProjMatrix(): Float32Array {
    return this.invViewProjMatrix as Float32Array;
  }

  public getNearFar(): { near: number; far: number } {
    return { near: this.near, far: this.far };
  }

  public getEyePosition(): [number, number, number] {
    return [this.eyePos[0], this.eyePos[1], this.eyePos[2]];
  }

  public getTargetPosition(): [number, number, number] {
    return [this.target[0], this.target[1], this.target[2]];
  }

  public getDistance(): number {
    return this.distance;
  }

  public getYawPitch(): { yaw: number; pitch: number } {
    return { yaw: this.yaw, pitch: this.pitch };
  }

  /**
   * High-precision Ray-DEM Marching terrain picker.
   * Reusable directly by What-If spatial editing brushes and hydro profile tool.
   *
   * @param screenX CSS X coordinate relative to canvas left edge
   * @param screenY CSS Y coordinate relative to canvas top edge
   */
  public pickTerrain(screenX: number, screenY: number): TerrainPickResult | null {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const ndcX = (screenX / rect.width) * 2 - 1;
    const ndcY = 1 - (screenY / rect.height) * 2;
    if (ndcX < -1 || ndcX > 1 || ndcY < -1 || ndcY > 1) return null;

    // Unproject near (z=0) and far (z=1) points in WebGPU clip space
    const nearClip = vec4.fromValues(ndcX, ndcY, 0.0, 1.0);
    const farClip = vec4.fromValues(ndcX, ndcY, 1.0, 1.0);
    vec4.transformMat4(nearClip, nearClip, this.invViewProjMatrix);
    vec4.transformMat4(farClip, farClip, this.invViewProjMatrix);

    if (Math.abs(nearClip[3]) < 1e-8 || Math.abs(farClip[3]) < 1e-8) return null;

    const ox = nearClip[0] / nearClip[3];
    const oy = nearClip[1] / nearClip[3];
    const oz = nearClip[2] / nearClip[3];

    const fx = farClip[0] / farClip[3];
    const fy = farClip[1] / farClip[3];
    const fz = farClip[2] / farClip[3];

    let dx = fx - ox;
    let dy = fy - oy;
    let dz = fz - oz;
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-6) return null;
    dx /= len;
    dy /= len;
    dz /= len;

    // Ray-AABB intersection against Shibuya domain box
    const half = this.halfWorld;
    const boxMinX = -half;
    const boxMaxX = half;
    const boxMinZ = -half;
    const boxMaxZ = half;
    const boxMinY = this.minElev - 5.0;
    const boxMaxY = this.maxElev + 5.0;

    let tMin = 0.0;
    let tMax = 10000.0;

    const slabs: [number, number, number, number][] = [
      [ox, dx, boxMinX, boxMaxX],
      [oy, dy, boxMinY, boxMaxY],
      [oz, dz, boxMinZ, boxMaxZ],
    ];

    for (const [o, d, bMin, bMax] of slabs) {
      if (Math.abs(d) < 1e-8) {
        if (o < bMin || o > bMax) return null;
      } else {
        let t1 = (bMin - o) / d;
        let t2 = (bMax - o) / d;
        if (t1 > t2) {
          const tmp = t1;
          t1 = t2;
          t2 = tmp;
        }
        tMin = Math.max(tMin, t1);
        tMax = Math.min(tMax, t2);
        if (tMin > tMax) return null;
      }
    }

    // Coarse Ray-DEM March within [tMin, tMax]
    const span = tMax - tMin;
    const step = clamp(span / 260, 1.5, 4.0);
    let prevT = tMin;
    let hitT = -1;

    for (let t = tMin; t <= tMax + step * 0.5; t += step) {
      const tc = Math.min(t, tMax);
      const px = ox + dx * tc;
      const py = oy + dy * tc;
      const pz = oz + dz * tc;

      if (Math.abs(px) <= half && Math.abs(pz) <= half) {
        const demY = this.sampleDemBilinear(px, pz);
        if (py <= demY) {
          hitT = tc;
          break;
        }
      }
      prevT = tc;
    }

    if (hitT < 0) return null;

    // 10-step binary search refinement (< 1 cm accuracy)
    let lo = prevT;
    let hi = hitT;
    for (let i = 0; i < 10; i++) {
      const mid = 0.5 * (lo + hi);
      const px = ox + dx * mid;
      const py = oy + dy * mid;
      const pz = oz + dz * mid;
      const demY = this.sampleDemBilinear(px, pz);
      if (py <= demY) {
        hi = mid;
      } else {
        lo = mid;
      }
    }

    const x = clamp(ox + dx * hi, -half, half);
    const z = clamp(oz + dz * hi, -half, half);
    const y = this.sampleDemBilinear(x, z);

    const grid = this.gridSize;
    const ix = clamp(Math.floor((x + half) / this.cellSize), 0, grid - 1);
    const iz = clamp(Math.floor((z + half) / this.cellSize), 0, grid - 1);
    const { lat, lon } = enuToLatLon(x, z);

    return { x, y, z, ix, iz, lat, lon };
  }
}
