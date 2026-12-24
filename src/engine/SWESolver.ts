/**
 * Shibuya-4D WebGPU — Local Inertial Shallow Water Solver (LISFLOOD-FP / Bates 2010)
 *
 * GPU buffer layout (grid-parameterized):
 *   - sweStateA / sweStateB: gridSize^2 vec4<f32> [h, qx, qy, max_h] (64 MB x 2 @ 2048^2 Ultra)
 *   - editLayer:             gridSize^2 vec4<f32> [deltaZ_wall, deltaI_mmh, deltaD_mmh, deltaBldgH] (64 MB @ 2048^2)
 *                            (shared zero-copy with WhatIfEditor & LBMSolver)
 */

import sweFluxCode from '../shaders/swe_flux.wgsl?raw';
import sweDepthCode from '../shaders/swe_depth.wgsl?raw';
import {
  computeGridByteSizes,
  type RainPresetId,
  type SweSimConfig,
  type WaterRenderMode,
} from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';

export const STORM_DURATION_MIN = 120;
export const STORM_DURATION_SEC = STORM_DURATION_MIN * 60;

// SweUniforms = 64 bytes (16 x 4B)
const SWE_UNIFORM_BYTES = 64;
const WORKGROUP_SIZE = 16;

// Base simulation time acceleration so 1x = 3s/s, 5x = 15s/s, 20x = 60s/s (1 sim-min per real sec)
const BASE_TIME_SCALE = 3.0;

export interface RainPresetDefinition {
  id: RainPresetId;
  label: string;
  shortLabel: string;
  description: string;
  peakMmh: number;
  total2hMm: number;
  // Keifer-Chu Chicago Design Storm IDF parameters (duration in minutes)
  a: number;
  b: number;
  c: number;
  r: number; // peak position ratio in (0, 1)
}

export const RAIN_PRESETS: readonly RainPresetDefinition[] = [
  {
    id: '10yr',
    label: '10年一遇暴雨',
    shortLabel: '10年',
    description: '峰值 87 mm/h · 局地低洼轻度积水',
    peakMmh: 87.4,
    total2hMm: 79.8,
    a: 320,
    b: 22.0,
    c: 0.42,
    r: 0.22,
  },
  {
    id: '50yr',
    label: '50年一遇暴雨',
    shortLabel: '50年',
    description: '峰值 145 mm/h · 突破东京50mm/h管网标准',
    peakMmh: 144.7,
    total2hMm: 132.2,
    a: 530,
    b: 22.0,
    c: 0.42,
    r: 0.22,
  },
  {
    id: '100yr',
    label: '百年一遇暴雨',
    shortLabel: '百年一遇',
    description: '峰值 194 mm/h · 对标东京想定暴雨，道玄坂高速汇流',
    peakMmh: 193.8,
    total2hMm: 177.1,
    a: 710,
    b: 22.0,
    c: 0.42,
    r: 0.22,
  },
  {
    id: 'extreme_2023',
    label: '2023 极端暴雨',
    shortLabel: '极端120+',
    description: '峰值 235 mm/h · 核心小时 >140 mm/h 突发性特大暴雨',
    peakMmh: 235.2,
    total2hMm: 223.1,
    a: 810,
    b: 22.0,
    c: 0.40,
    r: 0.22,
  },
  {
    id: 'custom',
    label: '自定义恒定降雨',
    shortLabel: '自定义',
    description: '恒定降雨强度滑块（最高 300 mm/h 极限压测）',
    peakMmh: 120,
    total2hMm: 240,
    a: 0,
    b: 1,
    c: 0,
    r: 0.5,
  },
] as const;

const PRESET_MAP = new Map<RainPresetId, RainPresetDefinition>(
  RAIN_PRESETS.map((p) => [p.id, p]),
);

/**
 * Evaluate Chicago Design Storm (Keifer & Chu, 1957) instantaneous rainfall intensity [mm/h]
 * at physical simulation time `simTimeSec`.
 */
export function evaluateRainIntensityMmh(
  presetId: RainPresetId,
  simTimeSec: number,
  customRainMmh: number,
): number {
  if (presetId === 'custom') {
    return Math.max(0, Math.min(300, customRainMmh));
  }

  const preset = PRESET_MAP.get(presetId) ?? RAIN_PRESETS[2];
  const tMin = Math.max(0, simTimeSec / 60);

  // Smooth recession taper after the 120-minute design storm completes (natural drainage phase)
  if (tMin > STORM_DURATION_MIN) {
    const tailMin = tMin - STORM_DURATION_MIN;
    const endIntensity = evaluateChicagoFormula(STORM_DURATION_MIN, preset);
    const decay = Math.exp(-tailMin / 10.0);
    return endIntensity * decay < 0.2 ? 0 : endIntensity * decay;
  }

  return evaluateChicagoFormula(tMin, preset);
}

function evaluateChicagoFormula(tMin: number, p: RainPresetDefinition): number {
  const tp = p.r * STORM_DURATION_MIN;
  const tau = tMin <= tp ? (tp - tMin) / p.r : (tMin - tp) / (1.0 - p.r);
  const num = p.a * ((1.0 - p.c) * tau + p.b);
  const den = Math.pow(tau + p.b, 1.0 + p.c);
  return Math.max(0, num / den);
}

export interface HyetographPoint {
  tMin: number;
  rainMmh: number;
}

/**
 * Sample the 0..120 min hyetograph curve for the live SVG progress chart in SimControlPanel.
 */
export function sampleHyetographCurve(
  presetId: RainPresetId,
  customRainMmh: number,
  samples = 96,
): HyetographPoint[] {
  const pts: HyetographPoint[] = [];
  for (let i = 0; i <= samples; i++) {
    const tMin = (i / samples) * STORM_DURATION_MIN;
    pts.push({
      tMin,
      rainMmh: evaluateRainIntensityMmh(presetId, tMin * 60, customRainMmh),
    });
  }
  return pts;
}

export interface SweHealthSnapshot {
  simTimeSec: number;
  totalSubsteps: number;
  nanCount: number;
  wetCells: number; // h > 0.015m
  deepCells: number; // h >= 0.50m
  maxDepthM: number;
  maxHistoricalDepthM: number;
  maxSpeedMs: number;
  totalVolumeM3: number;
}

export class SWESolver {
  private readonly device: GPUDevice;
  public readonly gridSize: number;
  public readonly cellSize: number;
  public readonly dispatchGroups: number;
  public readonly stateByteLength: number;
  public readonly editLayerByteLength: number;
  public readonly massAccumCount: number;
  public readonly massAccumByteLength: number;
  private readonly maxSafeSubstepDt: number;

  /** gridSize^2 vec4<f32> [h, qx, qy, max_h] (16 MB @ 1024^2, 64 MB @ 2048^2) — Authoritative post-step state */
  public readonly sweStateA: GPUBuffer;
  /** gridSize^2 vec4<f32> [h, qx, qy, max_h] — Ping-pong intermediate buffer */
  public readonly sweStateB: GPUBuffer;
  /** gridSize^2 vec4<f32> [deltaZ_wall, deltaI_mmh, deltaD_mmh, deltaBldgH] — Shared zero-copy with WhatIfEditor & LBM */
  public readonly editLayerBuffer: GPUBuffer;
  /** gridSize^2 vec4<f32> [effectiveBed, manningN^2, totalSinkMs, isSolidFlag] — Pre-baked compact hydraulic cache */
  private readonly sweStaticBuffer: GPUBuffer;
  /** (dispatchGroups^2) vec4<f32> [rain_m3, drain_m3, outflow_m3, displaced_m3] — Exact race-free mass balance accumulator */
  public readonly massAccumBuffer: GPUBuffer;

  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformRaw = new ArrayBuffer(SWE_UNIFORM_BYTES);
  private readonly uniformU32 = new Uint32Array(this.uniformRaw);
  private readonly uniformF32 = new Float32Array(this.uniformRaw);

  private readonly bakeStaticPipeline: GPUComputePipeline;
  private readonly bakeUniformBindGroup: GPUBindGroup;
  private readonly bakeIoBindGroup: GPUBindGroup;
  private staticCacheDirty = true;

  private readonly fluxPipeline: GPUComputePipeline;
  private readonly depthPipeline: GPUComputePipeline;
  private readonly fluxBindGroup: GPUBindGroup;
  private readonly depthBindGroup: GPUBindGroup;

  // Simulation state & controls
  private running = true;
  private speedMultiplier: 1 | 5 | 20 = 20;
  private substepsPerFrame = 8;
  private rainPreset: RainPresetId = '100yr';
  private customRainMmh = 120;
  private waterRenderMode: WaterRenderMode = 'optical';
  private simTimeSec = 0;
  private currentRainMmh = 0;
  private totalSubsteps = 0;
  private lastSubDt = 0;
  private destroyed = false;

  constructor(device: GPUDevice, assets: GpuShibuyaAssets) {
    this.device = device;
    const { gridSize, cellSize } = assets.dataset.manifest;
    const sizes = computeGridByteSizes(gridSize);
    this.gridSize = gridSize;
    this.cellSize = cellSize;
    this.dispatchGroups = Math.ceil(gridSize / WORKGROUP_SIZE);
    this.stateByteLength = sizes.sweStateBytes;
    this.editLayerByteLength = sizes.editLayerBytes;
    this.massAccumCount = this.dispatchGroups * this.dispatchGroups;
    this.massAccumByteLength = this.massAccumCount * 16;
    // Strict CFL-safe upper bound scaled by dx: 0.22s at dx=2.0m, 0.11s at dx=1.0m
    this.maxSafeSubstepDt = 0.11 * cellSize;
    // Ultra 2048^2 defaults to 8 sub-steps/frame (8-12 range); 1024^2 defaults to 6
    this.substepsPerFrame = gridSize >= 2048 ? 8 : 6;

    const stateUsage =
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    // 1. Parameterized Chapter 2.2 Storage Buffers (zero-initialized by WebGPU spec)
    this.sweStateA = device.createBuffer({
      label: 'shibuya-swe-state-A',
      size: this.stateByteLength,
      usage: stateUsage,
    });

    this.sweStateB = device.createBuffer({
      label: 'shibuya-swe-state-B',
      size: this.stateByteLength,
      usage: stateUsage,
    });

    this.editLayerBuffer = device.createBuffer({
      label: 'shibuya-edit-layer',
      size: this.editLayerByteLength,
      usage: stateUsage,
    });

    this.sweStaticBuffer = device.createBuffer({
      label: 'shibuya-swe-static-cache',
      size: this.stateByteLength,
      usage: GPUBufferUsage.STORAGE,
    });

    this.massAccumBuffer = device.createBuffer({
      label: 'shibuya-swe-mass-accum',
      size: this.massAccumByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    this.uniformBuffer = device.createBuffer({
      label: 'shibuya-swe-uniforms',
      size: SWE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2. Flux Compute Pipeline (swe_flux.wgsl: A -> B, reads compact sweStatic)
    const fluxModule = device.createShaderModule({
      label: 'swe_flux.wgsl',
      code: sweFluxCode,
    });

    const fluxBgl = device.createBindGroupLayout({
      label: 'shibuya-swe-flux-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.fluxPipeline = device.createComputePipeline({
      label: 'shibuya-swe-flux-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [fluxBgl] }),
      compute: { module: fluxModule, entryPoint: 'main' },
    });

    this.fluxBindGroup = device.createBindGroup({
      label: 'shibuya-swe-flux-bg',
      layout: fluxBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.sweStateA } },
        { binding: 2, resource: { buffer: this.sweStateB } },
        { binding: 3, resource: { buffer: this.sweStaticBuffer } },
      ],
    });

    // 3. Depth & Continuity + Static Pre-Bake Compute Pipelines (swe_depth.wgsl)
    const depthModule = device.createShaderModule({
      label: 'swe_depth.wgsl',
      code: sweDepthCode,
    });

    const depthBgl = device.createBindGroupLayout({
      label: 'shibuya-swe-depth-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.depthPipeline = device.createComputePipeline({
      label: 'shibuya-swe-depth-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [depthBgl] }),
      compute: { module: depthModule, entryPoint: 'main' },
    });

    this.depthBindGroup = device.createBindGroup({
      label: 'shibuya-swe-depth-bg',
      layout: depthBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.sweStateB } },
        { binding: 2, resource: { buffer: this.sweStateA } },
        { binding: 3, resource: { buffer: this.sweStaticBuffer } },
        { binding: 4, resource: { buffer: this.massAccumBuffer } },
      ],
    });

    // Pre-bake static hydraulic cache pipeline (Group 0: uniform only, Group 1: dem/bldg/surf/edit -> sweStatic)
    const bakeUniformBgl = device.createBindGroupLayout({
      label: 'shibuya-swe-bake-uniform-bgl',
      entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }],
    });
    const bakeIoBgl = device.createBindGroupLayout({
      label: 'shibuya-swe-bake-io-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.bakeStaticPipeline = device.createComputePipeline({
      label: 'shibuya-swe-bake-static-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bakeUniformBgl, bakeIoBgl] }),
      compute: { module: depthModule, entryPoint: 'bake_static' },
    });

    this.bakeUniformBindGroup = device.createBindGroup({
      label: 'shibuya-swe-bake-uniform-bg',
      layout: bakeUniformBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });

    this.bakeIoBindGroup = device.createBindGroup({
      label: 'shibuya-swe-bake-io-bg',
      layout: bakeIoBgl,
      entries: [
        { binding: 0, resource: { buffer: assets.demBuffer } },
        { binding: 1, resource: { buffer: assets.bldgMaskBuffer } },
        { binding: 2, resource: { buffer: assets.surfaceParamsBuffer } },
        { binding: 3, resource: { buffer: this.editLayerBuffer } },
        { binding: 4, resource: { buffer: this.sweStaticBuffer } },
      ],
    });

    this.currentRainMmh = evaluateRainIntensityMmh(
      this.rainPreset,
      this.simTimeSec,
      this.customRainMmh,
    );
  }

  public getStateBuffer(): GPUBuffer {
    return this.sweStateA;
  }

  public getEditLayerBuffer(): GPUBuffer {
    return this.editLayerBuffer;
  }

  public getMassAccumBuffer(): GPUBuffer {
    return this.massAccumBuffer;
  }

  public markStaticCacheDirty(): void {
    this.staticCacheDirty = true;
  }

  public getVramBytes(): number {
    return (
      this.stateByteLength * 3 +
      this.editLayerByteLength +
      this.massAccumByteLength +
      SWE_UNIFORM_BYTES
    );
  }

  public getConfig(): SweSimConfig {
    return {
      running: this.running,
      speedMultiplier: this.speedMultiplier,
      substepsPerFrame: this.substepsPerFrame,
      rainPreset: this.rainPreset,
      customRainMmh: this.customRainMmh,
      simTimeSec: this.simTimeSec,
      currentRainMmh: this.currentRainMmh,
      waterRenderMode: this.waterRenderMode,
    };
  }

  public getLastSubDt(): number {
    return this.lastSubDt;
  }

  public setRunning(running: boolean): void {
    this.running = running;
  }

  public toggleRunning(): boolean {
    this.running = !this.running;
    return this.running;
  }

  public setSpeedMultiplier(mult: 1 | 5 | 20): void {
    this.speedMultiplier = mult;
  }

  public setSubstepsPerFrame(substeps: number): void {
    this.substepsPerFrame = Math.max(4, Math.min(12, Math.round(substeps)));
  }

  public setRainPreset(preset: RainPresetId): void {
    this.rainPreset = preset;
    this.currentRainMmh = evaluateRainIntensityMmh(
      this.rainPreset,
      this.simTimeSec,
      this.customRainMmh,
    );
  }

  public setCustomRainMmh(mmh: number): void {
    this.customRainMmh = Math.max(0, Math.min(300, mmh));
    if (this.rainPreset === 'custom') {
      this.currentRainMmh = this.customRainMmh;
    }
  }

  public setWaterRenderMode(mode: WaterRenderMode): void {
    this.waterRenderMode = mode;
  }

  public getWaterRenderMode(): WaterRenderMode {
    return this.waterRenderMode;
  }

  /**
   * Zero-fill sweStateA & sweStateB and reset simulation clock to 00:00:00.
   * Preserves editLayer so What-If scenarios can be re-run cleanly.
   */
  public reset(): void {
    if (this.destroyed) return;
    const encoder = this.device.createCommandEncoder({ label: 'shibuya-swe-reset' });
    encoder.clearBuffer(this.sweStateA);
    encoder.clearBuffer(this.sweStateB);
    encoder.clearBuffer(this.massAccumBuffer);
    this.device.queue.submit([encoder.finish()]);

    this.simTimeSec = 0;
    this.totalSubsteps = 0;
    this.currentRainMmh = evaluateRainIntensityMmh(
      this.rainPreset,
      this.simTimeSec,
      this.customRainMmh,
    );
  }

  private writeUniforms(subDt: number, rainMmh: number): void {
    const u32 = this.uniformU32;
    const f32 = this.uniformF32;

    u32[0] = this.gridSize;
    u32[1] = this.totalSubsteps & 0xffffffff;
    u32[2] = 1; // flags bit 0: open outflow boundaries enabled
    u32[3] = 0;

    f32[4] = this.cellSize;
    f32[5] = subDt;
    f32[6] = 9.81; // gravity
    f32[7] = rainMmh / 3_600_000.0; // mm/h -> m/s
    f32[8] = 0.0001; // minDepth = 0.1 mm
    f32[9] = 10.0; // maxVel = 10.0 m/s
    f32[10] = 0.90; // de Almeida (2012) inertial Q-centering stabilization
    f32[11] = this.simTimeSec;

    f32[12] = 0;
    f32[13] = 0;
    f32[14] = 0;
    f32[15] = 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformRaw);
  }

  /**
   * Encode 4..8 Bates (2010) sub-steps (flux -> depth) inside a single GPUComputePass
   * measured by WebGPU timestamp-query slots 2..3.
   * Returns true if compute work was dispatched.
   */
  public encodeStep(
    encoder: GPUCommandEncoder,
    frameDtSec: number,
    timestampWrites?: GPUComputePassTimestampWrites,
    substepOverride?: number,
  ): boolean {
    if (!this.running || this.destroyed) {
      return false;
    }

    const clampedFrameDt = Math.max(0.001, Math.min(0.03334, frameDtSec));
    const substeps =
      substepOverride !== undefined
        ? Math.max(2, Math.min(this.substepsPerFrame, Math.round(substepOverride)))
        : this.substepsPerFrame;
    const rawSubDt = (clampedFrameDt * this.speedMultiplier * BASE_TIME_SCALE) / substeps;
    const subDt = Math.min(rawSubDt, this.maxSafeSubstepDt);
    this.lastSubDt = subDt;

    this.currentRainMmh = evaluateRainIntensityMmh(
      this.rainPreset,
      this.simTimeSec,
      this.customRainMmh,
    );

    this.writeUniforms(subDt, this.currentRainMmh);

    const pass = encoder.beginComputePass({
      label: 'shibuya-swe-compute-pass',
      timestampWrites,
    });

    if (this.staticCacheDirty) {
      this.staticCacheDirty = false;
      pass.setPipeline(this.bakeStaticPipeline);
      pass.setBindGroup(0, this.bakeUniformBindGroup);
      pass.setBindGroup(1, this.bakeIoBindGroup);
      pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
    }

    for (let s = 0; s < substeps; s++) {
      // Pass 1: Local inertial flux update (sweStateA -> sweStateB)
      pass.setPipeline(this.fluxPipeline);
      pass.setBindGroup(0, this.fluxBindGroup);
      pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);

      // Pass 2: Mass-conserving depth & source/sink update (sweStateB -> sweStateA)
      pass.setPipeline(this.depthPipeline);
      pass.setBindGroup(0, this.depthBindGroup);
      pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
    }

    pass.end();

    this.simTimeSec += subDt * substeps;
    this.totalSubsteps += substeps;
    return true;
  }

  /**
   * Headless fast-forward helper for automated stability stress testing (e.g. 250 mm/h for 2 hours).
   * Dispatches `numSteps` substeps at fixed `dt` in batches to keep GPU queue responsive.
   */
  public async runBatchSubsteps(numSubsteps: number, dtSec = 0.1): Promise<void> {
    if (this.destroyed) return;
    const safeDt = Math.max(0.01, Math.min(this.maxSafeSubstepDt, dtSec));
    const batchSize = 64;
    let remaining = Math.max(0, Math.floor(numSubsteps));

    while (remaining > 0 && !this.destroyed) {
      const count = Math.min(batchSize, remaining);
      this.currentRainMmh = evaluateRainIntensityMmh(
        this.rainPreset,
        this.simTimeSec,
        this.customRainMmh,
      );
      this.writeUniforms(safeDt, this.currentRainMmh);

      const encoder = this.device.createCommandEncoder({ label: 'shibuya-swe-batch' });
      const pass = encoder.beginComputePass({ label: 'shibuya-swe-batch-pass' });
      if (this.staticCacheDirty) {
        this.staticCacheDirty = false;
        pass.setPipeline(this.bakeStaticPipeline);
        pass.setBindGroup(0, this.bakeUniformBindGroup);
        pass.setBindGroup(1, this.bakeIoBindGroup);
        pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
      }
      for (let i = 0; i < count; i++) {
        pass.setPipeline(this.fluxPipeline);
        pass.setBindGroup(0, this.fluxBindGroup);
        pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);

        pass.setPipeline(this.depthPipeline);
        pass.setBindGroup(0, this.depthBindGroup);
        pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
      }
      pass.end();
      this.device.queue.submit([encoder.finish()]);

      this.simTimeSec += safeDt * count;
      this.totalSubsteps += count;
      remaining -= count;
    }

    await this.device.queue.onSubmittedWorkDone();
  }

  /**
   * On-demand full-grid GPU->CPU health check (ONLY for verification / diagnostics, never called in render loop).
   */
  public async inspectHealthAsync(): Promise<SweHealthSnapshot> {
    const byteLen = this.stateByteLength;
    const staging = this.device.createBuffer({
      label: 'shibuya-swe-health-staging',
      size: byteLen,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'shibuya-swe-health-copy' });
      encoder.copyBufferToBuffer(this.sweStateA, 0, staging, 0, byteLen);
      this.device.queue.submit([encoder.finish()]);

      await staging.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(staging.getMappedRange());
      const cellCount = this.gridSize * this.gridSize;
      const cellArea = this.cellSize * this.cellSize;

      let nanCount = 0;
      let wetCells = 0;
      let deepCells = 0;
      let maxDepthM = 0;
      let maxHistoricalDepthM = 0;
      let maxSpeedMs = 0;
      let totalDepthSum = 0;

      const grid = this.gridSize;
      for (let i = 0; i < cellCount; i++) {
        const base = i * 4;
        const h = data[base];
        const qx = data[base + 1];
        const qy = data[base + 2];
        const mh = data[base + 3];

        if (!Number.isFinite(h) || !Number.isFinite(qx) || !Number.isFinite(qy) || !Number.isFinite(mh)) {
          nanCount++;
          continue;
        }
        totalDepthSum += h;
        if (h > 0.015) wetCells++;
        if (h >= 0.5) deepCells++;
        if (h > maxDepthM) maxDepthM = h;
        if (mh > maxHistoricalDepthM) maxHistoricalDepthM = mh;
        if (h > 0.05) {
          const ix = i % grid;
          const iz = (i - ix) / grid;
          const hE = ix + 1 < grid ? data[(i + 1) * 4] : h;
          const hS = iz + 1 < grid ? data[(i + grid) * 4] : h;
          const vx = qx / Math.max(h, hE, 0.05);
          const vy = qy / Math.max(h, hS, 0.05);
          const spd = Math.hypot(vx, vy);
          if (spd > maxSpeedMs) maxSpeedMs = spd;
        }
      }

      staging.unmap();
      return {
        simTimeSec: this.simTimeSec,
        totalSubsteps: this.totalSubsteps,
        nanCount,
        wetCells,
        deepCells,
        maxDepthM,
        maxHistoricalDepthM,
        maxSpeedMs,
        totalVolumeM3: totalDepthSum * cellArea,
      };
    } finally {
      staging.destroy();
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.sweStateA.destroy();
    this.sweStateB.destroy();
    this.sweStaticBuffer.destroy();
    this.editLayerBuffer.destroy();
    this.massAccumBuffer.destroy();
    this.uniformBuffer.destroy();
  }
}
