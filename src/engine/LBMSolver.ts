/**
 * Shibuya-4D WebGPU — 2.5D Urban Wind Field Solver (LBM D2Q9 + Smagorinsky LES)
 *
 * GPU buffer layout:
 *   - lbmDistA / lbmDistB : 1024x1024 x 9 x f32 (SoA) = 37,748,736 B x 2 = 72 MB
 *   - windFieldTex        : 1024x1024 rgba16float [ux_ms, uy_ms, speed_ms, curl_s1] = 8 MB
 *                           (zero-copy shared with render_wind_slice.wgsl & ParticleSystem)
 *   - solidMaskBuffer     : 1024x1024 u32 dynamic obstacle mask (4 MB)
 *                           merged in real time from 2048^2 bldg_mask.rg32f + editLayer.w
 *                           using roofElev > dem + z_slice
 */

import lbmStepCode from '../shaders/lbm_step.wgsl?raw';
import { SHIBUYA_CONSTANTS, type LbmWindConfig } from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';

const LBM_GRID_SIZE = SHIBUYA_CONSTANTS.LBM_GRID_SIZE; // 1024
const LBM_CELL_SIZE = SHIBUYA_CONSTANTS.LBM_CELL_SIZE_M; // 2.0 m
const LBM_CELL_COUNT = LBM_GRID_SIZE * LBM_GRID_SIZE; // 1,048,576
const LBM_DIST_BYTES = SHIBUYA_CONSTANTS.LBM_DIST_BYTE_LENGTH; // 36 MB (37,748,736 B)
const LBM_SOLID_MASK_BYTES = LBM_CELL_COUNT * 4; // 4 MB
const LBM_UNIFORM_BYTES = 64; // 16 x 4B
const WORKGROUP_SIZE = 16;
const DISPATCH_GROUPS = LBM_GRID_SIZE / WORKGROUP_SIZE; // 64

export interface LbmHealthSnapshot {
  totalSteps: number;
  inletSpeedMs: number;
  windDirectionDeg: number;
  sliceHeightM: number;
  nanCount: number;
  solidCells: number;
  solidRatio: number;
  fluidCells: number;
  meanSpeedMs: number;
  maxSpeedMs: number;
  venturiRatio: number;
  maxAbsCurl: number;
  vortexCells: number;
}

export interface LbmRegionSample {
  solidCells: number;
  fluidCells: number;
  meanSpeedMs: number;
  minSpeedMs: number;
  maxSpeedMs: number;
  meanAbsCurl: number;
  maxAbsCurl: number;
}

/**
 * Decode IEEE-754 binary16 (uint16) to JS float64 for diagnostic readback.
 */
function decodeFloat16(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

/**
 * Convert meteorological wind-from angle (0=N, 90=E, 180=S, 270=W) into
 * Local ENU unit flow direction vector (dirX = +East, dirZ = +South).
 */
export function windDirectionToVector(deg: number): [number, number] {
  const rad = (((deg % 360) + 360) % 360) * (Math.PI / 180);
  // Wind FROM North (0 deg) blows South (+Z); FROM West (270 deg) blows East (+X)
  return [-Math.sin(rad), Math.cos(rad)];
}

export class LBMSolver {
  private readonly device: GPUDevice;
  public readonly lbmSize = LBM_GRID_SIZE;
  public readonly cellSize = LBM_CELL_SIZE;
  private readonly srcGridSize: number;

  /** 1024x1024 x 9 x f32 SoA distribution buffers (36 MB x 2 = 72 MB) */
  public readonly lbmDistA: GPUBuffer;
  public readonly lbmDistB: GPUBuffer;

  /** 1024x1024 rgba16float [ux_ms, uy_ms, speed_ms, curl_s1] (8 MB) — Zero-copy for rendering and particle advection */
  public readonly windFieldTex: GPUTexture;
  public readonly windFieldView: GPUTextureView;
  public readonly windSampler: GPUSampler;

  /** 1024x1024 u32 dynamic solid obstacle mask (4 MB) — 0=fluid, 1=solid */
  public readonly solidMaskBuffer: GPUBuffer;

  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformRaw = new ArrayBuffer(LBM_UNIFORM_BYTES);
  private readonly uniformU32 = new Uint32Array(this.uniformRaw);
  private readonly uniformF32 = new Float32Array(this.uniformRaw);

  private readonly updateMaskPipeline: GPUComputePipeline;
  private readonly initPipeline: GPUComputePipeline;
  private readonly stepPipeline: GPUComputePipeline;
  private readonly windFieldPipeline: GPUComputePipeline;

  private readonly uniformBindGroup: GPUBindGroup;
  private readonly maskBindGroup: GPUBindGroup;
  private readonly stepAtoBBindGroup: GPUBindGroup;
  private readonly stepBtoABindGroup: GPUBindGroup;
  private readonly windOutFromABindGroup: GPUBindGroup;
  private readonly windOutFromBBindGroup: GPUBindGroup;

  // Ping-pong state & controls
  private currentIsA = true;
  private maskDirty = true;
  private needsInit = true;
  private destroyed = false;

  private running = true;
  private substepsPerFrame = 6;
  private windSpeedMs = 18.0; // Default 18 m/s (strong urban gale, vivid channeling & vortices)
  private windDirectionDeg = 235.0; // Default SW wind (235 deg, blowing SW -> NE across Shibuya)
  private sliceHeightM = 10.0; // Default z_slice = 10 m AGL (street-canyon Venturi height)
  private visualMode: 'speed' | 'vorticity' = 'speed';
  private sliceOpacity = 0.58;
  private totalSteps = 0;

  constructor(
    device: GPUDevice,
    assets: GpuShibuyaAssets,
    editLayerBuffer: GPUBuffer,
  ) {
    this.device = device;
    this.srcGridSize = assets.dataset.manifest.gridSize;

    // 1. Allocate LBM buffers and textures
    this.lbmDistA = device.createBuffer({
      label: 'shibuya-lbm-dist-A-36mb',
      size: LBM_DIST_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    this.lbmDistB = device.createBuffer({
      label: 'shibuya-lbm-dist-B-36mb',
      size: LBM_DIST_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    this.solidMaskBuffer = device.createBuffer({
      label: 'shibuya-lbm-solid-mask-4mb',
      size: LBM_SOLID_MASK_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.windFieldTex = device.createTexture({
      label: 'shibuya-lbm-wind-field-rgba16f',
      size: [LBM_GRID_SIZE, LBM_GRID_SIZE, 1],
      format: 'rgba16float',
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    this.windFieldView = this.windFieldTex.createView();

    this.windSampler = device.createSampler({
      label: 'shibuya-lbm-wind-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.uniformBuffer = device.createBuffer({
      label: 'shibuya-lbm-uniforms',
      size: LBM_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2. Shader Module & Explicit Bind Group Layouts
    const lbmModule = device.createShaderModule({
      label: 'lbm_step.wgsl',
      code: lbmStepCode,
    });

    const uniformBgl = device.createBindGroupLayout({
      label: 'shibuya-lbm-uniform-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });

    const maskBgl = device.createBindGroupLayout({
      label: 'shibuya-lbm-mask-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const stepBgl = device.createBindGroupLayout({
      label: 'shibuya-lbm-step-bgl',
      entries: [
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    const windOutBgl = device.createBindGroupLayout({
      label: 'shibuya-lbm-wind-out-bgl',
      entries: [
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: {
            access: 'write-only',
            format: 'rgba16float',
            viewDimension: '2d',
          },
        },
      ],
    });

    this.updateMaskPipeline = device.createComputePipeline({
      label: 'shibuya-lbm-update-mask-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, maskBgl] }),
      compute: { module: lbmModule, entryPoint: 'update_mask' },
    });

    this.initPipeline = device.createComputePipeline({
      label: 'shibuya-lbm-init-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, stepBgl] }),
      compute: { module: lbmModule, entryPoint: 'init_lbm' },
    });

    this.stepPipeline = device.createComputePipeline({
      label: 'shibuya-lbm-step-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, stepBgl] }),
      compute: { module: lbmModule, entryPoint: 'step_lbm' },
    });

    this.windFieldPipeline = device.createComputePipeline({
      label: 'shibuya-lbm-wind-field-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, windOutBgl] }),
      compute: { module: lbmModule, entryPoint: 'write_wind_field' },
    });

    // 3. Bind Groups
    this.uniformBindGroup = device.createBindGroup({
      label: 'shibuya-lbm-uniform-bg',
      layout: uniformBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });

    this.maskBindGroup = device.createBindGroup({
      label: 'shibuya-lbm-mask-bg',
      layout: maskBgl,
      entries: [
        { binding: 0, resource: { buffer: assets.demBuffer } },
        { binding: 1, resource: { buffer: assets.bldgMaskBuffer } },
        { binding: 2, resource: { buffer: editLayerBuffer } },
        { binding: 3, resource: { buffer: this.solidMaskBuffer } },
      ],
    });

    this.stepAtoBBindGroup = device.createBindGroup({
      label: 'shibuya-lbm-step-A-to-B-bg',
      layout: stepBgl,
      entries: [
        { binding: 4, resource: { buffer: this.lbmDistA } },
        { binding: 5, resource: { buffer: this.lbmDistB } },
        { binding: 6, resource: { buffer: this.solidMaskBuffer } },
      ],
    });

    this.stepBtoABindGroup = device.createBindGroup({
      label: 'shibuya-lbm-step-B-to-A-bg',
      layout: stepBgl,
      entries: [
        { binding: 4, resource: { buffer: this.lbmDistB } },
        { binding: 5, resource: { buffer: this.lbmDistA } },
        { binding: 6, resource: { buffer: this.solidMaskBuffer } },
      ],
    });

    this.windOutFromABindGroup = device.createBindGroup({
      label: 'shibuya-lbm-wind-out-A-bg',
      layout: windOutBgl,
      entries: [
        { binding: 4, resource: { buffer: this.lbmDistA } },
        { binding: 6, resource: { buffer: this.solidMaskBuffer } },
        { binding: 7, resource: this.windFieldView },
      ],
    });

    this.windOutFromBBindGroup = device.createBindGroup({
      label: 'shibuya-lbm-wind-out-B-bg',
      layout: windOutBgl,
      entries: [
        { binding: 4, resource: { buffer: this.lbmDistB } },
        { binding: 6, resource: { buffer: this.solidMaskBuffer } },
        { binding: 7, resource: this.windFieldView },
      ],
    });
  }

  public getVramBytes(): number {
    return (
      LBM_DIST_BYTES * 2 +
      SHIBUYA_CONSTANTS.WIND_FIELD_TEX_BYTE_LENGTH +
      LBM_SOLID_MASK_BYTES +
      LBM_UNIFORM_BYTES
    );
  }

  public getConfig(): LbmWindConfig {
    return {
      running: this.running,
      substepsPerFrame: this.substepsPerFrame,
      windSpeedMs: this.windSpeedMs,
      windDirectionDeg: this.windDirectionDeg,
      sliceHeightM: this.sliceHeightM,
      visualMode: this.visualMode,
      sliceOpacity: this.sliceOpacity,
      sliceEnabled: true,
      totalSteps: this.totalSteps,
      particleCount: 500000,
      particlesEnabled: true,
    };
  }

  public setRunning(running: boolean): void {
    this.running = running;
  }

  public toggleRunning(): boolean {
    this.running = !this.running;
    return this.running;
  }

  public setSubstepsPerFrame(substeps: number): void {
    this.substepsPerFrame = Math.max(2, Math.min(12, Math.round(substeps)));
  }

  public setWindSpeedMs(speedMs: number): void {
    this.windSpeedMs = Math.max(5.0, Math.min(40.0, speedMs));
  }

  public setWindDirectionDeg(deg: number): void {
    this.windDirectionDeg = ((deg % 360) + 360) % 360;
  }

  public setSliceHeightM(heightM: number): void {
    const clamped = Math.max(2.0, Math.min(200.0, heightM));
    if (Math.abs(clamped - this.sliceHeightM) > 1e-4) {
      this.sliceHeightM = clamped;
      this.maskDirty = true;
    }
  }

  public setVisualMode(mode: 'speed' | 'vorticity'): void {
    this.visualMode = mode;
  }

  public setSliceOpacity(opacity: number): void {
    this.sliceOpacity = Math.max(0.25, Math.min(0.95, opacity));
  }

  /**
   * Called whenever WhatIfEditor builds or demolishes a building in editLayer.w.
   */
  public markMaskDirty(): void {
    this.maskDirty = true;
  }

  /**
   * Reset distributions to fresh uniform equilibrium at current speed/direction & slice height.
   */
  public reset(): void {
    this.maskDirty = true;
    this.needsInit = true;
    this.currentIsA = true;
    this.totalSteps = 0;
  }

  private writeUniforms(): void {
    // Map physical wind speed [5, 40] m/s -> Mach-safe lattice inlet speed [0.085, 0.120]
    // Even with 2.0x Venturi acceleration between skyscrapers, |u_lb| <= 0.24 << 0.30 stability cap.
    const speedT = (this.windSpeedMs - 5.0) / 35.0;
    const uLbInlet = 0.085 + 0.035 * speedT;
    const physScale = this.windSpeedMs / uLbInlet;
    const [dirX, dirZ] = windDirectionToVector(this.windDirectionDeg);

    // Higher Re at stronger typhoon wind -> slightly lower base tau0, Smagorinsky LES handles shear layers
    const tau0 = 0.526 - 0.008 * speedT; // [0.526 @ 5m/s .. 0.518 @ 40m/s]
    const smagCs = 0.18;

    const u32 = this.uniformU32;
    const f32 = this.uniformF32;

    u32[0] = LBM_GRID_SIZE;
    u32[1] = this.srcGridSize;
    u32[2] = this.totalSteps >>> 0;
    u32[3] = 0;

    f32[4] = dirX * uLbInlet;
    f32[5] = dirZ * uLbInlet;
    f32[6] = tau0;
    f32[7] = smagCs;

    f32[8] = this.sliceHeightM;
    f32[9] = physScale;
    f32[10] = LBM_CELL_SIZE;
    f32[11] = this.windSpeedMs;

    f32[12] = 0;
    f32[13] = 0;
    f32[14] = 0;
    f32[15] = 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformRaw);
  }

  /**
   * Encode LBM mask sync, initialization/warmup (if needed), N ping-pong D2Q9-LES steps,
   * and final windFieldTex [ux, uy, speed, curl] export inside a single GPUComputePass
   * measured by WebGPU timestamp-query slots 10..11.
   */
  public encodeStep(
    encoder: GPUCommandEncoder,
    timestampWrites?: GPUComputePassTimestampWrites,
    forceRun = false,
    substepOverride?: number,
  ): boolean {
    if (this.destroyed) return false;
    const shouldStep = this.running || forceRun || this.needsInit;
    if (!shouldStep && !this.maskDirty) {
      return false;
    }

    this.writeUniforms();

    const pass = encoder.beginComputePass({
      label: 'shibuya-lbm-compute-pass',
      timestampWrites,
    });
    pass.setBindGroup(0, this.uniformBindGroup);

    // 1. Update dynamic obstacle mask if z_slice or editLayer.w changed
    if (this.maskDirty) {
      this.maskDirty = false;
      pass.setPipeline(this.updateMaskPipeline);
      pass.setBindGroup(1, this.maskBindGroup);
      pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
    }

    // 2. First-frame initialization + quick 24-step warmup so wakes & channeling appear instantly
    let stepsToRun = 0;
    if (this.needsInit) {
      this.needsInit = false;
      this.currentIsA = true;
      pass.setPipeline(this.initPipeline);
      pass.setBindGroup(1, this.stepBtoABindGroup); // writes into lbmDistA (binding 5)
      pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
      stepsToRun = 24;
    } else if (this.running || forceRun) {
      stepsToRun =
        substepOverride !== undefined
          ? Math.max(2, Math.min(this.substepsPerFrame, Math.round(substepOverride)))
          : this.substepsPerFrame;
    }

    // 3. Ping-pong D2Q9 + Smagorinsky LES iterations
    if (stepsToRun > 0) {
      pass.setPipeline(this.stepPipeline);
      for (let s = 0; s < stepsToRun; s++) {
        pass.setBindGroup(1, this.currentIsA ? this.stepAtoBBindGroup : this.stepBtoABindGroup);
        pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
        this.currentIsA = !this.currentIsA;
      }
      this.totalSteps += stepsToRun;
    }

    // 4. Write physical [ux, uy, speed, curl] into windFieldTex (1024x1024 rgba16float)
    pass.setPipeline(this.windFieldPipeline);
    pass.setBindGroup(1, this.currentIsA ? this.windOutFromABindGroup : this.windOutFromBBindGroup);
    pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);

    pass.end();
    return true;
  }

  /**
   * Headless batch stepper for automated stability & vortex-shedding verification (never called in render loop).
   */
  public async runBatchSteps(numSteps: number): Promise<void> {
    if (this.destroyed) return;
    let remaining = Math.max(0, Math.floor(numSteps));
    const batchSize = 32;

    while (remaining > 0 && !this.destroyed) {
      const count = Math.min(batchSize, remaining);
      this.writeUniforms();

      const encoder = this.device.createCommandEncoder({ label: 'shibuya-lbm-batch' });
      const pass = encoder.beginComputePass({ label: 'shibuya-lbm-batch-pass' });
      pass.setBindGroup(0, this.uniformBindGroup);

      if (this.maskDirty) {
        this.maskDirty = false;
        pass.setPipeline(this.updateMaskPipeline);
        pass.setBindGroup(1, this.maskBindGroup);
        pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
      }

      if (this.needsInit) {
        this.needsInit = false;
        this.currentIsA = true;
        pass.setPipeline(this.initPipeline);
        pass.setBindGroup(1, this.stepBtoABindGroup);
        pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
      }

      pass.setPipeline(this.stepPipeline);
      for (let i = 0; i < count; i++) {
        pass.setBindGroup(1, this.currentIsA ? this.stepAtoBBindGroup : this.stepBtoABindGroup);
        pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);
        this.currentIsA = !this.currentIsA;
      }
      this.totalSteps += count;

      pass.setPipeline(this.windFieldPipeline);
      pass.setBindGroup(1, this.currentIsA ? this.windOutFromABindGroup : this.windOutFromBBindGroup);
      pass.dispatchWorkgroups(DISPATCH_GROUPS, DISPATCH_GROUPS, 1);

      pass.end();
      this.device.queue.submit([encoder.finish()]);
      remaining -= count;
    }

    await this.device.queue.onSubmittedWorkDone();
  }

  /**
   * On-demand full-grid GPU->CPU health audit (ONLY for verification / diagnostics).
   * Reads windFieldTex (rgba16float) and solidMaskBuffer to verify 0 NaN, Venturi acceleration,
   * dynamic obstacle coverage, and Karman vortex shedding vorticity.
   */
  public async inspectHealthAsync(): Promise<LbmHealthSnapshot> {
    const bytesPerRow = LBM_GRID_SIZE * 8; // 8192 (multiple of 256)
    const texBytes = bytesPerRow * LBM_GRID_SIZE; // 8 MB

    const texStaging = this.device.createBuffer({
      label: 'shibuya-lbm-wind-health-staging',
      size: texBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const maskStaging = this.device.createBuffer({
      label: 'shibuya-lbm-mask-health-staging',
      size: LBM_SOLID_MASK_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'shibuya-lbm-health-copy' });
      encoder.copyTextureToBuffer(
        { texture: this.windFieldTex },
        { buffer: texStaging, bytesPerRow, rowsPerImage: LBM_GRID_SIZE },
        [LBM_GRID_SIZE, LBM_GRID_SIZE, 1],
      );
      encoder.copyBufferToBuffer(this.solidMaskBuffer, 0, maskStaging, 0, LBM_SOLID_MASK_BYTES);
      this.device.queue.submit([encoder.finish()]);

      await Promise.all([texStaging.mapAsync(GPUMapMode.READ), maskStaging.mapAsync(GPUMapMode.READ)]);

      const texU16 = new Uint16Array(texStaging.getMappedRange());
      const maskU32 = new Uint32Array(maskStaging.getMappedRange());

      let nanCount = 0;
      let solidCells = 0;
      let fluidCells = 0;
      let speedSum = 0;
      let maxSpeedMs = 0;
      let maxAbsCurl = 0;
      let vortexCells = 0;
      const vortexThreshold = 0.35 * (this.windSpeedMs / 18.0);

      for (let i = 0; i < LBM_CELL_COUNT; i++) {
        const isSolid = maskU32[i] !== 0;
        const base = i * 4;
        const ux = decodeFloat16(texU16[base]);
        const uy = decodeFloat16(texU16[base + 1]);
        const spd = decodeFloat16(texU16[base + 2]);
        const curl = decodeFloat16(texU16[base + 3]);

        if (
          !Number.isFinite(ux) ||
          !Number.isFinite(uy) ||
          !Number.isFinite(spd) ||
          !Number.isFinite(curl)
        ) {
          nanCount++;
          continue;
        }

        if (isSolid) {
          solidCells++;
        } else {
          fluidCells++;
          speedSum += spd;
          if (spd > maxSpeedMs) maxSpeedMs = spd;
          const absC = Math.abs(curl);
          if (absC > maxAbsCurl) maxAbsCurl = absC;
          if (absC > vortexThreshold) vortexCells++;
        }
      }

      texStaging.unmap();
      maskStaging.unmap();

      const meanSpeedMs = fluidCells > 0 ? speedSum / fluidCells : 0;
      return {
        totalSteps: this.totalSteps,
        inletSpeedMs: this.windSpeedMs,
        windDirectionDeg: this.windDirectionDeg,
        sliceHeightM: this.sliceHeightM,
        nanCount,
        solidCells,
        solidRatio: solidCells / LBM_CELL_COUNT,
        fluidCells,
        meanSpeedMs,
        maxSpeedMs,
        venturiRatio: this.windSpeedMs > 0 ? maxSpeedMs / this.windSpeedMs : 0,
        maxAbsCurl,
        vortexCells,
      };
    } finally {
      texStaging.destroy();
      maskStaging.destroy();
    }
  }

  /**
   * Inspect a rectangular world-coordinate region (ENU meters in [-1024, +1024]) for
   * quantitative verification of skyscraper wake response & obstacle insertion.
   */
  public async inspectRegionAsync(
    minWorldX: number,
    maxWorldX: number,
    minWorldZ: number,
    maxWorldZ: number,
  ): Promise<LbmRegionSample> {
    const toCell = (w: number) =>
      Math.max(0, Math.min(LBM_GRID_SIZE - 1, Math.floor((w + 1024.0) / LBM_CELL_SIZE)));
    const x0 = Math.min(toCell(minWorldX), toCell(maxWorldX));
    const x1 = Math.max(toCell(minWorldX), toCell(maxWorldX));
    const z0 = Math.min(toCell(minWorldZ), toCell(maxWorldZ));
    const z1 = Math.max(toCell(minWorldZ), toCell(maxWorldZ));

    const bytesPerRow = LBM_GRID_SIZE * 8;
    const texBytes = bytesPerRow * LBM_GRID_SIZE;
    const texStaging = this.device.createBuffer({
      label: 'shibuya-lbm-region-wind-staging',
      size: texBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const maskStaging = this.device.createBuffer({
      label: 'shibuya-lbm-region-mask-staging',
      size: LBM_SOLID_MASK_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'shibuya-lbm-region-copy' });
      encoder.copyTextureToBuffer(
        { texture: this.windFieldTex },
        { buffer: texStaging, bytesPerRow, rowsPerImage: LBM_GRID_SIZE },
        [LBM_GRID_SIZE, LBM_GRID_SIZE, 1],
      );
      encoder.copyBufferToBuffer(this.solidMaskBuffer, 0, maskStaging, 0, LBM_SOLID_MASK_BYTES);
      this.device.queue.submit([encoder.finish()]);

      await Promise.all([texStaging.mapAsync(GPUMapMode.READ), maskStaging.mapAsync(GPUMapMode.READ)]);
      const texU16 = new Uint16Array(texStaging.getMappedRange());
      const maskU32 = new Uint32Array(maskStaging.getMappedRange());

      let solidCells = 0;
      let fluidCells = 0;
      let speedSum = 0;
      let minSpeedMs = Infinity;
      let maxSpeedMs = 0;
      let curlSum = 0;
      let maxAbsCurl = 0;

      for (let iz = z0; iz <= z1; iz++) {
        for (let ix = x0; ix <= x1; ix++) {
          const i = iz * LBM_GRID_SIZE + ix;
          if (maskU32[i] !== 0) {
            solidCells++;
            continue;
          }
          const base = i * 4;
          const spd = decodeFloat16(texU16[base + 2]);
          const absCurl = Math.abs(decodeFloat16(texU16[base + 3]));
          fluidCells++;
          speedSum += spd;
          curlSum += absCurl;
          if (spd < minSpeedMs) minSpeedMs = spd;
          if (spd > maxSpeedMs) maxSpeedMs = spd;
          if (absCurl > maxAbsCurl) maxAbsCurl = absCurl;
        }
      }

      texStaging.unmap();
      maskStaging.unmap();

      return {
        solidCells,
        fluidCells,
        meanSpeedMs: fluidCells > 0 ? speedSum / fluidCells : 0,
        minSpeedMs: fluidCells > 0 ? minSpeedMs : 0,
        maxSpeedMs,
        meanAbsCurl: fluidCells > 0 ? curlSum / fluidCells : 0,
        maxAbsCurl,
      };
    } finally {
      texStaging.destroy();
      maskStaging.destroy();
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.lbmDistA.destroy();
    this.lbmDistB.destroy();
    this.solidMaskBuffer.destroy();
    this.windFieldTex.destroy();
    this.uniformBuffer.destroy();
  }
}
