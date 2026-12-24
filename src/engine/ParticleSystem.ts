/**
 * Shibuya-4D WebGPU — 500k–1M Zero-Copy GPU Fluid Ribbon Particle Engine
 *
 * GPU buffer layout:
 *   - particleBuffer : count x 32 B [x, z, prevX, prevZ, speed, age, life, seed]
 *                      (100k = 3.2 MB | 500k Ultra default = 16 MB | 1,000k Extreme = 32 MB)
 *   - trailBuffer    : count x 6 x vec4<f32> [x, y, z, speed] = count x 96 B
 *                      (100k = 9.6 MB | 500k Ultra default = 48 MB | 1,000k Extreme = 96 MB)
 *   - Zero-copy shared directly between particle_advect.wgsl (RK2 Compute) and
 *     render_particles.wgsl (Instanced 6-node HDR Anti-Aliased Triangle-Strip Ribbons)
 *   - Dual-field synergy:
 *       * Wind / Coupled mode : bilinearly samples LBMSolver.windFieldView (1024^2 rgba16float)
 *                               and smoothly tracks dem + z_slice
 *       * Water SWE mode      : bilinearly samples SWESolver.getStateBuffer() (2048^2 staggered flux)
 *                               and hugs water surface dem + h + 0.16m
 *   - Measured via WebGPUContext timestamp-query slots 12..13 (particleComputeMs)
 */

import advectShaderCode from '../shaders/particle_advect.wgsl?raw';
import renderShaderCode from '../shaders/render_particles.wgsl?raw';
import {
  SHIBUYA_CONSTANTS,
  type ParticleDensityTier,
  type ParticleFieldMode,
  type ParticleSystemConfig,
} from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';
import { windDirectionToVector, type LBMSolver } from './LBMSolver';
import type { SWESolver } from './SWESolver';

const PARTICLE_STRIDE_BYTES = SHIBUYA_CONSTANTS.PARTICLE_STATE_STRIDE; // 32 B
const TRAIL_NODES = SHIBUYA_CONSTANTS.PARTICLE_TRAIL_NODES; // 6
const TRAIL_NODE_BYTES = SHIBUYA_CONSTANTS.PARTICLE_TRAIL_NODE_BYTES; // 16 B
const TRAIL_STRIDE_BYTES = TRAIL_NODES * TRAIL_NODE_BYTES; // 96 B
const ADVECT_UNIFORM_BYTES = 64; // 16 x 4B
const RENDER_UNIFORM_BYTES = 32; // 8 x 4B
const WORKGROUP_SIZE = 256;

export interface ParticleStepParams {
  dtSec: number;
  fieldMode: ParticleFieldMode;
  paused: boolean;
  sliceHeightM: number;
  windSpeedMs: number;
  windDirectionDeg: number;
}

export interface ParticleHealthSnapshot {
  particleCount: number;
  sampledCount: number;
  fieldMode: ParticleFieldMode;
  nanCount: number;
  activeCount: number;
  meanSpeedMs: number;
  maxSpeedMs: number;
  meanRibbonLenM: number;
  maxRibbonLenM: number;
  meanElevationM: number;
  vramBytes: number;
}

export class ParticleSystem {
  private readonly device: GPUDevice;
  private readonly assets: GpuShibuyaAssets;
  private readonly swe: SWESolver;
  private readonly lbm: LBMSolver;
  private readonly sceneUniformBuffer: GPUBuffer;

  private readonly advectUniformBuffer: GPUBuffer;
  private readonly advectUniformRaw = new ArrayBuffer(ADVECT_UNIFORM_BYTES);
  private readonly advectUniformU32 = new Uint32Array(this.advectUniformRaw);
  private readonly advectUniformF32 = new Float32Array(this.advectUniformRaw);

  private readonly renderUniformBuffer: GPUBuffer;
  private readonly renderUniformRaw = new ArrayBuffer(RENDER_UNIFORM_BYTES);
  private readonly renderUniformU32 = new Uint32Array(this.renderUniformRaw);
  private readonly renderUniformF32 = new Float32Array(this.renderUniformRaw);

  private readonly advectBgl: GPUBindGroupLayout;
  private readonly advectPipeline: GPUComputePipeline;

  private readonly renderBgl: GPUBindGroupLayout;
  private readonly renderPipelineMsaa: GPURenderPipeline;
  private readonly renderPipelineSingle: GPURenderPipeline;

  // Dynamic density-tiered GPU buffers (cleanly destroyed & reallocated on tier change)
  private particleBuffer!: GPUBuffer;
  private trailBuffer!: GPUBuffer;
  private advectBindGroup!: GPUBindGroup;
  private renderBindGroup!: GPUBindGroup;

  private enabled = true;
  private particleCount: ParticleDensityTier = SHIBUYA_CONSTANTS.PARTICLE_DEFAULT_COUNT; // 500,000 Ultra default
  private currentFieldMode: ParticleFieldMode = 'wind';
  private forceInit = true;
  private frameIndex = 1;
  private prevSliceHeightM: number;
  private lastRefSpeedMs = 18.0;
  private destroyed = false;

  constructor(
    device: GPUDevice,
    hdrFormat: GPUTextureFormat,
    depthFormat: GPUTextureFormat,
    sceneUniformBuffer: GPUBuffer,
    assets: GpuShibuyaAssets,
    swe: SWESolver,
    lbm: LBMSolver,
    initialParticleCount: ParticleDensityTier = SHIBUYA_CONSTANTS.PARTICLE_DEFAULT_COUNT,
  ) {
    this.device = device;
    this.assets = assets;
    this.swe = swe;
    this.lbm = lbm;
    this.sceneUniformBuffer = sceneUniformBuffer;
    this.particleCount = initialParticleCount;
    this.prevSliceHeightM = lbm.getConfig().sliceHeightM;

    // 1. Uniform Buffers
    this.advectUniformBuffer = device.createBuffer({
      label: 'shibuya-particle-advect-uniforms',
      size: ADVECT_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.renderUniformBuffer = device.createBuffer({
      label: 'shibuya-particle-render-uniforms',
      size: RENDER_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2. Compute Pipeline (RK2 Advection + 6-Node Ribbon Trail Ring)
    const advectModule = device.createShaderModule({
      label: 'particle_advect.wgsl',
      code: advectShaderCode,
    });

    this.advectBgl = device.createBindGroupLayout({
      label: 'shibuya-particle-advect-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.advectPipeline = device.createComputePipeline({
      label: 'shibuya-particle-advect-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.advectBgl] }),
      compute: { module: advectModule, entryPoint: 'main' },
    });

    // 3. HDR Anti-Aliased Ribbon Render Pipelines (4x MSAA Ultra & 1x Balanced)
    const renderModule = device.createShaderModule({
      label: 'render_particles.wgsl',
      code: renderShaderCode,
    });

    this.renderBgl = device.createBindGroupLayout({
      label: 'shibuya-particle-render-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    const renderLayout = device.createPipelineLayout({ bindGroupLayouts: [this.renderBgl] });

    const makeRenderPipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-particle-ribbon-hdr-pipeline-${sampleCount}x`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main',
          targets: [
            {
              format: hdrFormat,
              blend: {
                color: {
                  srcFactor: 'src-alpha',
                  dstFactor: 'one-minus-src-alpha',
                  operation: 'add',
                },
                alpha: {
                  srcFactor: 'one',
                  dstFactor: 'one-minus-src-alpha',
                  operation: 'add',
                },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-strip', cullMode: 'none' },
        depthStencil: {
          format: depthFormat,
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
        multisample: { count: sampleCount },
      });

    this.renderPipelineMsaa = makeRenderPipeline(4);
    this.renderPipelineSingle = makeRenderPipeline(1);

    // 4. Allocate initial 500,000 Ultra particle + 6-node trail buffers (16 MB + 48 MB = 64 MB)
    this.allocateBuffersForCount(this.particleCount);
  }

  private allocateBuffersForCount(count: ParticleDensityTier): void {
    // Explicitly release previous GPU buffers to guarantee 0 VRAM leaks across tier switches
    this.particleBuffer?.destroy();
    this.trailBuffer?.destroy();

    const stateBytes = count * PARTICLE_STRIDE_BYTES;
    const trailBytes = count * TRAIL_STRIDE_BYTES;

    this.particleBuffer = this.device.createBuffer({
      label: `shibuya-particle-state-${count}`,
      size: stateBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.trailBuffer = this.device.createBuffer({
      label: `shibuya-particle-trails-6n-${count}`,
      size: trailBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.advectBindGroup = this.device.createBindGroup({
      label: `shibuya-particle-advect-bg-${count}`,
      layout: this.advectBgl,
      entries: [
        { binding: 0, resource: { buffer: this.advectUniformBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 2, resource: { buffer: this.trailBuffer } },
        { binding: 3, resource: { buffer: this.assets.demBuffer } },
        { binding: 4, resource: { buffer: this.lbm.solidMaskBuffer } },
        { binding: 5, resource: this.lbm.windFieldView },
        { binding: 6, resource: this.lbm.windSampler },
        { binding: 7, resource: { buffer: this.swe.getStateBuffer() } },
        { binding: 8, resource: { buffer: this.assets.bldgMaskBuffer } },
        { binding: 9, resource: { buffer: this.swe.getEditLayerBuffer() } },
      ],
    });

    this.renderBindGroup = this.device.createBindGroup({
      label: `shibuya-particle-render-bg-${count}`,
      layout: this.renderBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.renderUniformBuffer } },
        { binding: 2, resource: { buffer: this.particleBuffer } },
        { binding: 3, resource: { buffer: this.trailBuffer } },
      ],
    });

    this.forceInit = true;
  }

  public getVramBytes(): number {
    return (
      this.particleCount * (PARTICLE_STRIDE_BYTES + TRAIL_STRIDE_BYTES) +
      ADVECT_UNIFORM_BYTES +
      RENDER_UNIFORM_BYTES
    );
  }

  public getConfig(): ParticleSystemConfig {
    return {
      enabled: this.enabled,
      count: this.particleCount,
      fieldMode: this.currentFieldMode,
      trailNodes: TRAIL_NODES,
      vramBytes: this.getVramBytes(),
    };
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    if (enabled) {
      this.forceInit = true;
    }
  }

  public toggleEnabled(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  public getParticleCount(): ParticleDensityTier {
    return this.particleCount;
  }

  public setParticleCount(count: ParticleDensityTier): void {
    if (this.destroyed || this.particleCount === count) return;
    this.particleCount = count;
    this.allocateBuffersForCount(count);
  }

  public requestRespawn(): void {
    this.forceInit = true;
  }

  /**
   * Encode RK2 advection & 6-node ribbon trail ring update compute pass
   * measured by WebGPU timestamp-query slots 12..13.
   */
  public encodeAdvect(
    encoder: GPUCommandEncoder,
    step: ParticleStepParams,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): boolean {
    if (this.destroyed || !this.enabled) return false;

    if (step.fieldMode !== this.currentFieldMode) {
      this.currentFieldMode = step.fieldMode;
      this.forceInit = true;
      this.prevSliceHeightM = step.sliceHeightM;
    }

    const dtClamped = Math.max(0.004, Math.min(0.033, step.dtSec));
    const deltaSlice = this.forceInit ? 0.0 : step.sliceHeightM - this.prevSliceHeightM;
    this.prevSliceHeightM = step.sliceHeightM;

    const [dirX, dirZ] = windDirectionToVector(step.windDirectionDeg);
    const isWind = step.fieldMode === 'wind';
    const refSpeedMs = isWind ? Math.max(step.windSpeedMs, 1.0) : 1.8;
    const advectScale = isWind ? 2.15 : 6.0;
    this.lastRefSpeedMs = refSpeedMs;

    const u32 = this.advectUniformU32;
    const f32 = this.advectUniformF32;

    u32[0] = this.particleCount;
    u32[1] = isWind ? 0 : 1;
    u32[2] = this.lbm.lbmSize;
    u32[3] = this.assets.dataset.manifest.gridSize;

    f32[4] = this.assets.dataset.manifest.worldSize;
    f32[5] = dtClamped;
    f32[6] = step.sliceHeightM;
    f32[7] = deltaSlice;

    f32[8] = dirX;
    f32[9] = dirZ;
    f32[10] = refSpeedMs;
    f32[11] = advectScale;

    u32[12] = this.frameIndex >>> 0;
    u32[13] = this.forceInit ? 1 : 0;
    f32[14] = step.paused ? 1.0 : 0.0;
    f32[15] = 0.0;

    this.device.queue.writeBuffer(this.advectUniformBuffer, 0, this.advectUniformRaw);

    const pass = encoder.beginComputePass({
      label: 'shibuya-particle-advect-pass',
      timestampWrites,
    });
    pass.setPipeline(this.advectPipeline);
    pass.setBindGroup(0, this.advectBindGroup);
    pass.dispatchWorkgroups(Math.ceil(this.particleCount / WORKGROUP_SIZE), 1, 1);
    pass.end();

    this.forceInit = false;
    this.frameIndex = (this.frameIndex + 1) >>> 0;
    return true;
  }

  /**
   * Update render uniforms prior to the main HDR render pass.
   */
  public writeRenderUniforms(viewportHeightPx: number, coupledMode: boolean): void {
    if (this.destroyed || !this.enabled) return;

    const isWind = this.currentFieldMode === 'wind';

    // Density-compensated ribbon width & opacity so 100k stays vivid, 500k is lush cinema silk,
    // and 1,000k stays crystal crisp without whiteout over-saturation.
    let baseHalfWidthM: number;
    let opacityScale: number;
    if (isWind) {
      if (this.particleCount <= 100000) {
        baseHalfWidthM = 0.62;
        opacityScale = 0.88;
      } else if (this.particleCount <= 500000) {
        baseHalfWidthM = 0.44;
        opacityScale = 0.68;
      } else {
        baseHalfWidthM = 0.34;
        opacityScale = 0.50;
      }
      if (coupledMode) {
        // Keep optical flood water beneath wind ribbons super legible in typhoon+flood coupled mode
        opacityScale *= 0.90;
      }
    } else {
      // Water streamline filaments: sleek & refined atop optical Beer-Lambert water
      if (this.particleCount <= 100000) {
        baseHalfWidthM = 0.34;
        opacityScale = 0.78;
      } else if (this.particleCount <= 500000) {
        baseHalfWidthM = 0.24;
        opacityScale = 0.60;
      } else {
        baseHalfWidthM = 0.19;
        opacityScale = 0.46;
      }
    }

    this.renderUniformU32[0] = isWind ? 0 : 1;
    this.renderUniformU32[1] = this.particleCount;
    this.renderUniformU32[2] = 0;
    this.renderUniformU32[3] = 0;

    this.renderUniformF32[4] = this.lastRefSpeedMs;
    this.renderUniformF32[5] = baseHalfWidthM;
    this.renderUniformF32[6] = opacityScale;
    this.renderUniformF32[7] = Math.max(360, viewportHeightPx);

    this.device.queue.writeBuffer(this.renderUniformBuffer, 0, this.renderUniformRaw);
  }

  /**
   * Encode zero-copy instanced 6-node HDR ribbon draw call inside the main HDR render pass.
   */
  public encodeRender(pass: GPURenderPassEncoder, sampleCount: 1 | 4): void {
    if (this.destroyed || !this.enabled) return;
    pass.setPipeline(sampleCount === 4 ? this.renderPipelineMsaa : this.renderPipelineSingle);
    pass.setBindGroup(0, this.renderBindGroup);
    // 6 nodes x 2 sides = 12 triangle-strip vertices per ribbon instance
    pass.draw(TRAIL_NODES * 2, this.particleCount);
  }

  /**
   * On-demand diagnostic GPU->CPU health inspection (ONLY for automated verification).
   * Inspects a representative slice of particleBuffer + trailBuffer to verify 0 NaN,
   * ribbon formation, velocity range, and altitude adherence.
   */
  public async inspectHealthAsync(sampleCount = 65536): Promise<ParticleHealthSnapshot> {
    const n = Math.min(this.particleCount, Math.max(1024, sampleCount));
    const stateBytes = n * PARTICLE_STRIDE_BYTES;
    const trailBytes = n * TRAIL_STRIDE_BYTES;

    const stateStaging = this.device.createBuffer({
      label: 'shibuya-particle-health-state-staging',
      size: stateBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const trailStaging = this.device.createBuffer({
      label: 'shibuya-particle-health-trail-staging',
      size: trailBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const encoder = this.device.createCommandEncoder({ label: 'shibuya-particle-health-copy' });
      encoder.copyBufferToBuffer(this.particleBuffer, 0, stateStaging, 0, stateBytes);
      encoder.copyBufferToBuffer(this.trailBuffer, 0, trailStaging, 0, trailBytes);
      this.device.queue.submit([encoder.finish()]);

      await Promise.all([
        stateStaging.mapAsync(GPUMapMode.READ),
        trailStaging.mapAsync(GPUMapMode.READ),
      ]);

      const st = new Float32Array(stateStaging.getMappedRange());
      const tr = new Float32Array(trailStaging.getMappedRange());

      let nanCount = 0;
      let activeCount = 0;
      let speedSum = 0;
      let maxSpeedMs = 0;
      let lenSum = 0;
      let maxRibbonLenM = 0;
      let elevSum = 0;

      for (let i = 0; i < n; i++) {
        const sOff = i * 8;
        const x = st[sOff];
        const z = st[sOff + 1];
        const spd = st[sOff + 4];
        const age = st[sOff + 5];
        const life = st[sOff + 6];

        const tHead = i * 24; // 6 nodes x 4 floats
        const tTail = tHead + (TRAIL_NODES - 1) * 4;
        const hx = tr[tHead];
        const hy = tr[tHead + 1];
        const hz = tr[tHead + 2];
        const tx = tr[tTail];
        const ty = tr[tTail + 1];
        const tz = tr[tTail + 2];

        if (
          !Number.isFinite(x) ||
          !Number.isFinite(z) ||
          !Number.isFinite(spd) ||
          !Number.isFinite(age) ||
          !Number.isFinite(life) ||
          !Number.isFinite(hx) ||
          !Number.isFinite(hy) ||
          !Number.isFinite(hz) ||
          !Number.isFinite(tx) ||
          !Number.isFinite(ty) ||
          !Number.isFinite(tz)
        ) {
          nanCount++;
          continue;
        }

        if (spd > 0.02 && hy > -100) {
          activeCount++;
          speedSum += spd;
          if (spd > maxSpeedMs) maxSpeedMs = spd;
          elevSum += hy;

          const ribbonLen = Math.hypot(hx - tx, hy - ty, hz - tz);
          lenSum += ribbonLen;
          if (ribbonLen > maxRibbonLenM) maxRibbonLenM = ribbonLen;
        }
      }

      stateStaging.unmap();
      trailStaging.unmap();

      return {
        particleCount: this.particleCount,
        sampledCount: n,
        fieldMode: this.currentFieldMode,
        nanCount,
        activeCount,
        meanSpeedMs: activeCount > 0 ? speedSum / activeCount : 0,
        maxSpeedMs,
        meanRibbonLenM: activeCount > 0 ? lenSum / activeCount : 0,
        maxRibbonLenM,
        meanElevationM: activeCount > 0 ? elevSum / activeCount : 0,
        vramBytes: this.getVramBytes(),
      };
    } finally {
      stateStaging.destroy();
      trailStaging.destroy();
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.particleBuffer?.destroy();
    this.trailBuffer?.destroy();
    this.advectUniformBuffer.destroy();
    this.renderUniformBuffer.destroy();
  }
}
