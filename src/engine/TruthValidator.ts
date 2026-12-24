/**
 * Shibuya-4D WebGPU — PLATEAU Official Hazard Truth Scientific Validator & Curtain Manager
 *
 * GPU buffers and data flow:
 *   - Compares 2048^2 SWE max_h (sweState.w) against official PLATEAU 13113 hazard_truth.f32
 *   - Writes directly into StatsReducer's 64-byte statsOut[12..15] (tp, fp, fn, sqErr_sum)
 *   - Performs zero-stall double-buffered async readback of exact CSI (IoU), POD, FAR, RMSE & Bias
 *   - Manages spatial agreement error heatmap toggle (Green=Hit/TP, Red=Miss/FN, Orange=Over/FP)
 *   - Manages 3D Split-Screen Curtain state (Mode A: Baseline vs What-If; Mode B: SWE vs PLATEAU Truth)
 */

import truthCompareCode from '../shaders/truth_compare.wgsl?raw';
import type { CurtainMode, CurtainState, TruthValidationMetrics } from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';
import type { StatsReducer } from './StatsReducer';
import type { SWESolver } from './SWESolver';

const TRUTH_UNIFORM_BYTES = 32; // 8 x 4B
const PARTIAL_BYTES = 32; // 8 x 4B
const TRUTH_OUT_BYTES = 32; // 8 x 4B
const WORKGROUP_SIZE = 16;

export const EMPTY_TRUTH_METRICS: TruthValidationMetrics = {
  hasTruthData: false,
  thresholdM: 0.05,
  tp: 0,
  fp: 0,
  fn: 0,
  tn: 0,
  csi: 0,
  pod: 0,
  far: 0,
  rmseM: 0,
  biasM: 0,
  simWetAreaM2: 0,
  truthWetAreaM2: 0,
};

export class TruthValidator {
  private readonly device: GPUDevice;
  private readonly assets: GpuShibuyaAssets;
  private readonly gridSize: number;
  private readonly cellAreaM2: number;
  private readonly dispatchGroups: number;
  private readonly numWorkgroups: number;

  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformRaw = new ArrayBuffer(TRUTH_UNIFORM_BYTES);
  private readonly uniformU32 = new Uint32Array(this.uniformRaw);
  private readonly uniformF32 = new Float32Array(this.uniformRaw);

  private readonly partialsBuffer: GPUBuffer;
  private readonly truthOutBuffer: GPUBuffer;
  private readonly stagingBuffers: [GPUBuffer, GPUBuffer];
  private readonly stagingInFlight: [boolean, boolean] = [false, false];
  private writeSlot = 0;

  private readonly reducePipeline: GPUComputePipeline;
  private readonly finalizePipeline: GPUComputePipeline;
  private readonly group0Bg: GPUBindGroup;
  private readonly group1Bg: GPUBindGroup;

  // Interactive validation & curtain controls
  private validationEnabled = false;
  private heatmapEnabled = false;
  private wetThresholdM = 0.05;
  private curtainState: CurtainState = { mode: 'off', splitX: 0.5 };
  private latestMetrics: TruthValidationMetrics;

  private readonly onMetricsUpdate?: (m: TruthValidationMetrics) => void;
  private destroyed = false;

  constructor(
    device: GPUDevice,
    assets: GpuShibuyaAssets,
    swe: SWESolver,
    stats: StatsReducer,
    onMetricsUpdate?: (m: TruthValidationMetrics) => void,
  ) {
    this.device = device;
    this.assets = assets;
    this.onMetricsUpdate = onMetricsUpdate;

    const { gridSize, cellSize } = assets.dataset.manifest;
    this.gridSize = gridSize;
    this.cellAreaM2 = cellSize * cellSize;
    this.dispatchGroups = Math.ceil(gridSize / WORKGROUP_SIZE);
    this.numWorkgroups = this.dispatchGroups * this.dispatchGroups;

    this.latestMetrics = {
      ...EMPTY_TRUTH_METRICS,
      hasTruthData: assets.hasHazardTruth,
      thresholdM: this.wetThresholdM,
    };

    // 1. Allocate GPU buffers
    this.uniformBuffer = device.createBuffer({
      label: 'shibuya-truth-uniforms',
      size: TRUTH_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.partialsBuffer = device.createBuffer({
      label: 'shibuya-truth-partials',
      size: this.numWorkgroups * PARTIAL_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.truthOutBuffer = device.createBuffer({
      label: 'shibuya-truth-out-32B',
      size: TRUTH_OUT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.stagingBuffers = [
      device.createBuffer({
        label: 'shibuya-truth-staging-0',
        size: TRUTH_OUT_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'shibuya-truth-staging-1',
        size: TRUTH_OUT_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    ];

    // 2. Compile WGSL module & pipelines
    const module = device.createShaderModule({
      label: 'truth_compare.wgsl',
      code: truthCompareCode,
    });

    const bgl0 = device.createBindGroupLayout({
      label: 'shibuya-truth-bgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    const bgl1 = device.createBindGroupLayout({
      label: 'shibuya-truth-bgl1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });

    this.reducePipeline = device.createComputePipeline({
      label: 'shibuya-truth-reduce-pipeline',
      layout,
      compute: { module, entryPoint: 'reduce_truth' },
    });

    this.finalizePipeline = device.createComputePipeline({
      label: 'shibuya-truth-finalize-pipeline',
      layout,
      compute: { module, entryPoint: 'finalize_truth' },
    });

    this.group0Bg = device.createBindGroup({
      label: 'shibuya-truth-bg0',
      layout: bgl0,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: swe.getStateBuffer() } },
        { binding: 2, resource: { buffer: assets.hazardTruthBuffer } },
        { binding: 3, resource: { buffer: assets.bldgMaskBuffer } },
        { binding: 4, resource: { buffer: swe.getEditLayerBuffer() } },
      ],
    });

    this.group1Bg = device.createBindGroup({
      label: 'shibuya-truth-bg1',
      layout: bgl1,
      entries: [
        { binding: 0, resource: { buffer: this.partialsBuffer } },
        { binding: 1, resource: { buffer: stats.statsOutBuffer } },
        { binding: 2, resource: { buffer: this.truthOutBuffer } },
      ],
    });
  }

  public getVramBytes(): number {
    return (
      this.numWorkgroups * PARTIAL_BYTES +
      TRUTH_OUT_BYTES * 3 +
      TRUTH_UNIFORM_BYTES
    );
  }

  public hasTruthData(): boolean {
    return this.assets.hasHazardTruth;
  }

  public isValidationEnabled(): boolean {
    return this.validationEnabled;
  }

  public setValidationEnabled(enabled: boolean): void {
    this.validationEnabled = enabled && this.assets.hasHazardTruth;
    if (!this.validationEnabled) {
      this.heatmapEnabled = false;
    }
  }

  public isHeatmapEnabled(): boolean {
    return this.heatmapEnabled && this.assets.hasHazardTruth;
  }

  public setHeatmapEnabled(enabled: boolean): void {
    const next = enabled && this.assets.hasHazardTruth;
    this.heatmapEnabled = next;
    if (next) {
      this.validationEnabled = true;
    }
  }

  public getWetThresholdM(): number {
    return this.wetThresholdM;
  }

  public setWetThresholdM(thresholdM: number): void {
    this.wetThresholdM = Math.max(0.02, Math.min(1.0, thresholdM));
  }

  public getCurtainState(): CurtainState {
    return { ...this.curtainState };
  }

  public setCurtainMode(mode: CurtainMode): void {
    if (mode === 'swe_vs_truth' && !this.assets.hasHazardTruth) {
      return;
    }
    this.curtainState = { ...this.curtainState, mode };
    if (mode === 'swe_vs_truth') {
      this.validationEnabled = true;
    }
  }

  public setCurtainSplitX(splitX: number): void {
    const clamped = Math.max(0.05, Math.min(0.95, splitX));
    this.curtainState = { ...this.curtainState, splitX: clamped };
  }

  public getLatestMetrics(): TruthValidationMetrics {
    return this.latestMetrics;
  }

  /**
   * Encode GPU per-pixel truth comparison & reduction into the frame encoder.
   * Called in lockstep with StatsReducer (right after finalize_stats and BEFORE
   * statsOutBuffer is copied to statsStaging so statsOut[12..15] stay populated!).
   * Returns staging slot index >= 0 if an async readback was scheduled.
   */
  public encodeComparePass(encoder: GPUCommandEncoder): number {
    if (this.destroyed || !this.assets.hasHazardTruth) return -1;

    this.uniformU32[0] = this.gridSize;
    this.uniformU32[1] = this.numWorkgroups;
    this.uniformU32[2] = 1; // compare sweState.w (max_h)
    this.uniformU32[3] = 0;
    this.uniformF32[4] = this.wetThresholdM;
    this.uniformF32[5] = 0;
    this.uniformF32[6] = 0;
    this.uniformF32[7] = 0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformRaw);

    const pass = encoder.beginComputePass({ label: 'shibuya-truth-compare-pass' });
    pass.setPipeline(this.reducePipeline);
    pass.setBindGroup(0, this.group0Bg);
    pass.setBindGroup(1, this.group1Bg);
    pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);

    pass.setPipeline(this.finalizePipeline);
    pass.setBindGroup(0, this.group0Bg);
    pass.setBindGroup(1, this.group1Bg);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();

    const slot = this.writeSlot;
    if (!this.stagingInFlight[slot]) {
      encoder.copyBufferToBuffer(this.truthOutBuffer, 0, this.stagingBuffers[slot], 0, TRUTH_OUT_BYTES);
      this.writeSlot = 1 - slot;
      return slot;
    }
    return -1;
  }

  /**
   * Non-blocking mapAsync readback of exact 32-byte TruthValidationMetrics.
   */
  public pollAsyncReadback(slot: number): void {
    if (this.destroyed || slot < 0) return;
    this.stagingInFlight[slot] = true;
    const buf = this.stagingBuffers[slot];
    const thresholdSnapshot = this.wetThresholdM;

    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed) return;
        const copy = buf.getMappedRange().slice(0);
        buf.unmap();

        const u32 = new Uint32Array(copy);
        const f32 = new Float32Array(copy);

        const tp = u32[0] ?? 0;
        const fp = u32[1] ?? 0;
        const fn = u32[2] ?? 0;
        const tn = u32[3] ?? 0;
        const sqErrSum = Number.isFinite(f32[4]) ? Math.max(0, f32[4]) : 0;
        const biasSum = Number.isFinite(f32[5]) ? f32[5] : 0;
        const simWet = u32[6] ?? 0;
        const truthWet = u32[7] ?? 0;

        const unionDenom = tp + fp + fn;
        const podDenom = tp + fn;
        const farDenom = tp + fp;

        const csi = unionDenom > 0 ? tp / unionDenom : 0;
        const pod = podDenom > 0 ? tp / podDenom : 0;
        const far = farDenom > 0 ? fp / farDenom : 0;
        const rmseM = unionDenom > 0 ? Math.sqrt(sqErrSum / unionDenom) : 0;
        const biasM = unionDenom > 0 ? biasSum / unionDenom : 0;

        const metrics: TruthValidationMetrics = {
          hasTruthData: this.assets.hasHazardTruth,
          thresholdM: thresholdSnapshot,
          tp,
          fp,
          fn,
          tn,
          csi,
          pod,
          far,
          rmseM,
          biasM,
          simWetAreaM2: simWet * this.cellAreaM2,
          truthWetAreaM2: truthWet * this.cellAreaM2,
        };
        this.latestMetrics = metrics;
        this.onMetricsUpdate?.(metrics);
      })
      .catch(() => {
        try {
          if (buf.mapState === 'mapped') buf.unmap();
        } catch {
          // Ignore teardown race
        }
      })
      .finally(() => {
        this.stagingInFlight[slot] = false;
      });
  }

  public resetMetrics(): void {
    this.latestMetrics = {
      ...EMPTY_TRUTH_METRICS,
      hasTruthData: this.assets.hasHazardTruth,
      thresholdM: this.wetThresholdM,
    };
    this.onMetricsUpdate?.(this.latestMetrics);
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.uniformBuffer.destroy();
    this.partialsBuffer.destroy();
    this.truthOutBuffer.destroy();
    this.stagingBuffers[0].destroy();
    this.stagingBuffers[1].destroy();
  }
}
