/**
 * Shibuya-4D WebGPU — GPU Parallel Tree Reducer, Building Flood Alerting,
 * Baseline A/B Snapshot Manager & 20 Hz Hydrological Profile Sampler
 *
 * GPU buffers and data flow:
 *   - statsOut: 64 bytes (16 x u32), double-buffered async mapAsync readback every 10 frames
 *   - bldgFloodFlags: (buildingCount + 1) u32 (mm), updated on GPU for 3D pulsing highlight
 *   - baselineDepth: gridSize^2 f32 (4 MB @ 1024^2, 16 MB @ 2048^2)
 *   - 26 Shibuya POI street-front flood depth & speed readback (416 bytes)
 *   - 128-point dynamic hydrological longitudinal profile readback (2048 bytes @ 20 Hz)
 */

import reduceStatsCode from '../shaders/reduce_stats.wgsl?raw';
import {
  SHIBUYA_CONSTANTS,
  computeGridByteSizes,
  decodeStatsOut,
  type BaselineSnapshot,
  type PoiFloodStatus,
  type ProfileLineData,
  type ProfileSamplePoint,
  type ProfileSegment,
  type RainPresetId,
  type SimStats,
} from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';
import type { SWESolver } from './SWESolver';

const STATS_UNIFORM_BYTES = 64;
const WORKGROUP_SIZE = 16;
const PARTIAL_STAT_BYTES = 32; // 8 x 4B
const PROFILE_SAMPLES = 128;
const PROFILE_OUT_BYTES = PROFILE_SAMPLES * 16; // 2048 B
const STATS_CADENCE_FRAMES = 10;
const PROFILE_CADENCE_MS = 50; // 20 Hz

export const EMPTY_SIM_STATS: SimStats = {
  areaLv1M2: 0,
  areaLv2M2: 0,
  areaLv3M2: 0,
  areaLv4M2: 0,
  totalFloodAreaM2: 0,
  maxDepthM: 0,
  totalVolumeM3: 0,
  totalRainM3: 0,
  totalDrainM3: 0,
  floodedBuildingCount: 0,
  maxVelocityMs: 0,
  cfl: 0,
  massErrorPercent: 0,
  tp: 0,
  fp: 0,
  fn: 0,
  csi: 0,
  pod: 0,
  rmseM: 0,
};

function classifyPoiRisk(depthM: number): 0 | 1 | 2 | 3 | 4 {
  if (depthM >= 1.0) return 4;
  if (depthM >= 0.5) return 3;
  if (depthM >= 0.2) return 2;
  if (depthM >= 0.05) return 1;
  return 0;
}

export class StatsReducer {
  private readonly device: GPUDevice;
  private readonly assets: GpuShibuyaAssets;
  private readonly swe: SWESolver;

  public readonly gridSize: number;
  public readonly worldSize: number;
  public readonly cellSize: number;
  private readonly dispatchGroups: number;
  private readonly numWorkgroups: number;
  private readonly poiCount: number;

  // GPU buffers
  public readonly statsOutBuffer: GPUBuffer; // 64 bytes (16 x u32)
  public readonly baselineDepthBuffer: GPUBuffer; // gridSize^2 x f32 (4 MB @ 1024^2, 16 MB @ 2048^2)
  private readonly partialStatsBuffer: GPUBuffer;
  private readonly poiCoordsBuffer: GPUBuffer;
  private readonly poiOutBuffer: GPUBuffer;
  private readonly profileOutBuffer: GPUBuffer;

  // Double-buffered zero-stall async staging buffers
  private readonly statsStaging: [GPUBuffer, GPUBuffer];
  private readonly poiStaging: [GPUBuffer, GPUBuffer];
  private readonly statsStagingInFlight: [boolean, boolean] = [false, false];
  private statsWriteSlot = 0;

  private readonly profileStaging: [GPUBuffer, GPUBuffer];
  private readonly profileStagingInFlight: [boolean, boolean] = [false, false];
  private profileWriteSlot = 0;

  // Uniforms
  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformRaw = new ArrayBuffer(STATS_UNIFORM_BYTES);
  private readonly uniformU32 = new Uint32Array(this.uniformRaw);
  private readonly uniformF32 = new Float32Array(this.uniformRaw);

  // Compute pipelines & bind groups
  private readonly sharedBindGroup: GPUBindGroup;
  private readonly reduceGridPipeline: GPUComputePipeline;
  private readonly finalizeStatsPipeline: GPUComputePipeline;
  private readonly statsOutBindGroup: GPUBindGroup;

  private readonly samplePoisPipeline: GPUComputePipeline;
  private readonly poisOutBindGroup: GPUBindGroup;

  private readonly sampleProfilePipeline: GPUComputePipeline;
  private readonly profileOutBindGroup: GPUBindGroup;

  private readonly captureBaselinePipeline: GPUComputePipeline;
  private readonly baselineOutBindGroup: GPUBindGroup;

  // Live decoded CPU snapshots
  private latestStats: SimStats = { ...EMPTY_SIM_STATS };
  private latestPoiStatuses: PoiFloodStatus[] = [];
  private baselineSnapshot: BaselineSnapshot | null = null;
  private latestProfileData: ProfileLineData | null = null;

  private frameCounter = 0;
  private lastProfileDispatchMs = 0;
  private forceStatsNextFrame = true;
  private destroyed = false;

  // Callbacks
  private readonly onStatsUpdate?: (stats: SimStats, pois: PoiFloodStatus[]) => void;
  private readonly onProfileUpdate?: (profile: ProfileLineData | null) => void;

  constructor(
    device: GPUDevice,
    assets: GpuShibuyaAssets,
    swe: SWESolver,
    callbacks: {
      onStatsUpdate?: (stats: SimStats, pois: PoiFloodStatus[]) => void;
      onProfileUpdate?: (profile: ProfileLineData | null) => void;
    } = {},
  ) {
    this.device = device;
    this.assets = assets;
    this.swe = swe;
    this.onStatsUpdate = callbacks.onStatsUpdate;
    this.onProfileUpdate = callbacks.onProfileUpdate;

    const { gridSize, worldSize, cellSize } = assets.dataset.manifest;
    const sizes = computeGridByteSizes(gridSize);
    this.gridSize = gridSize;
    this.worldSize = worldSize;
    this.cellSize = cellSize;
    this.dispatchGroups = Math.ceil(gridSize / WORKGROUP_SIZE);
    this.numWorkgroups = this.dispatchGroups * this.dispatchGroups;

    const pois = assets.dataset.pois;
    this.poiCount = pois.length;
    this.latestPoiStatuses = pois.map((poi) => ({
      poi,
      depthM: 0,
      maxDepthM: 0,
      speedMs: 0,
      riskLevel: 0,
    }));

    // 1. Allocate GPU Buffers
    this.uniformBuffer = device.createBuffer({
      label: 'shibuya-stats-uniforms',
      size: STATS_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.partialStatsBuffer = device.createBuffer({
      label: 'shibuya-stats-partials',
      size: this.numWorkgroups * PARTIAL_STAT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.statsOutBuffer = device.createBuffer({
      label: 'shibuya-stats-out-64B',
      size: SHIBUYA_CONSTANTS.STATS_OUT_BYTE_LENGTH, // 64 B
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.baselineDepthBuffer = device.createBuffer({
      label: 'shibuya-baseline-depth',
      size: sizes.baselineDepthBytes, // 4 MB @ 1024^2, 16 MB @ 2048^2
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    const poiCoordsData = new Float32Array(Math.max(1, this.poiCount) * 2);
    for (let i = 0; i < this.poiCount; i++) {
      poiCoordsData[i * 2] = pois[i].x;
      poiCoordsData[i * 2 + 1] = pois[i].z;
    }
    this.poiCoordsBuffer = device.createBuffer({
      label: 'shibuya-poi-coords',
      size: poiCoordsData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.poiCoordsBuffer, 0, poiCoordsData);

    const poiOutBytes = Math.max(1, this.poiCount) * 16;
    this.poiOutBuffer = device.createBuffer({
      label: 'shibuya-poi-out',
      size: poiOutBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.profileOutBuffer = device.createBuffer({
      label: 'shibuya-profile-out',
      size: PROFILE_OUT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    // Double-buffered staging buffers (64 B stats + 416 B POIs + 2048 B profile)
    this.statsStaging = [
      device.createBuffer({
        label: 'shibuya-stats-staging-0',
        size: SHIBUYA_CONSTANTS.STATS_OUT_BYTE_LENGTH,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'shibuya-stats-staging-1',
        size: SHIBUYA_CONSTANTS.STATS_OUT_BYTE_LENGTH,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    ];

    this.poiStaging = [
      device.createBuffer({
        label: 'shibuya-poi-staging-0',
        size: poiOutBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'shibuya-poi-staging-1',
        size: poiOutBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    ];

    this.profileStaging = [
      device.createBuffer({
        label: 'shibuya-profile-staging-0',
        size: PROFILE_OUT_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      device.createBuffer({
        label: 'shibuya-profile-staging-1',
        size: PROFILE_OUT_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
    ];

    // 2. Shader module & Bind Group Layouts
    const module = device.createShaderModule({
      label: 'reduce_stats.wgsl',
      code: reduceStatsCode,
    });

    const sharedBgl = device.createBindGroupLayout({
      label: 'shibuya-stats-shared-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.sharedBindGroup = device.createBindGroup({
      label: 'shibuya-stats-shared-bg',
      layout: sharedBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: swe.getStateBuffer() } },
        { binding: 2, resource: { buffer: assets.demBuffer } },
        { binding: 3, resource: { buffer: assets.bldgMaskBuffer } },
        { binding: 4, resource: { buffer: swe.getEditLayerBuffer() } },
        { binding: 5, resource: { buffer: swe.getMassAccumBuffer() } },
      ],
    });

    const statsOutBgl = device.createBindGroupLayout({
      label: 'shibuya-stats-out-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.statsOutBindGroup = device.createBindGroup({
      label: 'shibuya-stats-out-bg',
      layout: statsOutBgl,
      entries: [
        { binding: 0, resource: { buffer: this.partialStatsBuffer } },
        { binding: 1, resource: { buffer: assets.bldgFloodFlagsBuffer } },
        { binding: 2, resource: { buffer: this.statsOutBuffer } },
      ],
    });

    const statsPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [sharedBgl, statsOutBgl],
    });

    this.reduceGridPipeline = device.createComputePipeline({
      label: 'shibuya-reduce-grid-pipeline',
      layout: statsPipelineLayout,
      compute: { module, entryPoint: 'reduce_grid' },
    });

    this.finalizeStatsPipeline = device.createComputePipeline({
      label: 'shibuya-finalize-stats-pipeline',
      layout: statsPipelineLayout,
      compute: { module, entryPoint: 'finalize_stats' },
    });

    const poisOutBgl = device.createBindGroupLayout({
      label: 'shibuya-pois-out-bgl',
      entries: [
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.poisOutBindGroup = device.createBindGroup({
      label: 'shibuya-pois-out-bg',
      layout: poisOutBgl,
      entries: [
        { binding: 3, resource: { buffer: this.poiCoordsBuffer } },
        { binding: 4, resource: { buffer: this.poiOutBuffer } },
      ],
    });

    this.samplePoisPipeline = device.createComputePipeline({
      label: 'shibuya-sample-pois-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [sharedBgl, poisOutBgl] }),
      compute: { module, entryPoint: 'sample_pois' },
    });

    const profileOutBgl = device.createBindGroupLayout({
      label: 'shibuya-profile-out-bgl',
      entries: [{ binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }],
    });

    this.profileOutBindGroup = device.createBindGroup({
      label: 'shibuya-profile-out-bg',
      layout: profileOutBgl,
      entries: [{ binding: 5, resource: { buffer: this.profileOutBuffer } }],
    });

    this.sampleProfilePipeline = device.createComputePipeline({
      label: 'shibuya-sample-profile-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [sharedBgl, profileOutBgl] }),
      compute: { module, entryPoint: 'sample_profile' },
    });

    const baselineOutBgl = device.createBindGroupLayout({
      label: 'shibuya-baseline-out-bgl',
      entries: [{ binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }],
    });

    this.baselineOutBindGroup = device.createBindGroup({
      label: 'shibuya-baseline-out-bg',
      layout: baselineOutBgl,
      entries: [{ binding: 6, resource: { buffer: this.baselineDepthBuffer } }],
    });

    this.captureBaselinePipeline = device.createComputePipeline({
      label: 'shibuya-capture-baseline-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [sharedBgl, baselineOutBgl] }),
      compute: { module, entryPoint: 'capture_baseline' },
    });
  }

  public getVramBytes(): number {
    const sizes = computeGridByteSizes(this.gridSize);
    return (
      sizes.baselineDepthBytes +
      this.numWorkgroups * PARTIAL_STAT_BYTES +
      SHIBUYA_CONSTANTS.STATS_OUT_BYTE_LENGTH * 3 +
      Math.max(1, this.poiCount) * 16 * 3 +
      PROFILE_OUT_BYTES * 3 +
      STATS_UNIFORM_BYTES
    );
  }

  public getLatestStats(): SimStats {
    return this.latestStats;
  }

  public getLatestPoiStatuses(): readonly PoiFloodStatus[] {
    return this.latestPoiStatuses;
  }

  public getBaselineSnapshot(): BaselineSnapshot | null {
    return this.baselineSnapshot;
  }

  public getLatestProfileData(): ProfileLineData | null {
    return this.latestProfileData;
  }

  public requestImmediateRefresh(): void {
    this.forceStatsNextFrame = true;
    this.lastProfileDispatchMs = 0;
  }

  private writeUniforms(profileSeg: ProfileSegment | null): void {
    const u32 = this.uniformU32;
    const f32 = this.uniformF32;

    u32[0] = this.gridSize;
    u32[1] = this.assets.bldgFloodFlagsCount;
    u32[2] = this.numWorkgroups;
    u32[3] = this.poiCount;

    f32[4] = this.worldSize;
    f32[5] = this.cellSize;
    f32[6] = this.swe.getLastSubDt();
    u32[7] = PROFILE_SAMPLES;

    if (profileSeg) {
      f32[8] = profileSeg.startX;
      f32[9] = profileSeg.startZ;
      f32[10] = profileSeg.endX;
      f32[11] = profileSeg.endZ;
    } else {
      f32[8] = 0;
      f32[9] = 0;
      f32[10] = 0;
      f32[11] = 0;
    }

    f32[12] = 9.81;
    f32[13] = 0;
    f32[14] = 0;
    f32[15] = 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformRaw);
  }

  /**
   * Encode periodic GPU tree reduction (every 10 frames) + 20 Hz profile sampling into the frame encoder.
   * Returns flags indicating which readbacks should be polled immediately after queue.submit().
   */
  public encodeFramePasses(
    encoder: GPUCommandEncoder,
    nowMs: number,
    profileSeg: ProfileSegment | null,
    encodeTruthPass?: (enc: GPUCommandEncoder) => number,
  ): {
    readbackStatsSlot: number;
    readbackProfileSlot: number;
    readbackTruthSlot: number;
    profileSegSnapshot: ProfileSegment | null;
  } {
    if (this.destroyed) {
      return {
        readbackStatsSlot: -1,
        readbackProfileSlot: -1,
        readbackTruthSlot: -1,
        profileSegSnapshot: null,
      };
    }

    this.frameCounter++;
    const shouldRunStats =
      this.forceStatsNextFrame || this.frameCounter % STATS_CADENCE_FRAMES === 0;
    const shouldRunProfile =
      profileSeg !== null && nowMs - this.lastProfileDispatchMs >= PROFILE_CADENCE_MS;

    let readbackStatsSlot = -1;
    let readbackProfileSlot = -1;
    let readbackTruthSlot = -1;

    if (!shouldRunStats && !shouldRunProfile) {
      return {
        readbackStatsSlot,
        readbackProfileSlot,
        readbackTruthSlot,
        profileSegSnapshot: null,
      };
    }

    this.writeUniforms(profileSeg);

    if (shouldRunStats) {
      this.forceStatsNextFrame = false;
      // Clear bldgFloodFlags to 0 before atomicMax accumulation
      encoder.clearBuffer(this.assets.bldgFloodFlagsBuffer);

      const pass = encoder.beginComputePass({ label: 'shibuya-stats-reduce-pass' });
      // Pass 1: 2D grid tree reduction + building perimeter flood flag coupling
      pass.setPipeline(this.reduceGridPipeline);
      pass.setBindGroup(0, this.sharedBindGroup);
      pass.setBindGroup(1, this.statsOutBindGroup);
      pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);

      // Pass 2: Finalize 64-byte statsOut (16 x u32)
      pass.setPipeline(this.finalizeStatsPipeline);
      pass.setBindGroup(0, this.sharedBindGroup);
      pass.setBindGroup(1, this.statsOutBindGroup);
      pass.dispatchWorkgroups(1, 1, 1);

      // Pass 3: Sample 26 Shibuya POIs
      if (this.poiCount > 0) {
        pass.setPipeline(this.samplePoisPipeline);
        pass.setBindGroup(0, this.sharedBindGroup);
        pass.setBindGroup(1, this.poisOutBindGroup);
        pass.dispatchWorkgroups(Math.ceil(this.poiCount / 64), 1, 1);
      }
      pass.end();

      // Pass 4: Populate statsOut[12..15] (tp, fp, fn, sqErr_sum) BEFORE 64B copy
      if (encodeTruthPass) {
        readbackTruthSlot = encodeTruthPass(encoder);
      }

      // Copy into idle staging slot for zero-stall async readback
      const slot = this.statsWriteSlot;
      if (!this.statsStagingInFlight[slot]) {
        encoder.copyBufferToBuffer(
          this.statsOutBuffer,
          0,
          this.statsStaging[slot],
          0,
          SHIBUYA_CONSTANTS.STATS_OUT_BYTE_LENGTH,
        );
        if (this.poiCount > 0) {
          encoder.copyBufferToBuffer(
            this.poiOutBuffer,
            0,
            this.poiStaging[slot],
            0,
            this.poiCount * 16,
          );
        }
        readbackStatsSlot = slot;
        this.statsWriteSlot = 1 - slot;
      }
    }

    if (shouldRunProfile && profileSeg) {
      this.lastProfileDispatchMs = nowMs;
      const slot = this.profileWriteSlot;
      if (!this.profileStagingInFlight[slot]) {
        const pass = encoder.beginComputePass({ label: 'shibuya-profile-sample-pass' });
        pass.setPipeline(this.sampleProfilePipeline);
        pass.setBindGroup(0, this.sharedBindGroup);
        pass.setBindGroup(1, this.profileOutBindGroup);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();

        encoder.copyBufferToBuffer(
          this.profileOutBuffer,
          0,
          this.profileStaging[slot],
          0,
          PROFILE_OUT_BYTES,
        );
        readbackProfileSlot = slot;
        this.profileWriteSlot = 1 - slot;
      }
    }

    return {
      readbackStatsSlot,
      readbackProfileSlot,
      readbackTruthSlot,
      profileSegSnapshot: profileSeg ? { ...profileSeg } : null,
    };
  }

  /**
   * Kick off non-blocking mapAsync readbacks after queue.submit().
   */
  public pollAsyncReadbacks(ticket: {
    readbackStatsSlot: number;
    readbackProfileSlot: number;
    profileSegSnapshot: ProfileSegment | null;
  }): void {
    if (this.destroyed) return;

    if (ticket.readbackStatsSlot >= 0) {
      const slot = ticket.readbackStatsSlot;
      this.statsStagingInFlight[slot] = true;
      const statsBuf = this.statsStaging[slot];
      const poiBuf = this.poiStaging[slot];

      const mapPromises: Promise<void>[] = [statsBuf.mapAsync(GPUMapMode.READ)];
      if (this.poiCount > 0) {
        mapPromises.push(poiBuf.mapAsync(GPUMapMode.READ));
      }

      Promise.all(mapPromises)
        .then(() => {
          if (this.destroyed) return;
          const rawStats = new Uint32Array(statsBuf.getMappedRange().slice(0));
          statsBuf.unmap();
          const decoded = decodeStatsOut(rawStats, this.cellSize);

          const pois = this.assets.dataset.pois;
          let poiStatuses: PoiFloodStatus[] = [];
          if (this.poiCount > 0) {
            const rawPois = new Float32Array(poiBuf.getMappedRange().slice(0));
            poiBuf.unmap();
            poiStatuses = pois.map((poi, idx) => {
              const depthM = rawPois[idx * 4] ?? 0;
              const speedMs = rawPois[idx * 4 + 1] ?? 0;
              const maxDepthM = rawPois[idx * 4 + 2] ?? 0;
              return {
                poi,
                depthM,
                maxDepthM,
                speedMs,
                riskLevel: classifyPoiRisk(depthM),
              };
            });
          }

          this.latestStats = decoded;
          this.latestPoiStatuses = poiStatuses;
          this.onStatsUpdate?.(decoded, poiStatuses);
        })
        .catch(() => {
          try {
            if (statsBuf.mapState === 'mapped') statsBuf.unmap();
            if (poiBuf.mapState === 'mapped') poiBuf.unmap();
          } catch {
            // Ignore teardown race
          }
        })
        .finally(() => {
          this.statsStagingInFlight[slot] = false;
        });
    }

    if (ticket.readbackProfileSlot >= 0 && ticket.profileSegSnapshot) {
      const slot = ticket.readbackProfileSlot;
      const seg = ticket.profileSegSnapshot;
      this.profileStagingInFlight[slot] = true;
      const profBuf = this.profileStaging[slot];

      profBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (this.destroyed) return;
          const raw = new Float32Array(profBuf.getMappedRange().slice(0));
          profBuf.unmap();

          const samples: ProfileSamplePoint[] = [];
          let maxDepthM = 0;
          let maxSpeedMs = 0;
          let minElevM = Infinity;
          let maxElevM = -Infinity;

          for (let i = 0; i < PROFILE_SAMPLES; i++) {
            const t = i / (PROFILE_SAMPLES - 1);
            const distM = t * seg.lengthM;
            const x = seg.startX + (seg.endX - seg.startX) * t;
            const z = seg.startZ + (seg.endZ - seg.startZ) * t;
            const bedElevM = raw[i * 4] ?? 0;
            const waterDepthM = raw[i * 4 + 1] ?? 0;
            const speedMs = raw[i * 4 + 2] ?? 0;
            const wallHeightM = raw[i * 4 + 3] ?? 0;
            const waterSurfaceM = bedElevM + waterDepthM;

            if (waterDepthM > maxDepthM) maxDepthM = waterDepthM;
            if (speedMs > maxSpeedMs) maxSpeedMs = speedMs;
            if (bedElevM < minElevM) minElevM = bedElevM;
            const topElev = Math.max(waterSurfaceM, bedElevM + wallHeightM);
            if (topElev > maxElevM) maxElevM = topElev;

            samples.push({
              distM,
              x,
              z,
              bedElevM,
              waterDepthM,
              waterSurfaceM,
              speedMs,
              wallHeightM,
            });
          }

          if (!Number.isFinite(minElevM)) minElevM = 10;
          if (!Number.isFinite(maxElevM)) maxElevM = 35;

          const profileData: ProfileLineData = {
            segment: seg,
            samples,
            maxDepthM,
            maxSpeedMs,
            minElevM,
            maxElevM,
          };
          this.latestProfileData = profileData;
          this.onProfileUpdate?.(profileData);
        })
        .catch(() => {
          try {
            if (profBuf.mapState === 'mapped') profBuf.unmap();
          } catch {
            // Ignore teardown race
          }
        })
        .finally(() => {
          this.profileStagingInFlight[slot] = false;
        });
    }
  }

  /**
   * Freeze current flood depth field into GPU baselineDepthBuffer (4 MB @ 1024^2, 16 MB @ 2048^2)
   * and save current SimStats as Baseline A for What-If A/B comparison.
   */
  public captureBaseline(
    simTimeSec: number,
    rainPreset: RainPresetId,
    customRainMmh: number,
  ): BaselineSnapshot {
    if (!this.destroyed) {
      this.writeUniforms(null);
      const encoder = this.device.createCommandEncoder({ label: 'shibuya-capture-baseline' });
      const pass = encoder.beginComputePass({ label: 'shibuya-capture-baseline-pass' });
      pass.setPipeline(this.captureBaselinePipeline);
      pass.setBindGroup(0, this.sharedBindGroup);
      pass.setBindGroup(1, this.baselineOutBindGroup);
      pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
    }

    const snap: BaselineSnapshot = {
      capturedAtSimTimeSec: simTimeSec,
      rainPreset,
      customRainMmh,
      stats: { ...this.latestStats },
    };
    this.baselineSnapshot = snap;
    return snap;
  }

  public clearBaseline(): void {
    this.baselineSnapshot = null;
    if (!this.destroyed) {
      const enc = this.device.createCommandEncoder({ label: 'shibuya-clear-baseline' });
      enc.clearBuffer(this.baselineDepthBuffer);
      this.device.queue.submit([enc.finish()]);
    }
  }

  public clearProfileData(): void {
    this.latestProfileData = null;
    this.onProfileUpdate?.(null);
  }

  /**
   * Reset live building flood flags & cached stats (called on SWE reset).
   */
  public resetLiveStats(): void {
    if (!this.destroyed) {
      const enc = this.device.createCommandEncoder({ label: 'shibuya-reset-bldg-flags' });
      enc.clearBuffer(this.assets.bldgFloodFlagsBuffer);
      enc.clearBuffer(this.statsOutBuffer);
      this.device.queue.submit([enc.finish()]);
    }
    this.latestStats = { ...EMPTY_SIM_STATS };
    this.latestPoiStatuses = this.assets.dataset.pois.map((poi) => ({
      poi,
      depthM: 0,
      maxDepthM: 0,
      speedMs: 0,
      riskLevel: 0,
    }));
    this.forceStatsNextFrame = true;
    this.onStatsUpdate?.(this.latestStats, this.latestPoiStatuses);
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.uniformBuffer.destroy();
    this.partialStatsBuffer.destroy();
    this.statsOutBuffer.destroy();
    this.baselineDepthBuffer.destroy();
    this.poiCoordsBuffer.destroy();
    this.poiOutBuffer.destroy();
    this.profileOutBuffer.destroy();
    this.statsStaging[0].destroy();
    this.statsStaging[1].destroy();
    this.poiStaging[0].destroy();
    this.poiStaging[1].destroy();
    this.profileStaging[0].destroy();
    this.profileStaging[1].destroy();
  }
}
