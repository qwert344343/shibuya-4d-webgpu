/**
 * Shibuya-4D WebGPU — Core WebGPU Context, Adaptive GPU Profiler & VRAM-Aware Render Targets
 *
 * Hardware-Adaptive Pipeline (NVIDIA / AMD / Intel / Apple Auto-Detected):
 *   - Requests powerPreference: 'high-performance' & 'float32-filterable' + 'timestamp-query'
 *   - Automatically profiles GPU vendor, model, architecture, and VRAM via GpuProfiler
 *   - Automatically selects optimal quality tier (Extreme / Ultra / Balanced / Eco)
 *   - Conditionally allocates ONLY active tier targets (4xMSAA HDR/Depth, Half-Res GTAO,
 *     Quarter-Res Bloom) and applies per-tier DPR caps to save 150-400 MB VRAM on <=8GB GPUs
 */

import type { GpuHardwareProfile, QualityPresetSpec, RenderQualityTier } from '../types/sim';
import {
  getQualityPreset,
  profileWebGpuAdapter,
  recomputeProfileWithVramOverride,
} from './GpuProfiler';

export interface WebGPUInitError {
  code: 'NO_WEBGPU' | 'NO_ADAPTER' | 'DEVICE_LOST' | 'CONTEXT_FAILED' | 'UNKNOWN';
  title: string;
  detail: string;
}

export interface GPUAdapterSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  timestampQuerySupported: boolean;
  float32FilterableSupported: boolean;
  canvasFormat: GPUTextureFormat;
  hdrFormat: GPUTextureFormat;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  profile: GpuHardwareProfile;
}

const TIMESTAMP_QUERY_COUNT = 16;

export class WebGPUContext {
  public readonly canvas: HTMLCanvasElement;
  public readonly adapter: GPUAdapter;
  public readonly device: GPUDevice;
  public readonly context: GPUCanvasContext;
  public readonly canvasFormat: GPUTextureFormat;
  public readonly hdrFormat: GPUTextureFormat = 'rgba16float';
  public readonly depthFormat: GPUTextureFormat = 'depth32float';
  public readonly timestampQuerySupported: boolean;
  public readonly float32FilterableSupported: boolean;
  public gpuProfile: GpuHardwareProfile;
  public adapterSummary: GPUAdapterSummary;

  // Viewport-dependent HDR / MSAA / Depth / GTAO / Bloom render targets (allocated conditionally per tier)
  private hdrColorMsaaTex: GPUTexture | null = null;
  private hdrColorMsaaView: GPUTextureView | null = null;
  private hdrColorResolveTex: GPUTexture | null = null;
  private hdrColorResolveView: GPUTextureView | null = null;

  private depthMsaaTex: GPUTexture | null = null;
  private depthMsaaView: GPUTextureView | null = null;
  private depthSingleTex: GPUTexture | null = null;
  private depthSingleView: GPUTextureView | null = null;

  private aoRawTex: GPUTexture | null = null;
  private aoRawView: GPUTextureView | null = null;
  private aoBlurTex: GPUTexture | null = null;
  private aoBlurView: GPUTextureView | null = null;

  private bloomTexA: GPUTexture | null = null;
  private bloomViewA: GPUTextureView | null = null;
  private bloomTexB: GPUTexture | null = null;
  private bloomViewB: GPUTextureView | null = null;

  // 1x1 fallback textures when GTAO or Bloom is disabled (AO=1.0 white, Bloom=0.0 black)
  private readonly fallbackWhiteTex: GPUTexture;
  public readonly fallbackWhiteView: GPUTextureView;
  private readonly fallbackBlackTex: GPUTexture;
  public readonly fallbackBlackView: GPUTextureView;

  private width = 1;
  private height = 1;
  private dpr = 1;
  private qualityTier: RenderQualityTier;
  private targetsVersion = 0;
  private destroyed = false;

  // Optional GPU timestamp-query profiler:
  // slots 0..1 = main HDR render pass; slots 2..3 = SWE compute pass;
  // slots 4..5 = CSM cascade 0; slots 6..7 = CSM cascade 1;
  // slots 8..9 = post-process pass; slots 10..11 = LBM wind compute pass;
  // slots 12..13 = GPU ribbon particle advect compute pass
  private querySet: GPUQuerySet | null = null;
  private queryResolveBuffer: GPUBuffer | null = null;
  private queryReadbackBuffer: GPUBuffer | null = null;
  private queryReadbackPending = false;
  private sweWrittenThisFrame = false;
  private shadow0WrittenThisFrame = false;
  private shadow1WrittenThisFrame = false;
  private postWrittenThisFrame = false;
  private lbmWrittenThisFrame = false;
  private particleWrittenThisFrame = false;
  private pendingFlags = {
    swe: false,
    shadow0: false,
    shadow1: false,
    post: false,
    lbm: false,
    particle: false,
  };
  private lastRenderGpuMs = 0;
  private lastSweGpuMs = 0;
  private lastShadowGpuMs = 0;
  private lastPostGpuMs = 0;
  private lastLbmGpuMs = 0;
  private lastParticleGpuMs = 0;

  private constructor(
    canvas: HTMLCanvasElement,
    adapter: GPUAdapter,
    device: GPUDevice,
    context: GPUCanvasContext,
    canvasFormat: GPUTextureFormat,
    timestampQuerySupported: boolean,
    float32FilterableSupported: boolean,
    gpuProfile: GpuHardwareProfile,
  ) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.timestampQuerySupported = timestampQuerySupported;
    this.float32FilterableSupported = float32FilterableSupported;
    this.gpuProfile = gpuProfile;
    this.qualityTier = gpuProfile.recommendedTier;

    const info = adapter.info;
    this.adapterSummary = {
      vendor: info?.vendor || gpuProfile.vendorLabel,
      architecture: info?.architecture || gpuProfile.architectureLabel,
      device: info?.device || '',
      description: info?.description || gpuProfile.modelName || 'WebGPU Hardware Adapter',
      timestampQuerySupported,
      float32FilterableSupported,
      canvasFormat,
      hdrFormat: this.hdrFormat,
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      profile: gpuProfile,
    };

    // 1x1 fallback textures when GTAO or Bloom is disabled
    this.fallbackWhiteTex = device.createTexture({
      label: 'shibuya-fallback-white-1x1',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.fallbackWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      [1, 1],
    );
    this.fallbackWhiteView = this.fallbackWhiteTex.createView();

    this.fallbackBlackTex = device.createTexture({
      label: 'shibuya-fallback-black-1x1',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.fallbackBlackTex },
      new Uint8Array([0, 0, 0, 255]),
      { bytesPerRow: 4 },
      [1, 1],
    );
    this.fallbackBlackView = this.fallbackBlackTex.createView();

    if (timestampQuerySupported) {
      this.initTimestampResources();
    }

    this.resize(true);
  }

  public static async create(
    canvas: HTMLCanvasElement,
    onDeviceLost?: (reason: string) => void,
  ): Promise<WebGPUContext> {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw {
        code: 'NO_WEBGPU',
        title: '当前浏览器不支持 WebGPU',
        detail:
          'Shibuya-4D 基于原生 WebGPU Compute / Render 管线运行。请使用最新版 Chrome 113+ / Edge 113+（桌面端硬件加速开启）。',
      } satisfies WebGPUInitError;
    }

    // Prefer discrete GPU (NVIDIA / AMD) over integrated graphics when available
    const adapter =
      (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
      (await navigator.gpu.requestAdapter());

    if (!adapter) {
      throw {
        code: 'NO_ADAPTER',
        title: '未检测到可用的 WebGPU 图形适配器',
        detail:
          '请确认浏览器硬件加速已开启、显卡驱动支持 Vulkan/D3D12/Metal，且未处于禁用 GPU 的无头环境中。',
      } satisfies WebGPUInitError;
    }

    const timestampQuerySupported = adapter.features.has('timestamp-query');
    const float32FilterableSupported = adapter.features.has('float32-filterable');
    const requiredFeatures: GPUFeatureName[] = [];
    if (timestampQuerySupported) requiredFeatures.push('timestamp-query');
    if (float32FilterableSupported) requiredFeatures.push('float32-filterable');

    // Request high limits safely clamped to adapter capabilities (works cleanly across NVIDIA/AMD/Intel/Apple)
    const lim = adapter.limits;
    const desiredLimits: Record<string, number> = {
      maxBufferSize: Math.min(lim.maxBufferSize, 1024 * 1024 * 1024),
      maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 512 * 1024 * 1024),
      maxTextureDimension2D: Math.min(lim.maxTextureDimension2D, 8192),
      maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 10),
    };

    let device: GPUDevice;
    try {
      device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits: desiredLimits,
      });
    } catch {
      try {
        device = await adapter.requestDevice({ requiredFeatures });
      } catch {
        device = await adapter.requestDevice();
      }
    }

    device.lost.then((info) => {
      if (onDeviceLost && info.reason !== 'destroyed') {
        onDeviceLost(info.message || `GPU Device lost (${info.reason})`);
      }
    });

    const context = canvas.getContext('webgpu');
    if (!context) {
      device.destroy();
      throw {
        code: 'CONTEXT_FAILED',
        title: '无法创建 WebGPU Canvas 上下文',
        detail: 'canvas.getContext("webgpu") 返回空值，请刷新页面或检查浏览器标签页 GPU 限制。',
      } satisfies WebGPUInitError;
    }

    const preferred = navigator.gpu.getPreferredCanvasFormat();
    const canvasFormat: GPUTextureFormat =
      preferred === 'bgra8unorm' || preferred === 'rgba8unorm' ? preferred : 'bgra8unorm';

    context.configure({
      device,
      format: canvasFormat,
      alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const gpuProfile = profileWebGpuAdapter(
      adapter,
      device,
      timestampQuerySupported,
      float32FilterableSupported,
    );

    return new WebGPUContext(
      canvas,
      adapter,
      device,
      context,
      canvasFormat,
      timestampQuerySupported,
      float32FilterableSupported,
      gpuProfile,
    );
  }

  public overrideVramGb(vramGb: number): GpuHardwareProfile {
    this.gpuProfile = recomputeProfileWithVramOverride(this.gpuProfile, vramGb);
    this.adapterSummary = {
      ...this.adapterSummary,
      profile: this.gpuProfile,
    };
    return this.gpuProfile;
  }

  private initTimestampResources(): void {
    try {
      this.querySet = this.device.createQuerySet({
        label: 'shibuya-timestamp-queryset',
        type: 'timestamp',
        count: TIMESTAMP_QUERY_COUNT,
      });
      const byteLength = TIMESTAMP_QUERY_COUNT * 8;
      this.queryResolveBuffer = this.device.createBuffer({
        label: 'shibuya-timestamp-resolve',
        size: byteLength,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.queryReadbackBuffer = this.device.createBuffer({
        label: 'shibuya-timestamp-readback',
        size: byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    } catch {
      this.querySet?.destroy();
      this.queryResolveBuffer?.destroy();
      this.queryReadbackBuffer?.destroy();
      this.querySet = null;
      this.queryResolveBuffer = null;
      this.queryReadbackBuffer = null;
    }
  }

  public getRenderTimestampWrites(): GPURenderPassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: 0,
      endOfPassWriteIndex: 1,
    };
  }

  public getSweTimestampWrites(): GPUComputePassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    this.sweWrittenThisFrame = true;
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: 2,
      endOfPassWriteIndex: 3,
    };
  }

  public getShadowTimestampWrites(cascadeIdx: 0 | 1): GPURenderPassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    if (cascadeIdx === 0) {
      this.shadow0WrittenThisFrame = true;
      return { querySet: this.querySet, beginningOfPassWriteIndex: 4, endOfPassWriteIndex: 5 };
    }
    this.shadow1WrittenThisFrame = true;
    return { querySet: this.querySet, beginningOfPassWriteIndex: 6, endOfPassWriteIndex: 7 };
  }

  public getPostTimestampWrites(): GPURenderPassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    this.postWrittenThisFrame = true;
    return { querySet: this.querySet, beginningOfPassWriteIndex: 8, endOfPassWriteIndex: 9 };
  }

  public getLbmTimestampWrites(): GPUComputePassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    this.lbmWrittenThisFrame = true;
    return { querySet: this.querySet, beginningOfPassWriteIndex: 10, endOfPassWriteIndex: 11 };
  }

  public getParticleTimestampWrites(): GPUComputePassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    this.particleWrittenThisFrame = true;
    return { querySet: this.querySet, beginningOfPassWriteIndex: 12, endOfPassWriteIndex: 13 };
  }

  public encodeTimestampResolve(encoder: GPUCommandEncoder): void {
    if (!this.querySet || !this.queryResolveBuffer || !this.queryReadbackBuffer) return;
    if (this.queryReadbackPending) {
      this.sweWrittenThisFrame = false;
      this.shadow0WrittenThisFrame = false;
      this.shadow1WrittenThisFrame = false;
      this.postWrittenThisFrame = false;
      this.lbmWrittenThisFrame = false;
      this.particleWrittenThisFrame = false;
      return;
    }
    this.pendingFlags = {
      swe: this.sweWrittenThisFrame,
      shadow0: this.shadow0WrittenThisFrame,
      shadow1: this.shadow1WrittenThisFrame,
      post: this.postWrittenThisFrame,
      lbm: this.lbmWrittenThisFrame,
      particle: this.particleWrittenThisFrame,
    };
    this.sweWrittenThisFrame = false;
    this.shadow0WrittenThisFrame = false;
    this.shadow1WrittenThisFrame = false;
    this.postWrittenThisFrame = false;
    this.lbmWrittenThisFrame = false;
    this.particleWrittenThisFrame = false;

    const queryCount = 14;
    encoder.resolveQuerySet(this.querySet, 0, queryCount, this.queryResolveBuffer, 0);
    encoder.copyBufferToBuffer(this.queryResolveBuffer, 0, this.queryReadbackBuffer, 0, queryCount * 8);
  }

  public pollTimestampReadback(): void {
    if (!this.queryReadbackBuffer || this.queryReadbackPending || this.destroyed) return;
    this.queryReadbackPending = true;
    const flags = { ...this.pendingFlags };
    const byteLength = 14 * 8;
    const buf = this.queryReadbackBuffer;
    buf
      .mapAsync(GPUMapMode.READ, 0, byteLength)
      .then(() => {
        if (this.destroyed) return;
        const times = new BigUint64Array(buf.getMappedRange(0, byteLength));
        const readSpan = (a: number, b: number): number | null => {
          const t0 = times[a];
          const t1 = times[b];
          if (t1 >= t0) {
            const ms = Number(t1 - t0) / 1_000_000;
            if (Number.isFinite(ms) && ms >= 0 && ms < 1000) return ms;
          }
          return null;
        };

        const rMs = readSpan(0, 1);
        if (rMs !== null) {
          this.lastRenderGpuMs =
            this.lastRenderGpuMs === 0 ? rMs : this.lastRenderGpuMs * 0.85 + rMs * 0.15;
        }

        if (flags.swe) {
          const sMs = readSpan(2, 3);
          if (sMs !== null) {
            this.lastSweGpuMs =
              this.lastSweGpuMs === 0 ? sMs : this.lastSweGpuMs * 0.85 + sMs * 0.15;
          }
        } else {
          this.lastSweGpuMs *= 0.6;
          if (this.lastSweGpuMs < 0.005) this.lastSweGpuMs = 0;
        }

        let shMs = 0;
        let hasSh = false;
        if (flags.shadow0) {
          const v = readSpan(4, 5);
          if (v !== null) {
            shMs += v;
            hasSh = true;
          }
        }
        if (flags.shadow1) {
          const v = readSpan(6, 7);
          if (v !== null) {
            shMs += v;
            hasSh = true;
          }
        }
        if (hasSh) {
          this.lastShadowGpuMs =
            this.lastShadowGpuMs === 0 ? shMs : this.lastShadowGpuMs * 0.85 + shMs * 0.15;
        } else {
          this.lastShadowGpuMs *= 0.6;
          if (this.lastShadowGpuMs < 0.005) this.lastShadowGpuMs = 0;
        }

        if (flags.post) {
          const pMs = readSpan(8, 9);
          if (pMs !== null) {
            this.lastPostGpuMs =
              this.lastPostGpuMs === 0 ? pMs : this.lastPostGpuMs * 0.85 + pMs * 0.15;
          }
        }

        if (flags.lbm) {
          const lMs = readSpan(10, 11);
          if (lMs !== null) {
            this.lastLbmGpuMs =
              this.lastLbmGpuMs === 0 ? lMs : this.lastLbmGpuMs * 0.85 + lMs * 0.15;
          }
        } else {
          this.lastLbmGpuMs *= 0.6;
          if (this.lastLbmGpuMs < 0.005) this.lastLbmGpuMs = 0;
        }

        if (flags.particle) {
          const ptMs = readSpan(12, 13);
          if (ptMs !== null) {
            this.lastParticleGpuMs =
              this.lastParticleGpuMs === 0 ? ptMs : this.lastParticleGpuMs * 0.85 + ptMs * 0.15;
          }
        } else {
          this.lastParticleGpuMs *= 0.6;
          if (this.lastParticleGpuMs < 0.005) this.lastParticleGpuMs = 0;
        }

        buf.unmap();
      })
      .catch(() => {
        // Ignore teardown abort
      })
      .finally(() => {
        this.queryReadbackPending = false;
      });
  }

  public getLastRenderGpuMs(): number {
    return this.lastRenderGpuMs;
  }

  public getLastSweGpuMs(): number {
    return this.lastSweGpuMs;
  }

  public getLastShadowGpuMs(): number {
    return this.lastShadowGpuMs;
  }

  public getLastPostGpuMs(): number {
    return this.lastPostGpuMs;
  }

  public getLastLbmGpuMs(): number {
    return this.lastLbmGpuMs;
  }

  public getLastParticleGpuMs(): number {
    return this.lastParticleGpuMs;
  }

  public getQualityTier(): RenderQualityTier {
    return this.qualityTier;
  }

  public getQualityPreset(): QualityPresetSpec {
    return getQualityPreset(this.qualityTier);
  }

  public getSampleCount(): 1 | 4 {
    return getQualityPreset(this.qualityTier).sampleCount;
  }

  public setQualityTier(tier: RenderQualityTier): boolean {
    if (this.qualityTier === tier) return false;
    this.qualityTier = tier;
    // Immediately re-evaluate DPR cap and allocate/free MSAA/GTAO/Bloom render targets
    this.resize(true);
    return true;
  }

  public getTargetsVersion(): number {
    return this.targetsVersion;
  }

  public getSize(): { width: number; height: number; cssWidth: number; cssHeight: number; dpr: number } {
    return {
      width: this.width,
      height: this.height,
      cssWidth: this.width / this.dpr,
      cssHeight: this.height / this.dpr,
      dpr: this.dpr,
    };
  }

  public getHdrColorMsaaView(): GPUTextureView | null {
    return this.hdrColorMsaaView;
  }

  public getHdrColorResolveView(): GPUTextureView {
    if (!this.hdrColorResolveView) this.recreateRenderTargets();
    return this.hdrColorResolveView!;
  }

  public getDepthMsaaView(): GPUTextureView | null {
    return this.depthMsaaView;
  }

  public getDepthSingleView(): GPUTextureView | null {
    return this.depthSingleView;
  }

  public getAoRawView(): GPUTextureView | null {
    return this.aoRawView;
  }

  public getAoBlurView(): GPUTextureView | null {
    return this.aoBlurView;
  }

  public getBloomViewA(): GPUTextureView | null {
    return this.bloomViewA;
  }

  public getBloomViewB(): GPUTextureView | null {
    return this.bloomViewB;
  }

  public getCurrentTextureView(): GPUTextureView {
    return this.context.getCurrentTexture().createView();
  }

  /**
   * Exact VRAM footprint of currently allocated viewport render targets.
   * Reflects real VRAM savings when MSAA, GTAO, or Bloom targets are released in Balanced/Eco tiers.
   */
  public getRenderTargetVramBytes(): number {
    const px = this.width * this.height;
    const halfPx = Math.max(1, this.width >> 1) * Math.max(1, this.height >> 1);
    const quarterPx = Math.max(1, this.width >> 2) * Math.max(1, this.height >> 2);
    let total = 0;
    if (this.hdrColorMsaaTex) total += px * 8 * 4; // rgba16float x4
    if (this.hdrColorResolveTex) total += px * 8; // rgba16float x1
    if (this.depthMsaaTex) total += px * 4 * 4; // depth32float x4
    if (this.depthSingleTex) total += px * 4; // depth32float x1
    if (this.aoRawTex) total += halfPx * 4; // rgba8unorm
    if (this.aoBlurTex) total += halfPx * 4; // rgba8unorm
    if (this.bloomTexA) total += quarterPx * 8; // rgba16float
    if (this.bloomTexB) total += quarterPx * 8; // rgba16float
    return total;
  }

  public resize(forceRecreate = false): boolean {
    if (this.destroyed) return false;
    const preset = this.getQualityPreset();
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, preset.maxDpr);
    const maxDim = this.device.limits.maxTextureDimension2D || 8192;
    const nextW = Math.max(1, Math.min(maxDim, Math.round(rect.width * dpr)));
    const nextH = Math.max(1, Math.min(maxDim, Math.round(rect.height * dpr)));

    if (
      !forceRecreate &&
      nextW === this.width &&
      nextH === this.height &&
      Math.abs(dpr - this.dpr) < 0.001 &&
      this.hdrColorResolveTex
    ) {
      return false;
    }

    this.width = nextW;
    this.height = nextH;
    this.dpr = dpr;

    if (this.canvas.width !== nextW) this.canvas.width = nextW;
    if (this.canvas.height !== nextH) this.canvas.height = nextH;

    this.recreateRenderTargets();
    return true;
  }

  private destroyRenderTargets(): void {
    this.hdrColorMsaaTex?.destroy();
    this.hdrColorResolveTex?.destroy();
    this.depthMsaaTex?.destroy();
    this.depthSingleTex?.destroy();
    this.aoRawTex?.destroy();
    this.aoBlurTex?.destroy();
    this.bloomTexA?.destroy();
    this.bloomTexB?.destroy();
    this.hdrColorMsaaTex = null;
    this.hdrColorMsaaView = null;
    this.hdrColorResolveTex = null;
    this.hdrColorResolveView = null;
    this.depthMsaaTex = null;
    this.depthMsaaView = null;
    this.depthSingleTex = null;
    this.depthSingleView = null;
    this.aoRawTex = null;
    this.aoRawView = null;
    this.aoBlurTex = null;
    this.aoBlurView = null;
    this.bloomTexA = null;
    this.bloomViewA = null;
    this.bloomTexB = null;
    this.bloomViewB = null;
  }

  private recreateRenderTargets(): void {
    this.destroyRenderTargets();
    const preset = this.getQualityPreset();
    const w = this.width;
    const h = this.height;
    const halfW = Math.max(1, w >> 1);
    const halfH = Math.max(1, h >> 1);
    const quarterW = Math.max(1, w >> 2);
    const quarterH = Math.max(1, h >> 2);

    // 1x HDR Resolve/Main Color Target (always required for ACES Filmic composite)
    this.hdrColorResolveTex = this.device.createTexture({
      label: 'shibuya-hdr-rgba16f-resolve',
      size: [w, h],
      sampleCount: 1,
      format: this.hdrFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.hdrColorResolveView = this.hdrColorResolveTex.createView();

    if (preset.sampleCount === 4) {
      // Allocate 4x MSAA Color + Depth only in Ultra / Extreme tiers
      this.hdrColorMsaaTex = this.device.createTexture({
        label: 'shibuya-hdr-rgba16f-msaa4',
        size: [w, h],
        sampleCount: 4,
        format: this.hdrFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.hdrColorMsaaView = this.hdrColorMsaaTex.createView();

      this.depthMsaaTex = this.device.createTexture({
        label: 'shibuya-depth32f-msaa4',
        size: [w, h],
        sampleCount: 4,
        format: this.depthFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.depthMsaaView = this.depthMsaaTex.createView();
    } else {
      // Allocate lightweight 1x Depth only in Balanced / Eco tiers (frees 4x MSAA color + depth VRAM!)
      this.depthSingleTex = this.device.createTexture({
        label: 'shibuya-depth32f-1x',
        size: [w, h],
        sampleCount: 1,
        format: this.depthFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.depthSingleView = this.depthSingleTex.createView();
    }

    if (preset.enableGtao && preset.sampleCount === 4) {
      this.aoRawTex = this.device.createTexture({
        label: 'shibuya-gtao-raw-half',
        size: [halfW, halfH],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.aoRawView = this.aoRawTex.createView();

      this.aoBlurTex = this.device.createTexture({
        label: 'shibuya-gtao-blur-half',
        size: [halfW, halfH],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.aoBlurView = this.aoBlurTex.createView();
    }

    if (preset.enableBloom) {
      this.bloomTexA = this.device.createTexture({
        label: 'shibuya-bloom-a-quarter',
        size: [quarterW, quarterH],
        format: this.hdrFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.bloomViewA = this.bloomTexA.createView();

      this.bloomTexB = this.device.createTexture({
        label: 'shibuya-bloom-b-quarter',
        size: [quarterW, quarterH],
        format: this.hdrFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.bloomViewB = this.bloomTexB.createView();
    }

    this.targetsVersion++;
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.destroyRenderTargets();
    this.fallbackWhiteTex.destroy();
    this.fallbackBlackTex.destroy();
    this.querySet?.destroy();
    this.queryResolveBuffer?.destroy();
    this.queryReadbackBuffer?.destroy();
    this.querySet = null;
    this.queryResolveBuffer = null;
    this.queryReadbackBuffer = null;
    this.device.destroy();
  }
}
