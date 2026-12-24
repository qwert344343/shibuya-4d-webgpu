/**
 * Shibuya-4D WebGPU — Unified Native WebGPU Ultra Flagship Scene Renderer
 *
 * Ultra Flagship Pipeline (2048^2 at 1.0 m/px):
 *   - 2-Cascade 2048x2048 CSM PCF Soft Shadows (buildings + What-If towers/floodwalls, 24h Tokyo sun)
 *   - HDR rgba16float + 4x MSAA + depth32float main pass (1024x1024 fine terrain & water mesh,
 *     4096x4096 mipmapped GSI ortho, PBR GGX glass buildings with night window glow & flood pulse)
 *   - Half-Res Ground-Truth Ambient Occlusion (GTAO) + Bilateral Edge-Preserving Blur
 *   - Quarter-Res Soft-Knee HDR Bloom + Separable 9-Tap Gaussian Blur
 *   - ACES Filmic Tone Mapping + Linear-to-sRGB Composite
 *   - Instant zero-stall Ultra / Balanced (1x HDR + ACES, no GTAO/Bloom/4xMSAA) toggle
 */

import { mat4, vec3 } from 'gl-matrix';
import terrainShaderCode from '../shaders/render_terrain.wgsl?raw';
import buildingsShaderCode from '../shaders/render_buildings.wgsl?raw';
import waterShaderCode from '../shaders/render_water.wgsl?raw';
import windSliceShaderCode from '../shaders/render_wind_slice.wgsl?raw';
import shadowShaderCode from '../shaders/render_shadow.wgsl?raw';
import postprocessShaderCode from '../shaders/postprocess.wgsl?raw';
import {
  SHIBUYA_CONSTANTS,
  type BasemapMode,
  type BaselineSnapshot,
  type CameraPreset,
  type CurtainMode,
  type CurtainState,
  type GpuHardwareProfile,
  type LbmWindConfig,
  type ParticleDensityTier,
  type ParticleFieldMode,
  type ParticleSystemConfig,
  type PassTelemetry,
  type PhysicsMode,
  type PoiFloodStatus,
  type ProfileLineData,
  type ProfileSegment,
  type QualityPresetSpec,
  type RainPresetId,
  type RenderQualityTier,
  type ShibuyaPoi,
  type SimStats,
  type SweSimConfig,
  type TerrainPickResult,
  type TruthValidationMetrics,
  type WaterRenderMode,
  type WhatIfSummary,
  type WhatIfToolParams,
  type WhatIfToolType,
} from '../types/sim';
import { CameraController } from './CameraController';
import { loadAndUploadShibuyaAssets, type GpuShibuyaAssets, type LoadProgress } from './DataLoader';
import { LBMSolver } from './LBMSolver';
import { ParticleSystem } from './ParticleSystem';
import { StatsReducer } from './StatsReducer';
import { SWESolver } from './SWESolver';
import { TruthValidator } from './TruthValidator';
import { WebGPUContext } from './WebGPUContext';
import { WhatIfEditor } from './WhatIfEditor';

// Ultra 1024x1024 fine terrain & water mesh (matches render_terrain.wgsl / render_water.wgsl MESH_CELLS)
const TERRAIN_MESH_CELLS = 1024;
const TERRAIN_MESH_VERTS = TERRAIN_MESH_CELLS + 1;

// CSM 2 Cascades (2048^2 = 32MB in Extreme/Ultra, 1024^2 = 8MB in Balanced, 4^2 dummy in Eco)
const CSM_CASCADES = 2;
const CSM_NEAR_HALF_EXTENT = 340.0;
const CSM_FAR_HALF_EXTENT = 1260.0;

// Uniform byte sizes (strictly 16-byte aligned)
const SCENE_UNIFORM_FLOATS = 100; // 400 bytes (+curtainParams vec4<f32>)
const SCENE_UNIFORM_BYTES = SCENE_UNIFORM_FLOATS * 4;
const WATER_UNIFORM_BYTES = 48; // 12 x 4B (curtain + truth heatmap)
const WIND_SLICE_UNIFORM_BYTES = 32;
const SHADOW_UNIFORM_BYTES = 64; // mat4x4<f32>
const POST_UNIFORM_FLOATS = 32; // 128 bytes
const POST_UNIFORM_BYTES = POST_UNIFORM_FLOATS * 4;

interface SolarLightingState {
  lightDir: [number, number, number]; // normalized vector toward active light (sun by day, moon by night)
  sunColor: [number, number, number]; // linear HDR directional radiance
  skyColor: [number, number, number]; // linear HDR sky hemisphere ambient
  fogColor: [number, number, number]; // linear HDR fog & horizon clear color
  sunElevation: number; // sin(alt) in [-1, 1]
  nightFactor: number; // 0 = bright day, 1 = full night
  shadowStrength: number; // 0..1
  exposure: number;
}

/**
 * Physically inspired 24-hour Tokyo Shibuya (35.66° N) solar & twilight lighting model.
 * Local ENU convention: +X = East, +Y = Up, +Z = South.
 */
function evaluateShibuyaSolarState(sunHour: number, basemapBlend: number): SolarLightingState {
  const h = ((sunHour % 24) + 24) % 24;
  // Hour angle: 0 at 12:00 solar noon, -pi/2 at 06:00 (East +X), +pi/2 at 18:00 (West -X)
  const hourAngle = ((h - 12.0) / 12.0) * Math.PI;
  const latRad = (35.658 * Math.PI) / 180.0;
  const declRad = (14.5 * Math.PI) / 180.0; // Pleasant late-spring / early-autumn Tokyo sun arc

  const sinAlt =
    Math.sin(latRad) * Math.sin(declRad) +
    Math.cos(latRad) * Math.cos(declRad) * Math.cos(hourAngle);
  const cosAlt = Math.sqrt(Math.max(0.0, 1.0 - sinAlt * sinAlt));

  // East (+X) in morning (hourAngle < 0), West (-X) in afternoon (hourAngle > 0), South (+Z) at noon
  let rawX = -Math.cos(declRad) * Math.sin(hourAngle);
  let rawY = sinAlt;
  let rawZ =
    Math.sin(latRad) * Math.cos(declRad) * Math.cos(hourAngle) -
    Math.cos(latRad) * Math.sin(declRad);

  const rawLen = Math.hypot(rawX, rawY, rawZ) || 1.0;
  rawX /= rawLen;
  rawY /= rawLen;
  rawZ /= rawLen;

  // Smooth day / twilight / night transitions
  const smooth = (e0: number, e1: number, x: number) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  const dayFactor = smooth(-0.04, 0.24, sinAlt);
  const nightFactor = 1.0 - smooth(-0.14, 0.14, sinAlt);
  const goldenFactor = Math.exp(-Math.pow((sinAlt - 0.15) / 0.16, 2.0)) * (1.0 - nightFactor * 0.8);

  // Smoothly hand off shadow caster direction to a high moonlight angle during night so CSM never degenerates
  const moonLen = Math.hypot(-0.42, 0.78, 0.46);
  const moonDir: [number, number, number] = [-0.42 / moonLen, 0.78 / moonLen, 0.46 / moonLen];

  let lx: number;
  let ly: number;
  let lz: number;
  if (sinAlt > 0.08) {
    lx = rawX;
    ly = Math.max(rawY, 0.14);
    lz = rawZ;
  } else if (sinAlt > -0.08) {
    const t = smooth(-0.08, 0.08, sinAlt);
    lx = moonDir[0] * (1 - t) + rawX * t;
    ly = Math.max(0.16, moonDir[1] * (1 - t) + Math.max(rawY, 0.14) * t);
    lz = moonDir[2] * (1 - t) + rawZ * t;
  } else {
    lx = moonDir[0];
    ly = moonDir[1];
    lz = moonDir[2];
  }
  const lNorm = Math.hypot(lx, ly, lz) || 1.0;
  lx /= lNorm;
  ly /= lNorm;
  lz /= lNorm;

  // Linear HDR sun / twilight / moon radiance
  const noonSun: [number, number, number] = [1.55, 1.48, 1.36];
  const goldenSun: [number, number, number] = [1.85, 0.86, 0.34];
  const moonLight: [number, number, number] = [0.22, 0.34, 0.62];

  const daySunR = noonSun[0] * (1 - goldenFactor) + goldenSun[0] * goldenFactor;
  const daySunG = noonSun[1] * (1 - goldenFactor) + goldenSun[1] * goldenFactor;
  const daySunB = noonSun[2] * (1 - goldenFactor) + goldenSun[2] * goldenFactor;

  const sunColor: [number, number, number] = [
    moonLight[0] * (1 - dayFactor) + daySunR * dayFactor,
    moonLight[1] * (1 - dayFactor) + daySunG * dayFactor,
    moonLight[2] * (1 - dayFactor) + daySunB * dayFactor,
  ];

  // Linear HDR hemisphere sky ambient
  const daySky: [number, number, number] = [
    0.26 + 0.18 * basemapBlend,
    0.38 + 0.22 * basemapBlend,
    0.64 + 0.22 * basemapBlend,
  ];
  const twilightSky: [number, number, number] = [0.34, 0.22, 0.36];
  const nightSky: [number, number, number] = [0.045, 0.085, 0.185];

  const skyR = (daySky[0] * (1 - goldenFactor * 0.5) + twilightSky[0] * goldenFactor * 0.5) * (1 - nightFactor) + nightSky[0] * nightFactor;
  const skyG = (daySky[1] * (1 - goldenFactor * 0.5) + twilightSky[1] * goldenFactor * 0.5) * (1 - nightFactor) + nightSky[1] * nightFactor;
  const skyB = (daySky[2] * (1 - goldenFactor * 0.5) + twilightSky[2] * goldenFactor * 0.5) * (1 - nightFactor) + nightSky[2] * nightFactor;

  // Linear HDR atmospheric fog & clear color
  const cyberDayFog: [number, number, number] = [0.012, 0.032, 0.072];
  const orthoDayFog: [number, number, number] = [0.20, 0.30, 0.46];
  const goldenFog: [number, number, number] = [0.16, 0.08, 0.09];
  const nightFog: [number, number, number] = [0.005, 0.012, 0.032];

  const baseDayFog: [number, number, number] = [
    cyberDayFog[0] * (1 - basemapBlend) + orthoDayFog[0] * basemapBlend,
    cyberDayFog[1] * (1 - basemapBlend) + orthoDayFog[1] * basemapBlend,
    cyberDayFog[2] * (1 - basemapBlend) + orthoDayFog[2] * basemapBlend,
  ];
  const fogR = (baseDayFog[0] * (1 - goldenFactor * 0.65) + goldenFog[0] * goldenFactor * 0.65) * (1 - nightFactor) + nightFog[0] * nightFactor;
  const fogG = (baseDayFog[1] * (1 - goldenFactor * 0.65) + goldenFog[1] * goldenFactor * 0.65) * (1 - nightFactor) + nightFog[1] * nightFactor;
  const fogB = (baseDayFog[2] * (1 - goldenFactor * 0.65) + goldenFog[2] * goldenFactor * 0.65) * (1 - nightFactor) + nightFog[2] * nightFactor;

  // Fade shadows smoothly right across the sun->moon horizon handover to avoid jumps
  const handoverDip = 1.0 - Math.exp(-Math.pow(sinAlt / 0.055, 2.0)) * 0.65;
  const shadowStrength = (0.55 + 0.40 * dayFactor) * handoverDip;
  const exposure = 1.08 + 0.16 * nightFactor;

  // Suppress unused warning on cosAlt
  void cosAlt;

  return {
    lightDir: [lx, ly, lz],
    sunColor,
    skyColor: [skyR, skyG, skyB],
    fogColor: [fogR, fogG, fogB],
    sunElevation: sinAlt,
    nightFactor,
    shadowStrength,
    exposure,
  };
}

export interface SceneRendererCallbacks {
  onLoadProgress?: (p: LoadProgress) => void;
  onTelemetry?: (t: PassTelemetry) => void;
  onSimConfig?: (cfg: SweSimConfig) => void;
  onLbmConfig?: (cfg: LbmWindConfig) => void;
  onParticleConfig?: (cfg: ParticleSystemConfig) => void;
  onPhysicsModeChange?: (mode: PhysicsMode) => void;
  onStatsUpdate?: (stats: SimStats, pois: PoiFloodStatus[]) => void;
  onTruthMetrics?: (metrics: TruthValidationMetrics) => void;
  onCurtainChange?: (curtain: CurtainState) => void;
  onProfileUpdate?: (profile: ProfileLineData | null) => void;
  onWhatIfSummary?: (summary: WhatIfSummary) => void;
  onPresetChange?: (presetId: CameraPreset['id'] | null) => void;
  onQualityTierChange?: (tier: RenderQualityTier, preset: QualityPresetSpec) => void;
  onGpuProfileChange?: (profile: GpuHardwareProfile) => void;
  onDeviceLost?: (reason: string) => void;
}

export class SceneRenderer {
  public readonly gpu: WebGPUContext;
  public readonly assets: GpuShibuyaAssets;
  public readonly camera: CameraController;
  public readonly swe: SWESolver;
  public readonly lbm: LBMSolver;
  public readonly particles: ParticleSystem;
  public readonly editor: WhatIfEditor;
  public readonly stats: StatsReducer;
  public readonly truth: TruthValidator;

  // Shared Uniform Buffers
  private readonly sceneUniformBuffer: GPUBuffer;
  private readonly sceneUniformData = new Float32Array(SCENE_UNIFORM_FLOATS);

  private readonly waterUniformBuffer: GPUBuffer;
  private readonly waterUniformRaw = new ArrayBuffer(WATER_UNIFORM_BYTES);
  private readonly waterUniformU32 = new Uint32Array(this.waterUniformRaw);
  private readonly waterUniformF32 = new Float32Array(this.waterUniformRaw);

  private readonly windSliceUniformBuffer: GPUBuffer;
  private readonly windSliceUniformRaw = new ArrayBuffer(WIND_SLICE_UNIFORM_BYTES);
  private readonly windSliceUniformU32 = new Uint32Array(this.windSliceUniformRaw);
  private readonly windSliceUniformF32 = new Float32Array(this.windSliceUniformRaw);

  // Dynamic CSM 2-Cascade Shadow Map Resources (2048^2 / 1024^2 / 4^2 dummy)
  private csmDepthTexture!: GPUTexture;
  private csmLayerViews!: [GPUTextureView, GPUTextureView];
  private csmArrayView!: GPUTextureView;
  private csmAllocatedSize = 0;
  private readonly csmComparisonSampler: GPUSampler;
  private readonly shadowUniformBuffers: [GPUBuffer, GPUBuffer];
  private readonly shadowBuildingsPipeline: GPURenderPipeline;
  private readonly shadowWhatIfPipeline: GPURenderPipeline;
  private readonly shadowBindGroups: [GPUBindGroup, GPUBindGroup];
  private readonly lightVP0 = mat4.create();
  private readonly lightVP1 = mat4.create();
  private readonly tmpLightView = mat4.create();
  private readonly tmpLightProj = mat4.create();

  // Terrain 1024x1024 Index Buffer & Dual-MSAA Scene Pipelines
  private readonly terrainIndexBuffer: GPUBuffer;
  private readonly terrainIndexCount: number;
  private readonly terrainBgl: GPUBindGroupLayout;
  private readonly terrainPipelineMsaa: GPURenderPipeline;
  private readonly terrainPipelineSingle: GPURenderPipeline;
  private terrainBindGroup!: GPUBindGroup;

  private readonly buildingsBgl: GPUBindGroupLayout;
  private readonly buildingsPipelineMsaa: GPURenderPipeline;
  private readonly buildingsPipelineSingle: GPURenderPipeline;
  private buildingsBindGroup!: GPUBindGroup;

  private readonly waterBgl: GPUBindGroupLayout;
  private readonly waterPipelineMsaa: GPURenderPipeline;
  private readonly waterPipelineSingle: GPURenderPipeline;
  private waterBindGroup!: GPUBindGroup;

  private readonly windSlicePipelineMsaa: GPURenderPipeline;
  private readonly windSlicePipelineSingle: GPURenderPipeline;
  private readonly windSliceBindGroup: GPUBindGroup;

  // Post-Processing (GTAO + Bilateral Blur + Bloom Extract/BlurH/BlurV + ACES Composite)
  private readonly postUniformBuffer: GPUBuffer;
  private readonly postUniformData = new Float32Array(POST_UNIFORM_FLOATS);
  private readonly linearClampSampler: GPUSampler;
  private readonly postSharedBindGroup: GPUBindGroup;
  private readonly gtaoBgl: GPUBindGroupLayout;
  private readonly singleTexBgl: GPUBindGroupLayout;
  private readonly compositeBgl: GPUBindGroupLayout;

  private readonly gtaoPipeline: GPURenderPipeline;
  private readonly gtaoBlurPipeline: GPURenderPipeline;
  private readonly bloomExtractPipeline: GPURenderPipeline;
  private readonly bloomBlurHPipeline: GPURenderPipeline;
  private readonly bloomBlurVPipeline: GPURenderPipeline;
  private readonly compositePipeline: GPURenderPipeline;

  // Viewport-dependent Post BindGroups (auto-rebuilt when gpu.getTargetsVersion() changes)
  private boundTargetsVersion = -1;
  private gtaoDepthBg: GPUBindGroup | null = null;
  private gtaoBlurBg: GPUBindGroup | null = null;
  private bloomExtractBg: GPUBindGroup | null = null;
  private bloomBlurHBg: GPUBindGroup | null = null;
  private bloomBlurVBg: GPUBindGroup | null = null;
  private compositeBg!: GPUBindGroup;

  // Visual & Lighting Controls
  private physicsMode: PhysicsMode = 'swe';
  private windSliceEnabled = true;
  private basemapMode: BasemapMode = 'cyber_dark';
  private basemapBlend = 0.0;
  private sunHour = 15.2; // 15:12 Tokyo afternoon golden-crisp shadows
  private hoverWorldPos: [number, number, number] | null = null;

  private rafId: number | null = null;
  private lastFrameTime = 0;
  private startTime = 0;
  private destroyed = false;

  // Rolling FPS & telemetry smoothing
  private fpsFrameCount = 0;
  private fpsAccumMs = 0;
  private currentFps = 60;
  private smoothedFrameMs = 16.6;
  private lastTelemetryEmit = 0;

  private readonly resizeObserver: ResizeObserver;
  private readonly callbacks: SceneRendererCallbacks;

  private constructor(
    gpu: WebGPUContext,
    assets: GpuShibuyaAssets,
    camera: CameraController,
    callbacks: SceneRendererCallbacks,
  ) {
    this.gpu = gpu;
    this.assets = assets;
    this.camera = camera;
    this.callbacks = callbacks;

    const device = gpu.device;
    const initialPreset = gpu.getQualityPreset();

    // 1. Shared SceneUniforms buffer (400 bytes, 100 x f32)
    this.sceneUniformBuffer = device.createBuffer({
      label: 'shibuya-scene-uniforms-hdr',
      size: SCENE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 2. SWE Solver (2048^2 -> 64MB x 2 + 64MB editLayer)
    this.swe = new SWESolver(device, assets);
    this.swe.setSubstepsPerFrame(initialPreset.sweSubsteps);

    // 2b. 2.5D LBM Wind Field Solver (1024^2 -> 36MB x 2 + 8MB rgba16f windFieldTex)
    this.lbm = new LBMSolver(device, assets, this.swe.getEditLayerBuffer());
    this.lbm.setSubstepsPerFrame(initialPreset.lbmSubsteps);

    // 2c. Zero-Copy GPU Fluid Ribbon Particle Engine (auto-sized by GPU tier: 100k / 250k / 500k / 1M)
    this.particles = new ParticleSystem(
      device,
      gpu.hdrFormat,
      gpu.depthFormat,
      this.sceneUniformBuffer,
      assets,
      this.swe,
      this.lbm,
      initialPreset.particleCount,
    );

    // 3. WhatIfEditor & StatsReducer (upgraded to HDR rgba16float + 4x/1x MSAA + SWE/LBM sync)
    this.editor = new WhatIfEditor(
      device,
      gpu.hdrFormat,
      gpu.depthFormat,
      this.sceneUniformBuffer,
      assets,
      this.swe.getEditLayerBuffer(),
      () => {
        this.swe.markStaticCacheDirty();
        this.lbm.markMaskDirty();
      },
    );

    this.stats = new StatsReducer(device, assets, this.swe, {
      onStatsUpdate: callbacks.onStatsUpdate,
      onProfileUpdate: callbacks.onProfileUpdate,
    });

    // 3b. PLATEAU Official Hazard Truth Scientific Validator & Split-Screen Curtain Manager
    this.truth = new TruthValidator(
      device,
      assets,
      this.swe,
      this.stats,
      callbacks.onTruthMetrics,
    );

    // 4. Dynamic CSM 2-Cascade Shadow Map Resources (2048^2 Extreme/Ultra | 1024^2 Balanced | 4^2 dummy Eco)
    this.allocateCsmTexture(initialPreset.csmEnabled ? initialPreset.csmSize : 4);
    this.csmComparisonSampler = device.createSampler({
      label: 'shibuya-csm-pcf-sampler',
      compare: 'less',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.shadowUniformBuffers = [
      device.createBuffer({
        label: 'shibuya-csm-uniform-0',
        size: SHADOW_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      device.createBuffer({
        label: 'shibuya-csm-uniform-1',
        size: SHADOW_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
    ];

    const shadowModule = device.createShaderModule({
      label: 'render_shadow.wgsl',
      code: shadowShaderCode,
    });

    const shadowBgl = device.createBindGroupLayout({
      label: 'shibuya-shadow-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    const shadowLayout = device.createPipelineLayout({ bindGroupLayouts: [shadowBgl] });

    this.shadowBuildingsPipeline = device.createRenderPipeline({
      label: 'shibuya-shadow-buildings-pipeline',
      layout: shadowLayout,
      vertex: {
        module: shadowModule,
        entryPoint: 'vs_buildings',
        buffers: [
          {
            arrayStride: SHIBUYA_CONSTANTS.BUILDINGS_VERTEX_STRIDE,
            stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
              { shaderLocation: 2, offset: 24, format: 'float32' },
              { shaderLocation: 3, offset: 28, format: 'float32' },
            ],
          },
        ],
      },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });

    this.shadowWhatIfPipeline = device.createRenderPipeline({
      label: 'shibuya-shadow-whatif-pipeline',
      layout: shadowLayout,
      vertex: {
        module: shadowModule,
        entryPoint: 'vs_whatif',
        buffers: [
          {
            arrayStride: 40,
            stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
              { shaderLocation: 2, offset: 24, format: 'float32x3' },
              { shaderLocation: 3, offset: 36, format: 'float32' },
            ],
          },
        ],
      },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });

    this.shadowBindGroups = [
      device.createBindGroup({
        label: 'shibuya-shadow-bg-0',
        layout: shadowBgl,
        entries: [
          { binding: 0, resource: { buffer: this.shadowUniformBuffers[0] } },
          { binding: 1, resource: { buffer: assets.bldgDemolishedBuffer } },
        ],
      }),
      device.createBindGroup({
        label: 'shibuya-shadow-bg-1',
        layout: shadowBgl,
        entries: [
          { binding: 0, resource: { buffer: this.shadowUniformBuffers[1] } },
          { binding: 1, resource: { buffer: assets.bldgDemolishedBuffer } },
        ],
      }),
    ];

    // 5. Terrain 1024x1024 fine indexed grid (24 MB IB, zero VB — positions generated on GPU)
    const indices = this.buildTerrainGridIndices();
    this.terrainIndexCount = indices.length;
    this.terrainIndexBuffer = device.createBuffer({
      label: 'shibuya-terrain-ib-1024',
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.terrainIndexBuffer, 0, indices);

    // 6. Terrain HDR Render Pipelines (4xMSAA Ultra & 1x Balanced)
    const terrainModule = device.createShaderModule({
      label: 'render_terrain.wgsl',
      code: terrainShaderCode,
    });

    this.terrainBgl = device.createBindGroupLayout({
      label: 'shibuya-terrain-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      ],
    });
    const terrainLayout = device.createPipelineLayout({ bindGroupLayouts: [this.terrainBgl] });

    const makeTerrainPipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-terrain-hdr-pipeline-${sampleCount}x`,
        layout: terrainLayout,
        vertex: { module: terrainModule, entryPoint: 'vs_main' },
        fragment: {
          module: terrainModule,
          entryPoint: 'fs_main',
          targets: [{ format: gpu.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
        depthStencil: {
          format: gpu.depthFormat,
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
        multisample: { count: sampleCount },
      });

    this.terrainPipelineMsaa = makeTerrainPipeline(4);
    this.terrainPipelineSingle = makeTerrainPipeline(1);

    // 7. Buildings PBR + CSM + Night Glow HDR Render Pipelines (4xMSAA & 1x)
    const buildingsModule = device.createShaderModule({
      label: 'render_buildings.wgsl',
      code: buildingsShaderCode,
    });

    this.buildingsBgl = device.createBindGroupLayout({
      label: 'shibuya-buildings-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      ],
    });
    const buildingsLayout = device.createPipelineLayout({ bindGroupLayouts: [this.buildingsBgl] });

    const makeBuildingsPipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-buildings-hdr-pipeline-${sampleCount}x`,
        layout: buildingsLayout,
        vertex: {
          module: buildingsModule,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: SHIBUYA_CONSTANTS.BUILDINGS_VERTEX_STRIDE,
              stepMode: 'vertex',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                { shaderLocation: 2, offset: 24, format: 'float32' },
                { shaderLocation: 3, offset: 28, format: 'float32' },
              ],
            },
          ],
        },
        fragment: {
          module: buildingsModule,
          entryPoint: 'fs_main',
          targets: [{ format: gpu.hdrFormat }],
        },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
        depthStencil: {
          format: gpu.depthFormat,
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
        multisample: { count: sampleCount },
      });

    this.buildingsPipelineMsaa = makeBuildingsPipeline(4);
    this.buildingsPipelineSingle = makeBuildingsPipeline(1);

    // 8. Zero-Copy Optical Water HDR Render Pipelines (4xMSAA & 1x)
    this.waterUniformBuffer = device.createBuffer({
      label: 'shibuya-water-uniforms',
      size: WATER_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const waterModule = device.createShaderModule({
      label: 'render_water.wgsl',
      code: waterShaderCode,
    });

    this.waterBgl = device.createBindGroupLayout({
      label: 'shibuya-water-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        { binding: 8, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    const waterLayout = device.createPipelineLayout({ bindGroupLayouts: [this.waterBgl] });

    const makeWaterPipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-water-hdr-pipeline-${sampleCount}x`,
        layout: waterLayout,
        vertex: { module: waterModule, entryPoint: 'vs_main' },
        fragment: {
          module: waterModule,
          entryPoint: 'fs_main',
          targets: [
            {
              format: gpu.hdrFormat,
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
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'back' },
        depthStencil: {
          format: gpu.depthFormat,
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
        multisample: { count: sampleCount },
      });

    this.waterPipelineMsaa = makeWaterPipeline(4);
    this.waterPipelineSingle = makeWaterPipeline(1);

    this.rebuildSceneShadowBindGroups();

    // 8b. 2.5D Wind Speed / Vorticity Horizontal Slice HDR Render Pipelines (4xMSAA & 1x)
    this.windSliceUniformBuffer = device.createBuffer({
      label: 'shibuya-wind-slice-uniforms',
      size: WIND_SLICE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const windSliceModule = device.createShaderModule({
      label: 'render_wind_slice.wgsl',
      code: windSliceShaderCode,
    });

    const windSliceBgl = device.createBindGroupLayout({
      label: 'shibuya-wind-slice-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const windSliceLayout = device.createPipelineLayout({ bindGroupLayouts: [windSliceBgl] });

    const makeWindSlicePipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-wind-slice-hdr-pipeline-${sampleCount}x`,
        layout: windSliceLayout,
        vertex: { module: windSliceModule, entryPoint: 'vs_main' },
        fragment: {
          module: windSliceModule,
          entryPoint: 'fs_main',
          targets: [
            {
              format: gpu.hdrFormat,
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
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
        depthStencil: {
          format: gpu.depthFormat,
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
        multisample: { count: sampleCount },
      });

    this.windSlicePipelineMsaa = makeWindSlicePipeline(4);
    this.windSlicePipelineSingle = makeWindSlicePipeline(1);

    this.windSliceBindGroup = device.createBindGroup({
      label: 'shibuya-wind-slice-bg',
      layout: windSliceBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.windSliceUniformBuffer } },
        { binding: 2, resource: { buffer: assets.demBuffer } },
        { binding: 3, resource: { buffer: this.lbm.solidMaskBuffer } },
        { binding: 4, resource: this.lbm.windFieldView },
        { binding: 5, resource: this.lbm.windSampler },
      ],
    });

    // 9. Post-Processing Pipelines (GTAO + Blur + Bloom Extract/BlurH/BlurV + ACES Composite)
    this.postUniformBuffer = device.createBuffer({
      label: 'shibuya-post-uniforms',
      size: POST_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.linearClampSampler = device.createSampler({
      label: 'shibuya-post-linear-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const postModule = device.createShaderModule({
      label: 'postprocess.wgsl',
      code: postprocessShaderCode,
    });

    const postSharedBgl = device.createBindGroupLayout({
      label: 'shibuya-post-shared-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.postSharedBindGroup = device.createBindGroup({
      label: 'shibuya-post-shared-bg',
      layout: postSharedBgl,
      entries: [
        { binding: 0, resource: { buffer: this.postUniformBuffer } },
        { binding: 1, resource: this.linearClampSampler },
      ],
    });

    this.gtaoBgl = device.createBindGroupLayout({
      label: 'shibuya-gtao-depth-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true },
        },
      ],
    });

    this.singleTexBgl = device.createBindGroupLayout({
      label: 'shibuya-post-single-tex-bgl',
      entries: [
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    this.compositeBgl = device.createBindGroupLayout({
      label: 'shibuya-post-composite-bgl',
      entries: [
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const makePostPipeline = (
      label: string,
      entryPoint: string,
      bgl1: GPUBindGroupLayout,
      targetFormat: GPUTextureFormat,
    ): GPURenderPipeline =>
      device.createRenderPipeline({
        label,
        layout: device.createPipelineLayout({ bindGroupLayouts: [postSharedBgl, bgl1] }),
        vertex: { module: postModule, entryPoint: 'vs_fullscreen' },
        fragment: {
          module: postModule,
          entryPoint,
          targets: [{ format: targetFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });

    this.gtaoPipeline = makePostPipeline('shibuya-gtao-pipeline', 'fs_gtao', this.gtaoBgl, 'rgba8unorm');
    this.gtaoBlurPipeline = makePostPipeline('shibuya-gtao-blur-pipeline', 'fs_gtao_blur', this.singleTexBgl, 'rgba8unorm');
    this.bloomExtractPipeline = makePostPipeline('shibuya-bloom-extract-pipeline', 'fs_bloom_extract', this.singleTexBgl, gpu.hdrFormat);
    this.bloomBlurHPipeline = makePostPipeline('shibuya-bloom-blur-h-pipeline', 'fs_bloom_blur_h', this.singleTexBgl, gpu.hdrFormat);
    this.bloomBlurVPipeline = makePostPipeline('shibuya-bloom-blur-v-pipeline', 'fs_bloom_blur_v', this.singleTexBgl, gpu.hdrFormat);
    this.compositePipeline = makePostPipeline('shibuya-aces-composite-pipeline', 'fs_composite', this.compositeBgl, gpu.canvasFormat);

    this.syncPostBindGroupsIfNeeded();

    // 10. Resize observer
    const initialSize = gpu.getSize();
    camera.setAspect(initialSize.width, initialSize.height);

    this.resizeObserver = new ResizeObserver(() => {
      if (this.destroyed) return;
      if (this.gpu.resize()) {
        const s = this.gpu.getSize();
        this.camera.setAspect(s.width, s.height);
        this.syncPostBindGroupsIfNeeded();
      }
    });
    this.resizeObserver.observe(gpu.canvas);
  }

  public static async create(
    canvas: HTMLCanvasElement,
    callbacks: SceneRendererCallbacks = {},
  ): Promise<SceneRenderer> {
    callbacks.onLoadProgress?.({ stage: '正在自动识别 NVIDIA / AMD 显卡并初始化 WebGPU 管线...', fraction: 0.04 });
    const gpu = await WebGPUContext.create(canvas, callbacks.onDeviceLost);

    try {
      const profile = gpu.gpuProfile;
      const preset = gpu.getQualityPreset();
      callbacks.onLoadProgress?.({
        stage: `已识别 ${profile.modelName} (${profile.vramGb}GB) → 自动匹配「${preset.label}」档位`,
        fraction: 0.09,
      });

      const assets = await loadAndUploadShibuyaAssets(gpu.device, callbacks.onLoadProgress);
      const { minElev, maxElev, gridSize, worldSize } = assets.dataset.manifest;
      const camera = new CameraController(
        canvas,
        assets.dataset.dem,
        minElev,
        maxElev,
        callbacks.onPresetChange,
        gridSize,
        worldSize,
      );
      return new SceneRenderer(gpu, assets, camera, callbacks);
    } catch (err) {
      gpu.destroy();
      throw err;
    }
  }

  private allocateCsmTexture(size: number): void {
    if (this.csmAllocatedSize === size && this.csmDepthTexture) return;
    this.csmDepthTexture?.destroy();
    const device = this.gpu.device;
    this.csmAllocatedSize = size;
    this.csmDepthTexture = device.createTexture({
      label: `shibuya-csm-depth-${size}x${CSM_CASCADES}`,
      size: [size, size, CSM_CASCADES],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.csmLayerViews = [
      this.csmDepthTexture.createView({
        dimension: '2d',
        baseArrayLayer: 0,
        arrayLayerCount: 1,
      }),
      this.csmDepthTexture.createView({
        dimension: '2d',
        baseArrayLayer: 1,
        arrayLayerCount: 1,
      }),
    ];
    this.csmArrayView = this.csmDepthTexture.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: CSM_CASCADES,
    });
  }

  private rebuildSceneShadowBindGroups(): void {
    const device = this.gpu.device;
    const assets = this.assets;

    this.terrainBindGroup = device.createBindGroup({
      label: 'shibuya-terrain-bg',
      layout: this.terrainBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: assets.demBuffer } },
        { binding: 2, resource: { buffer: assets.surfaceParamsBuffer } },
        { binding: 3, resource: assets.orthoTextureView },
        { binding: 4, resource: assets.orthoSampler },
        { binding: 5, resource: { buffer: this.swe.getEditLayerBuffer() } },
        { binding: 6, resource: this.csmArrayView },
        { binding: 7, resource: this.csmComparisonSampler },
      ],
    });

    this.buildingsBindGroup = device.createBindGroup({
      label: 'shibuya-buildings-bg',
      layout: this.buildingsBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: assets.bldgFloodFlagsBuffer } },
        { binding: 2, resource: { buffer: assets.bldgDemolishedBuffer } },
        { binding: 3, resource: this.csmArrayView },
        { binding: 4, resource: this.csmComparisonSampler },
      ],
    });

    this.waterBindGroup = device.createBindGroup({
      label: 'shibuya-water-bg',
      layout: this.waterBgl,
      entries: [
        { binding: 0, resource: { buffer: this.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: this.waterUniformBuffer } },
        { binding: 2, resource: { buffer: assets.demBuffer } },
        { binding: 3, resource: { buffer: this.swe.getStateBuffer() } },
        { binding: 4, resource: { buffer: assets.bldgMaskBuffer } },
        { binding: 5, resource: { buffer: this.swe.getEditLayerBuffer() } },
        { binding: 6, resource: this.csmArrayView },
        { binding: 7, resource: this.csmComparisonSampler },
        { binding: 8, resource: { buffer: this.stats.baselineDepthBuffer } },
        { binding: 9, resource: { buffer: assets.hazardTruthBuffer } },
      ],
    });
  }

  private syncPostBindGroupsIfNeeded(): void {
    const ver = this.gpu.getTargetsVersion();
    if (ver === this.boundTargetsVersion) return;
    this.boundTargetsVersion = ver;
    const device = this.gpu.device;

    const depthMsaaView = this.gpu.getDepthMsaaView();
    const aoRawView = this.gpu.getAoRawView();
    const aoBlurView = this.gpu.getAoBlurView();
    const bloomViewA = this.gpu.getBloomViewA();
    const bloomViewB = this.gpu.getBloomViewB();

    this.gtaoDepthBg = depthMsaaView
      ? device.createBindGroup({
          label: 'shibuya-gtao-depth-bg',
          layout: this.gtaoBgl,
          entries: [{ binding: 0, resource: depthMsaaView }],
        })
      : null;

    this.gtaoBlurBg = aoRawView
      ? device.createBindGroup({
          label: 'shibuya-gtao-blur-bg',
          layout: this.singleTexBgl,
          entries: [{ binding: 1, resource: aoRawView }],
        })
      : null;

    if (bloomViewA && bloomViewB) {
      this.bloomExtractBg = device.createBindGroup({
        label: 'shibuya-bloom-extract-bg',
        layout: this.singleTexBgl,
        entries: [{ binding: 1, resource: this.gpu.getHdrColorResolveView() }],
      });
      this.bloomBlurHBg = device.createBindGroup({
        label: 'shibuya-bloom-blur-h-bg',
        layout: this.singleTexBgl,
        entries: [{ binding: 1, resource: bloomViewA }],
      });
      this.bloomBlurVBg = device.createBindGroup({
        label: 'shibuya-bloom-blur-v-bg',
        layout: this.singleTexBgl,
        entries: [{ binding: 1, resource: bloomViewB }],
      });
    } else {
      this.bloomExtractBg = null;
      this.bloomBlurHBg = null;
      this.bloomBlurVBg = null;
    }

    this.compositeBg = device.createBindGroup({
      label: 'shibuya-composite-active-bg',
      layout: this.compositeBgl,
      entries: [
        { binding: 2, resource: this.gpu.getHdrColorResolveView() },
        { binding: 3, resource: aoBlurView ?? this.gpu.fallbackWhiteView },
        { binding: 4, resource: bloomViewA ?? this.gpu.fallbackBlackView },
      ],
    });
  }

  private buildTerrainGridIndices(): Uint32Array<ArrayBuffer> {
    const indices = new Uint32Array(new ArrayBuffer(TERRAIN_MESH_CELLS * TERRAIN_MESH_CELLS * 6 * 4));
    let ptr = 0;
    for (let z = 0; z < TERRAIN_MESH_CELLS; z++) {
      const row0 = z * TERRAIN_MESH_VERTS;
      const row1 = (z + 1) * TERRAIN_MESH_VERTS;
      for (let x = 0; x < TERRAIN_MESH_CELLS; x++) {
        const i00 = row0 + x;
        const i10 = i00 + 1;
        const i01 = row1 + x;
        const i11 = i01 + 1;
        indices[ptr++] = i00;
        indices[ptr++] = i01;
        indices[ptr++] = i10;
        indices[ptr++] = i10;
        indices[ptr++] = i01;
        indices[ptr++] = i11;
      }
    }
    return indices;
  }

  /**
   * Compute texel-snapped orthographic Light View-Projection matrix for a CSM cascade (WebGPU Z in [0,1]).
   */
  private computeCascadeMatrix(
    outMat: mat4,
    center: [number, number, number],
    halfExtent: number,
    lightDir: [number, number, number],
  ): void {
    const eyeDist = 1150.0;
    const up = Math.abs(lightDir[1]) > 0.96 ? vec3.fromValues(0, 0, 1) : vec3.fromValues(0, 1, 0);
    const tgt = vec3.fromValues(center[0], center[1], center[2]);
    const eye = vec3.fromValues(
      center[0] + lightDir[0] * eyeDist,
      center[1] + lightDir[1] * eyeDist,
      center[2] + lightDir[2] * eyeDist,
    );

    mat4.lookAt(this.tmpLightView, eye, tgt, up);
    mat4.orthoZO(
      this.tmpLightProj,
      -halfExtent,
      halfExtent,
      -halfExtent,
      halfExtent,
      40.0,
      2450.0,
    );
    mat4.multiply(outMat, this.tmpLightProj, this.tmpLightView);

    // Snap shadow origin in light clip space to shadow texel grid to prevent shimmering on camera pan
    const originX = outMat[12];
    const originY = outMat[13];
    const halfMap = Math.max(512, this.csmAllocatedSize) * 0.5;
    const snappedX = Math.round(originX * halfMap) / halfMap;
    const snappedY = Math.round(originY * halfMap) / halfMap;
    outMat[12] += snappedX - originX;
    outMat[13] += snappedY - originY;
  }

  // --- Adaptive Hardware Quality Tier, VRAM Calibration & 24h Solar Controls ---
  public setQualityTier(tier: RenderQualityTier, applySimulationDefaults = true): void {
    const changed = this.gpu.setQualityTier(tier);
    const preset = this.gpu.getQualityPreset();

    // Update camera aspect for any DPR cap change & rebuild post bind groups
    const s = this.gpu.getSize();
    this.camera.setAspect(s.width, s.height);
    this.syncPostBindGroupsIfNeeded();

    // Dynamically resize CSM shadow map (2048 -> 1024 -> 4px dummy) to free VRAM & shadow raster cost
    const desiredCsmSize = preset.csmEnabled ? preset.csmSize : 4;
    if (desiredCsmSize !== this.csmAllocatedSize) {
      this.allocateCsmTexture(desiredCsmSize);
      this.rebuildSceneShadowBindGroups();
    }

    if (applySimulationDefaults) {
      this.swe.setSubstepsPerFrame(preset.sweSubsteps);
      this.lbm.setSubstepsPerFrame(preset.lbmSubsteps);
      this.particles.setParticleCount(preset.particleCount);
      this.callbacks.onSimConfig?.(this.swe.getConfig());
      this.callbacks.onLbmConfig?.(this.getLbmConfig());
      this.callbacks.onParticleConfig?.(this.particles.getConfig());
    }

    if (changed || applySimulationDefaults) {
      this.callbacks.onQualityTierChange?.(tier, preset);
    }
  }

  public getQualityTier(): RenderQualityTier {
    return this.gpu.getQualityTier();
  }

  public getGpuProfile(): GpuHardwareProfile {
    return this.gpu.gpuProfile;
  }

  public overrideVramGb(vramGb: number, applyRecommendedTier = true): GpuHardwareProfile {
    const updated = this.gpu.overrideVramGb(vramGb);
    this.callbacks.onGpuProfileChange?.(updated);
    if (applyRecommendedTier) {
      this.setQualityTier(updated.recommendedTier, true);
    }
    return updated;
  }

  public setSunHour(hour: number): void {
    this.sunHour = ((hour % 24) + 24) % 24;
  }

  public getSunHour(): number {
    return this.sunHour;
  }

  public setBasemapMode(mode: BasemapMode): void {
    this.basemapMode = mode;
  }

  public getBasemapMode(): BasemapMode {
    return this.basemapMode;
  }

  public flyToPreset(presetId: CameraPreset['id']): void {
    this.camera.flyToPreset(presetId);
  }

  public flyToPoi(poi: ShibuyaPoi): void {
    this.camera.flyTo([poi.x, poi.elev + 4.0, poi.z], 260, -0.5, 0.54, 950, null);
  }

  public flyToCustom(
    target: [number, number, number],
    distance: number,
    yaw: number,
    pitch: number,
    durationMs = 1500,
  ): void {
    this.camera.flyTo(target, distance, yaw, pitch, durationMs, null);
  }

  public setHoverWorldPos(pos: [number, number, number] | null): void {
    this.hoverWorldPos = pos;
    this.editor.setHoverPos(pos);
  }

  public pickTerrain(screenX: number, screenY: number): TerrainPickResult | null {
    return this.camera.pickTerrain(screenX, screenY);
  }

  public getSceneUniformBuffer(): GPUBuffer {
    return this.sceneUniformBuffer;
  }

  public getTotalVramBytes(): number {
    const csmBytes = this.csmAllocatedSize * this.csmAllocatedSize * CSM_CASCADES * 4;
    const terrainIbBytes = TERRAIN_MESH_CELLS * TERRAIN_MESH_CELLS * 6 * 4; // 24 MB
    return (
      this.assets.totalVramBytes +
      this.swe.getVramBytes() +
      this.lbm.getVramBytes() +
      this.particles.getVramBytes() +
      this.editor.getVramBytes() +
      this.stats.getVramBytes() +
      this.truth.getVramBytes() +
      csmBytes +
      terrainIbBytes +
      this.gpu.getRenderTargetVramBytes() +
      SCENE_UNIFORM_BYTES +
      WATER_UNIFORM_BYTES +
      WIND_SLICE_UNIFORM_BYTES +
      SHADOW_UNIFORM_BYTES * 2 +
      POST_UNIFORM_BYTES
    );
  }

  // --- Physics Mode, LBM Wind Field & GPU Ribbon Particle Controls ---
  public getPhysicsMode(): PhysicsMode {
    return this.physicsMode;
  }

  public setPhysicsMode(mode: PhysicsMode): void {
    if (this.physicsMode === mode) return;
    this.physicsMode = mode;
    if (mode === 'lbm') {
      this.lbm.markMaskDirty();
      this.windSliceEnabled = true;
    } else if (mode === 'coupled') {
      this.lbm.markMaskDirty();
      // In typhoon+flood coupled mode, default slice overlay off so optical water + 500k ribbons pop cleanly
      this.windSliceEnabled = false;
    }
    this.callbacks.onPhysicsModeChange?.(mode);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
    this.callbacks.onParticleConfig?.(this.particles.getConfig());
  }

  public getLbmConfig(): LbmWindConfig {
    return {
      ...this.lbm.getConfig(),
      sliceEnabled: this.windSliceEnabled,
      particlesEnabled: this.particles.isEnabled(),
      particleCount: this.particles.getParticleCount(),
    };
  }

  public getParticleConfig(): ParticleSystemConfig {
    return this.particles.getConfig();
  }

  public setParticlesEnabled(enabled: boolean): void {
    this.particles.setEnabled(enabled);
    this.callbacks.onParticleConfig?.(this.particles.getConfig());
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public toggleParticlesEnabled(): boolean {
    const next = this.particles.toggleEnabled();
    this.callbacks.onParticleConfig?.(this.particles.getConfig());
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
    return next;
  }

  public setParticleCount(count: ParticleDensityTier): void {
    this.particles.setParticleCount(count);
    this.callbacks.onParticleConfig?.(this.particles.getConfig());
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setWindSliceEnabled(enabled: boolean): void {
    if (this.windSliceEnabled === enabled) return;
    this.windSliceEnabled = enabled;
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public toggleWindSliceEnabled(): boolean {
    this.windSliceEnabled = !this.windSliceEnabled;
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
    return this.windSliceEnabled;
  }

  public isWindSliceEnabled(): boolean {
    return this.windSliceEnabled;
  }

  public setLbmRunning(running: boolean): void {
    this.lbm.setRunning(running);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public toggleLbmRunning(): boolean {
    const next = this.lbm.toggleRunning();
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
    return next;
  }

  public setLbmSubstepsPerFrame(substeps: number): void {
    this.lbm.setSubstepsPerFrame(substeps);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setLbmWindSpeedMs(speedMs: number): void {
    this.lbm.setWindSpeedMs(speedMs);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setLbmWindDirectionDeg(deg: number): void {
    this.lbm.setWindDirectionDeg(deg);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setLbmSliceHeightM(heightM: number): void {
    this.lbm.setSliceHeightM(heightM);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setLbmVisualMode(mode: 'speed' | 'vorticity'): void {
    this.lbm.setVisualMode(mode);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public setLbmSliceOpacity(opacity: number): void {
    this.lbm.setSliceOpacity(opacity);
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  public resetLbm(): void {
    this.lbm.reset();
    this.particles.requestRespawn();
    this.callbacks.onLbmConfig?.(this.getLbmConfig());
  }

  // --- SWE Simulation Controls ---
  public getSweConfig(): SweSimConfig {
    return this.swe.getConfig();
  }

  public setSweRunning(running: boolean): void {
    this.swe.setRunning(running);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public toggleSweRunning(): boolean {
    const next = this.swe.toggleRunning();
    this.callbacks.onSimConfig?.(this.swe.getConfig());
    return next;
  }

  public setSweSpeedMultiplier(mult: 1 | 5 | 20): void {
    this.swe.setSpeedMultiplier(mult);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public setSweSubstepsPerFrame(substeps: number): void {
    this.swe.setSubstepsPerFrame(substeps);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public setRainPreset(preset: RainPresetId): void {
    this.swe.setRainPreset(preset);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public setCustomRainMmh(mmh: number): void {
    this.swe.setCustomRainMmh(mmh);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public setWaterRenderMode(mode: WaterRenderMode): void {
    this.swe.setWaterRenderMode(mode);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public resetSwe(): void {
    this.swe.reset();
    this.stats.resetLiveStats();
    this.truth.resetMetrics();
    if (this.physicsMode === 'swe') {
      this.particles.requestRespawn();
    }
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  // --- PLATEAU Official Truth Validation, Error Heatmap & 3D Split-Screen Curtain ---
  public getTruthMetrics(): TruthValidationMetrics {
    return this.truth.getLatestMetrics();
  }

  public isTruthValidationEnabled(): boolean {
    return this.truth.isValidationEnabled();
  }

  public setTruthValidationEnabled(enabled: boolean): void {
    this.truth.setValidationEnabled(enabled);
    this.stats.requestImmediateRefresh();
  }

  public isTruthHeatmapEnabled(): boolean {
    return this.truth.isHeatmapEnabled();
  }

  public setTruthHeatmapEnabled(enabled: boolean): void {
    this.truth.setHeatmapEnabled(enabled);
    if (enabled && this.truth.getCurtainState().mode !== 'off') {
      this.truth.setCurtainMode('off');
      this.callbacks.onCurtainChange?.(this.truth.getCurtainState());
    }
    this.stats.requestImmediateRefresh();
  }

  public setTruthWetThresholdM(thresholdM: number): void {
    this.truth.setWetThresholdM(thresholdM);
    this.stats.requestImmediateRefresh();
  }

  public getCurtainState(): CurtainState {
    return this.truth.getCurtainState();
  }

  public setCurtainMode(mode: CurtainMode): void {
    this.truth.setCurtainMode(mode);
    if (mode !== 'off' && this.truth.isHeatmapEnabled()) {
      this.truth.setHeatmapEnabled(false);
    }
    this.callbacks.onCurtainChange?.(this.truth.getCurtainState());
    this.stats.requestImmediateRefresh();
  }

  public setCurtainSplitX(splitX: number): void {
    this.truth.setCurtainSplitX(splitX);
    this.callbacks.onCurtainChange?.(this.truth.getCurtainState());
  }

  /**
   * Programmatic What-If flood defense package for Story Mode Act 3:
   * builds an upstream Dogenzaka/Hachiko diversion floodwall, permeable sponge boulevard,
   * and emergency valley drainage pumps.
   */
  public applyStoryMitigationPackage(): WhatIfSummary {
    // 1. Upstream Dogenzaka -> Hachiko diversion floodwall (2.6m tall)
    this.editor.addFloodwallPolyline(
      [
        [-225, -90],
        [-175, -135],
        [-135, -185],
        [-105, -235],
      ],
      2.6,
      6.0,
    );
    // 2. Miyashita / Center-Gai northern interception levee
    this.editor.addFloodwallPolyline(
      [
        [-50, -255],
        [20, -235],
        [85, -205],
      ],
      2.2,
      5.5,
    );
    // 3. Sponge City permeable green retrofit along Dogenzaka & Shibuya valley approaches
    this.editor.addSpongeZone(
      [
        [-290, -80],
        [-220, -110],
        [-145, -145],
        [-75, -145],
      ],
      75,
      165,
    );
    // 4. Two emergency high-capacity drainage pumps at Shibuya Station valley floor
    this.editor.addPumpStation(-45, -115, 65, 520);
    this.editor.addPumpStation(75, 40, 65, 480);

    const summary = this.editor.getSummary();
    this.callbacks.onWhatIfSummary?.(summary);
    this.stats.requestImmediateRefresh();
    return summary;
  }

  // --- What-If Spatial Editing, Baseline A/B & Hydro Profile Controls ---
  public setWhatIfTool(tool: WhatIfToolType): void {
    this.editor.setActiveTool(tool);
    this.camera.setToolModeActive(tool !== 'none');
  }

  public getWhatIfTool(): WhatIfToolType {
    return this.editor.getActiveTool();
  }

  public updateWhatIfParams(patch: Partial<WhatIfToolParams>): WhatIfToolParams {
    return this.editor.updateParams(patch);
  }

  public getWhatIfParams(): WhatIfToolParams {
    return this.editor.getParams();
  }

  public getWhatIfSummary(): WhatIfSummary {
    return this.editor.getSummary();
  }

  public beginWhatIfPointer(worldX: number, worldZ: number): boolean {
    const handled = this.editor.beginPointerAction(worldX, worldZ);
    if (handled) {
      this.callbacks.onWhatIfSummary?.(this.editor.getSummary());
      this.stats.requestImmediateRefresh();
    }
    return handled;
  }

  public moveWhatIfPointer(worldX: number, worldZ: number): void {
    this.editor.movePointerAction(worldX, worldZ);
  }

  public endWhatIfPointer(): void {
    this.editor.endPointerAction();
    this.callbacks.onWhatIfSummary?.(this.editor.getSummary());
    this.stats.requestImmediateRefresh();
  }

  public undoWhatIf(): boolean {
    const popped = this.editor.undo();
    this.callbacks.onWhatIfSummary?.(this.editor.getSummary());
    this.stats.requestImmediateRefresh();
    return popped !== null;
  }

  public clearAllWhatIf(): void {
    this.editor.clearAll();
    this.callbacks.onWhatIfSummary?.(this.editor.getSummary());
    this.stats.requestImmediateRefresh();
  }

  public setProfileSegment(seg: ProfileSegment | null): void {
    this.editor.setProfileSegment(seg);
    if (!seg) {
      this.stats.clearProfileData();
    } else {
      this.stats.requestImmediateRefresh();
    }
  }

  public captureBaselineSnapshot(): BaselineSnapshot {
    const cfg = this.swe.getConfig();
    return this.stats.captureBaseline(cfg.simTimeSec, cfg.rainPreset, cfg.customRainMmh);
  }

  public clearBaselineSnapshot(): void {
    this.stats.clearBaseline();
  }

  public rerunAgainstBaseline(): void {
    const snap = this.stats.getBaselineSnapshot();
    if (snap) {
      this.swe.setRainPreset(snap.rainPreset);
      if (snap.rainPreset === 'custom') {
        this.swe.setCustomRainMmh(snap.customRainMmh);
      }
    }
    this.swe.reset();
    this.stats.resetLiveStats();
    this.swe.setRunning(true);
    this.callbacks.onSimConfig?.(this.swe.getConfig());
  }

  public start(): void {
    if (this.rafId !== null || this.destroyed) return;
    this.startTime = performance.now();
    this.lastFrameTime = this.startTime;
    this.lastTelemetryEmit = this.startTime;

    const tick = (now: number) => {
      if (this.destroyed) return;
      const dtMs = Math.max(0.5, Math.min(100, now - this.lastFrameTime));
      this.lastFrameTime = now;

      this.renderFrame(dtMs, (now - this.startTime) * 0.001, now);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private writeFrameUniforms(dtSec: number, timeSec: number): SolarLightingState {
    const targetBlend = this.basemapMode === 'gsi_ortho' ? 1.0 : 0.0;
    const blendAlpha = 1 - Math.exp(-10.0 * dtSec);
    this.basemapBlend += (targetBlend - this.basemapBlend) * blendAlpha;
    if (Math.abs(targetBlend - this.basemapBlend) < 0.001) {
      this.basemapBlend = targetBlend;
    }

    const solar = evaluateShibuyaSolarState(this.sunHour, this.basemapBlend);
    const preset = this.gpu.getQualityPreset();
    const gtaoActive = preset.enableGtao && preset.sampleCount === 4;
    const bloomActive = preset.enableBloom;

    // Update 2-Cascade CSM Light View-Projection matrices (only needed when CSM is enabled)
    if (preset.csmEnabled) {
      const camTarget = this.camera.getTargetPosition();
      this.computeCascadeMatrix(this.lightVP0, [camTarget[0], 35.0, camTarget[2]], CSM_NEAR_HALF_EXTENT, solar.lightDir);
      this.computeCascadeMatrix(this.lightVP1, [0.0, 35.0, 0.0], CSM_FAR_HALF_EXTENT, solar.lightDir);

      this.gpu.device.queue.writeBuffer(this.shadowUniformBuffers[0], 0, this.lightVP0 as Float32Array<ArrayBuffer>);
      this.gpu.device.queue.writeBuffer(this.shadowUniformBuffers[1], 0, this.lightVP1 as Float32Array<ArrayBuffer>);
    }

    // Pack 400-byte SceneUniforms
    const u = this.sceneUniformData;
    const vp = this.camera.getViewProjMatrix();
    const invVp = this.camera.getInvViewProjMatrix();
    u.set(vp, 0);
    u.set(invVp, 16);
    u.set(this.lightVP0 as Float32Array, 32);
    u.set(this.lightVP1 as Float32Array, 48);

    const [ex, ey, ez] = this.camera.getEyePosition();
    u[64] = ex;
    u[65] = ey;
    u[66] = ez;
    u[67] = timeSec;

    u[68] = solar.lightDir[0];
    u[69] = solar.lightDir[1];
    u[70] = solar.lightDir[2];
    u[71] = this.basemapBlend;

    u[72] = solar.sunColor[0];
    u[73] = solar.sunColor[1];
    u[74] = solar.sunColor[2];
    u[75] = solar.sunElevation;

    u[76] = solar.skyColor[0];
    u[77] = solar.skyColor[1];
    u[78] = solar.skyColor[2];
    u[79] = solar.nightFactor;

    const { minElev, maxElev, worldSize, gridSize } = this.assets.dataset.manifest;
    u[80] = minElev;
    u[81] = maxElev;
    u[82] = worldSize;
    u[83] = gridSize;

    if (this.hoverWorldPos) {
      u[84] = this.hoverWorldPos[0];
      u[85] = this.hoverWorldPos[1];
      u[86] = this.hoverWorldPos[2];
      u[87] = this.editor.getHoverRadiusForTerrain();
    } else {
      u[84] = 0;
      u[85] = 0;
      u[86] = 0;
      u[87] = 0.0;
    }

    u[88] = solar.fogColor[0];
    u[89] = solar.fogColor[1];
    u[90] = solar.fogColor[2];
    u[91] = 0.00024;

    const sz = this.gpu.getSize();
    const curtain = this.truth.getCurtainState();
    const curtainCode =
      curtain.mode === 'baseline_vs_whatif' ? 1.0 : curtain.mode === 'swe_vs_truth' ? 2.0 : 0.0;

    const sweActiveFlag = this.physicsMode !== 'lbm' ? 1.0 : 0.0;

    u[92] = Math.max(512, this.csmAllocatedSize);
    u[93] = preset.csmEnabled ? solar.shadowStrength : 0.0;
    u[94] = CSM_NEAR_HALF_EXTENT;
    u[95] = sweActiveFlag;

    u[96] = curtain.splitX;
    u[97] = curtainCode;
    u[98] = Math.max(1, sz.width);
    u[99] = this.truth.isHeatmapEnabled() ? 1.0 : 0.0;

    this.gpu.device.queue.writeBuffer(this.sceneUniformBuffer, 0, u);

    // Pack 128-byte PostUniforms
    const p = this.postUniformData;
    const { near, far } = this.camera.getNearFar();
    p.set(invVp, 0);
    p[16] = ex;
    p[17] = ey;
    p[18] = ez;
    p[19] = solar.exposure;

    p[20] = sz.width;
    p[21] = sz.height;
    p[22] = 1.0 / Math.max(1, sz.width);
    p[23] = 1.0 / Math.max(1, sz.height);

    p[24] = bloomActive ? 0.24 + 0.12 * solar.nightFactor : 0.0; // bloomIntensity
    p[25] = gtaoActive ? 0.68 : 0.0; // gtaoStrength
    p[26] = 1.05; // bloomThreshold
    p[27] = solar.nightFactor;

    p[28] = near;
    p[29] = far;
    p[30] = this.basemapBlend;
    p[31] = gtaoActive ? 1.0 : bloomActive ? 0.5 : 0.0;

    this.gpu.device.queue.writeBuffer(this.postUniformBuffer, 0, p);

    return solar;
  }

  private writeWaterUniforms(): void {
    const cfg = this.swe.getConfig();
    const curtain = this.truth.getCurtainState();
    const modeCode =
      cfg.waterRenderMode === 'optical' ? 0 : cfg.waterRenderMode === 'depth_ramp' ? 1 : 2;
    const curtainCode =
      curtain.mode === 'baseline_vs_whatif' ? 1 : curtain.mode === 'swe_vs_truth' ? 2 : 0;
    const sz = this.gpu.getSize();

    this.waterUniformU32[0] = modeCode;
    this.waterUniformU32[1] = curtainCode;
    this.waterUniformU32[2] = this.truth.isHeatmapEnabled() ? 1 : 0;
    this.waterUniformU32[3] = 1; // compare max_h against PLATEAU truth
    this.waterUniformF32[4] = cfg.simTimeSec;
    this.waterUniformF32[5] = 0.015;
    this.waterUniformF32[6] = 1.2;
    this.waterUniformF32[7] = curtain.splitX;
    this.waterUniformF32[8] = Math.max(1, sz.width);
    this.waterUniformF32[9] = this.truth.getWetThresholdM();
    this.waterUniformF32[10] = 0.0;
    this.waterUniformF32[11] = 0.0;
    this.gpu.device.queue.writeBuffer(this.waterUniformBuffer, 0, this.waterUniformRaw);
  }

  private writeWindSliceUniforms(timeSec: number): void {
    const cfg = this.lbm.getConfig();
    this.windSliceUniformU32[0] = cfg.visualMode === 'speed' ? 0 : 1;
    this.windSliceUniformU32[1] = this.lbm.lbmSize;
    this.windSliceUniformU32[2] = 0;
    this.windSliceUniformU32[3] = 0;
    this.windSliceUniformF32[4] = cfg.sliceHeightM;
    this.windSliceUniformF32[5] = cfg.windSpeedMs;
    this.windSliceUniformF32[6] = cfg.sliceOpacity;
    this.windSliceUniformF32[7] = timeSec;
    this.gpu.device.queue.writeBuffer(this.windSliceUniformBuffer, 0, this.windSliceUniformRaw);
  }

  private renderFrame(dtMs: number, timeSec: number, now: number): void {
    const dtSec = dtMs * 0.001;
    this.camera.update(dtSec);
    this.syncPostBindGroupsIfNeeded();

    const solar = this.writeFrameUniforms(dtSec, timeSec);
    const preset = this.gpu.getQualityPreset();
    const useMsaa = preset.sampleCount === 4;
    const sampleCount: 1 | 4 = preset.sampleCount;
    const sweActive = this.physicsMode === 'swe' || this.physicsMode === 'coupled';
    const lbmActive = this.physicsMode === 'lbm' || this.physicsMode === 'coupled';

    const clearColor: GPUColor = {
      r: solar.fogColor[0],
      g: solar.fogColor[1],
      b: solar.fogColor[2],
      a: 1.0,
    };

    const encoder = this.gpu.device.createCommandEncoder({ label: 'shibuya-frame-encoder' });

    // 0. SWE 2048^2 Local Inertial Compute Pass (timestamp slots 2..3)
    const sweRunning = this.swe.getConfig().running;
    const isCoupled = this.physicsMode === 'coupled';
    if (sweActive && sweRunning) {
      this.swe.encodeStep(
        encoder,
        dtSec,
        this.gpu.getSweTimestampWrites(),
        isCoupled ? preset.sweCoupledSubsteps : undefined,
      );
    }

    // 0b. LBM 1024^2 D2Q9 + Smagorinsky LES Wind Compute Pass (timestamp slots 10..11)
    if (lbmActive) {
      this.lbm.encodeStep(
        encoder,
        this.gpu.getLbmTimestampWrites(),
        false,
        isCoupled ? preset.lbmCoupledSubsteps : undefined,
      );
    }

    // 0c. 500k-1M GPU Fluid Ribbon Particle RK2 Advection Pass (timestamp slots 12..13)
    const particlesActive = this.particles.isEnabled();
    if (particlesActive) {
      const lbmCfg = this.lbm.getConfig();
      const fieldMode: ParticleFieldMode = this.physicsMode === 'swe' ? 'water' : 'wind';
      const paused = fieldMode === 'water' ? !sweRunning : !lbmCfg.running;
      this.particles.encodeAdvect(
        encoder,
        {
          dtSec,
          fieldMode,
          paused,
          sliceHeightM: lbmCfg.sliceHeightM,
          windSpeedMs: lbmCfg.windSpeedMs,
          windDirectionDeg: lbmCfg.windDirectionDeg,
        },
        this.gpu.getParticleTimestampWrites(),
      );
    }

    // 1. Periodic GPU Tree Reduction (every 10 frames) + PLATEAU Truth Compare + 20 Hz Profile
    const readbackTicket = sweActive
      ? this.stats.encodeFramePasses(
          encoder,
          now,
          this.editor.getProfileSegment(),
          this.truth.hasTruthData() ? (enc) => this.truth.encodeComparePass(enc) : undefined,
        )
      : null;

    if (sweActive) {
      this.writeWaterUniforms();
    }
    if (lbmActive && this.windSliceEnabled) {
      this.writeWindSliceUniforms(timeSec);
    }
    if (particlesActive) {
      this.particles.writeRenderUniforms(this.gpu.getSize().height, this.physicsMode === 'coupled');
    }

    // 2. Adaptive Cascaded Shadow Map Pass (2048^2 Extreme/Ultra | 1024^2 Balanced | Skipped in Eco)
    if (preset.csmEnabled) {
      const whatIfShadowMesh = this.editor.getOpaqueShadowMesh();
      for (let c = 0; c < CSM_CASCADES; c++) {
        const shadowPass = encoder.beginRenderPass({
          label: `shibuya-csm-cascade-${c}`,
          colorAttachments: [],
          depthStencilAttachment: {
            view: this.csmLayerViews[c],
            depthClearValue: 1.0,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
          },
          timestampWrites: this.gpu.getShadowTimestampWrites(c as 0 | 1),
        });

        // 7,999 PLATEAU LoD2 buildings (respecting bldgDemolished culling)
        shadowPass.setPipeline(this.shadowBuildingsPipeline);
        shadowPass.setBindGroup(0, this.shadowBindGroups[c]);
        shadowPass.setVertexBuffer(0, this.assets.buildingsVertexBuffer);
        shadowPass.setIndexBuffer(this.assets.buildingsIndexBuffer, 'uint32');
        shadowPass.drawIndexed(this.assets.buildingsIndexCount);

        // What-If 3D floodwalls & newly constructed skyscrapers
        if (whatIfShadowMesh.vb && whatIfShadowMesh.ib && whatIfShadowMesh.indexCount > 0) {
          shadowPass.setPipeline(this.shadowWhatIfPipeline);
          shadowPass.setBindGroup(0, this.shadowBindGroups[c]);
          shadowPass.setVertexBuffer(0, whatIfShadowMesh.vb);
          shadowPass.setIndexBuffer(whatIfShadowMesh.ib, 'uint32');
          shadowPass.drawIndexed(whatIfShadowMesh.indexCount);
        }

        shadowPass.end();
      }
    }

    // 3. Main HDR Scene Render Pass (rgba16float + 4xMSAA in Extreme/Ultra, or 1x in Balanced/Eco; slots 0..1)
    const hdrMsaaView = useMsaa ? this.gpu.getHdrColorMsaaView() : null;
    const depthView = useMsaa ? this.gpu.getDepthMsaaView() : this.gpu.getDepthSingleView();
    const mainColorAttachment: GPURenderPassColorAttachment =
      useMsaa && hdrMsaaView
        ? {
            view: hdrMsaaView,
            resolveTarget: this.gpu.getHdrColorResolveView(),
            clearValue: clearColor,
            loadOp: 'clear',
            storeOp: 'discard',
          }
        : {
            view: this.gpu.getHdrColorResolveView(),
            clearValue: clearColor,
            loadOp: 'clear',
            storeOp: 'store',
          };

    const mainPass = encoder.beginRenderPass({
      label: 'shibuya-hdr-main-render-pass',
      colorAttachments: [mainColorAttachment],
      depthStencilAttachment: {
        view: depthView!,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
      timestampWrites: this.gpu.getRenderTimestampWrites(),
    });

    // 3a. 1024x1024 fine DEM terrain + 4096^2 mipmapped ortho + CSM soft shadows + What-If overlays
    mainPass.setPipeline(useMsaa ? this.terrainPipelineMsaa : this.terrainPipelineSingle);
    mainPass.setBindGroup(0, this.terrainBindGroup);
    mainPass.setIndexBuffer(this.terrainIndexBuffer, 'uint32');
    mainPass.drawIndexed(this.terrainIndexCount);

    // 3b. 7,999 PLATEAU LoD2 buildings (PBR glass + CSM shadows + night windows + flood pulse + demolish cull)
    mainPass.setPipeline(useMsaa ? this.buildingsPipelineMsaa : this.buildingsPipelineSingle);
    mainPass.setBindGroup(0, this.buildingsBindGroup);
    mainPass.setVertexBuffer(0, this.assets.buildingsVertexBuffer);
    mainPass.setIndexBuffer(this.assets.buildingsIndexBuffer, 'uint32');
    mainPass.drawIndexed(this.assets.buildingsIndexCount);

    // 3c. Opaque What-If 3D structures
    this.editor.encodeOpaqueRender(mainPass, sampleCount);

    // 3d. Zero-copy 1024x1024 optical/scientific water surface (SWE mode)
    if (sweActive) {
      mainPass.setPipeline(useMsaa ? this.waterPipelineMsaa : this.waterPipelineSingle);
      mainPass.setBindGroup(0, this.waterBindGroup);
      mainPass.setIndexBuffer(this.terrainIndexBuffer, 'uint32');
      mainPass.drawIndexed(this.terrainIndexCount);
    }

    // 3d2. 2.5D Horizontal Wind Speed / Vorticity Slice (LBM / Coupled when slice overlay is enabled)
    if (lbmActive && this.windSliceEnabled) {
      mainPass.setPipeline(useMsaa ? this.windSlicePipelineMsaa : this.windSlicePipelineSingle);
      mainPass.setBindGroup(0, this.windSliceBindGroup);
      mainPass.setIndexBuffer(this.terrainIndexBuffer, 'uint32');
      mainPass.drawIndexed(this.terrainIndexCount);
    }

    // 3d3. Zero-Copy 100k-1M HDR Anti-Aliased Fluid Ribbon Particles (Wind / Water / Coupled)
    if (particlesActive) {
      this.particles.encodeRender(mainPass, sampleCount);
    }

    // 3e. Translucent What-If previews & hydrological profile laser curtain
    this.editor.encodeTranslucentRender(mainPass, sampleCount);

    mainPass.end();

    // 4a-b. Half-res GTAO + Bilateral Blur (Extreme / Ultra)
    const aoRawView = this.gpu.getAoRawView();
    const aoBlurView = this.gpu.getAoBlurView();
    if (preset.enableGtao && useMsaa && aoRawView && aoBlurView && this.gtaoDepthBg && this.gtaoBlurBg) {
      const gtaoPass = encoder.beginRenderPass({
        label: 'shibuya-gtao-pass',
        colorAttachments: [
          {
            view: aoRawView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 0, a: 1 },
          },
        ],
      });
      gtaoPass.setPipeline(this.gtaoPipeline);
      gtaoPass.setBindGroup(0, this.postSharedBindGroup);
      gtaoPass.setBindGroup(1, this.gtaoDepthBg);
      gtaoPass.draw(3);
      gtaoPass.end();

      const gtaoBlurPass = encoder.beginRenderPass({
        label: 'shibuya-gtao-blur-pass',
        colorAttachments: [
          {
            view: aoBlurView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 1, g: 1, b: 0, a: 1 },
          },
        ],
      });
      gtaoBlurPass.setPipeline(this.gtaoBlurPipeline);
      gtaoBlurPass.setBindGroup(0, this.postSharedBindGroup);
      gtaoBlurPass.setBindGroup(1, this.gtaoBlurBg);
      gtaoBlurPass.draw(3);
      gtaoBlurPass.end();
    }

    // 4c-e. Quarter-res HDR Bloom Extract + Separable Gaussian Blur (Extreme / Ultra / Balanced)
    const bloomViewA = this.gpu.getBloomViewA();
    const bloomViewB = this.gpu.getBloomViewB();
    if (
      preset.enableBloom &&
      bloomViewA &&
      bloomViewB &&
      this.bloomExtractBg &&
      this.bloomBlurHBg &&
      this.bloomBlurVBg
    ) {
      const bloomExPass = encoder.beginRenderPass({
        label: 'shibuya-bloom-extract-pass',
        colorAttachments: [
          {
            view: bloomViewA,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      bloomExPass.setPipeline(this.bloomExtractPipeline);
      bloomExPass.setBindGroup(0, this.postSharedBindGroup);
      bloomExPass.setBindGroup(1, this.bloomExtractBg);
      bloomExPass.draw(3);
      bloomExPass.end();

      const bloomHPass = encoder.beginRenderPass({
        label: 'shibuya-bloom-blur-h-pass',
        colorAttachments: [
          {
            view: bloomViewB,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      bloomHPass.setPipeline(this.bloomBlurHPipeline);
      bloomHPass.setBindGroup(0, this.postSharedBindGroup);
      bloomHPass.setBindGroup(1, this.bloomBlurHBg);
      bloomHPass.draw(3);
      bloomHPass.end();

      const bloomVPass = encoder.beginRenderPass({
        label: 'shibuya-bloom-blur-v-pass',
        colorAttachments: [
          {
            view: bloomViewA,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      bloomVPass.setPipeline(this.bloomBlurVPipeline);
      bloomVPass.setBindGroup(0, this.postSharedBindGroup);
      bloomVPass.setBindGroup(1, this.bloomBlurVBg);
      bloomVPass.draw(3);
      bloomVPass.end();
    }

    // 5. Final ACES Filmic Tone Mapping & Composite Pass -> Swapchain (timestamp slots 8..9)
    const compositePass = encoder.beginRenderPass({
      label: 'shibuya-aces-composite-pass',
      colorAttachments: [
        {
          view: this.gpu.getCurrentTextureView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
      timestampWrites: this.gpu.getPostTimestampWrites(),
    });
    compositePass.setPipeline(this.compositePipeline);
    compositePass.setBindGroup(0, this.postSharedBindGroup);
    compositePass.setBindGroup(1, this.compositeBg);
    compositePass.draw(3);
    compositePass.end();

    this.gpu.encodeTimestampResolve(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
    this.gpu.pollTimestampReadback();
    if (readbackTicket) {
      this.stats.pollAsyncReadbacks(readbackTicket);
      if (readbackTicket.readbackTruthSlot >= 0) {
        this.truth.pollAsyncReadback(readbackTicket.readbackTruthSlot);
      }
    }

    // Telemetry & simulation clock accumulation (~4 Hz)
    this.fpsFrameCount += 1;
    this.fpsAccumMs += dtMs;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.9 + dtMs * 0.1;

    if (now - this.lastTelemetryEmit >= 250) {
      if (this.fpsAccumMs > 0) {
        this.currentFps = Math.round((this.fpsFrameCount * 1000) / this.fpsAccumMs);
      }
      this.fpsFrameCount = 0;
      this.fpsAccumMs = 0;
      this.lastTelemetryEmit = now;

      this.callbacks.onTelemetry?.({
        fps: this.currentFps,
        frameMs: this.smoothedFrameMs,
        sweComputeMs: this.gpu.getLastSweGpuMs(),
        lbmComputeMs: this.gpu.getLastLbmGpuMs(),
        particleComputeMs: this.gpu.getLastParticleGpuMs(),
        renderMs: this.gpu.getLastRenderGpuMs(),
        shadowMs: this.gpu.getLastShadowGpuMs(),
        postMs: this.gpu.getLastPostGpuMs(),
        timestampQuerySupported: this.gpu.timestampQuerySupported,
      });

      this.callbacks.onSimConfig?.(this.swe.getConfig());
      this.callbacks.onLbmConfig?.(this.getLbmConfig());
      this.callbacks.onParticleConfig?.(this.particles.getConfig());
    }
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.stop();
    this.resizeObserver.disconnect();
    this.camera.destroy();
    this.editor.destroy();
    this.truth.destroy();
    this.stats.destroy();
    this.particles.destroy();
    this.lbm.destroy();
    this.swe.destroy();
    this.csmDepthTexture.destroy();
    this.shadowUniformBuffers[0].destroy();
    this.shadowUniformBuffers[1].destroy();
    this.sceneUniformBuffer.destroy();
    this.waterUniformBuffer.destroy();
    this.windSliceUniformBuffer.destroy();
    this.postUniformBuffer.destroy();
    this.terrainIndexBuffer.destroy();
    this.assets.destroy();
    this.gpu.destroy();
  }
}
