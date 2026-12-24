/**
 * Shibuya-4D WebGPU — Shared TypeScript Types and Constants
 * Spatial reference and binary layouts are documented in TECHNICAL_SPEC.md.
 */

// ============================================================================
// 1. Spatial & Binary Constants
// ============================================================================

export const SHIBUYA_CONSTANTS = {
  ORIGIN_LAT: 35.658034,
  ORIGIN_LON: 139.701636,
  EPSG_CODE: 'EPSG:6677',
  WORLD_SIZE_M: 2048,
  HALF_WORLD_M: 1024,
  GRID_SIZE: 2048,
  CELL_SIZE_M: 1.0,
  LBM_GRID_SIZE: 1024,
  LBM_CELL_SIZE_M: 2.0,
  ORTHO_SIZE: 4096,

  // Exact binary asset byte sizes (Chapter 2.1 — Ultra 2048^2 default; computeGridByteSizes() adapts dynamically)
  DEM_BYTE_LENGTH: 2048 * 2048 * 4, // 16,777,216
  BLDG_MASK_BYTE_LENGTH: 2048 * 2048 * 2 * 4, // 33,554,432
  SURFACE_PARAMS_BYTE_LENGTH: 2048 * 2048 * 4, // 16,777,216
  HAZARD_TRUTH_BYTE_LENGTH: 2048 * 2048 * 4, // 16,777,216

  // buildings.bin format (Chapter 2.1)
  BUILDINGS_MAGIC: 0x53484231, // "SHB1"
  BUILDINGS_HEADER_BYTES: 16, // 4 x uint32: [magic, vertexCount, indexCount, reserved]
  BUILDINGS_VERTEX_FLOATS: 8, // [posX, posY, posZ, normX, normY, normZ, bldgId_f32, relHeight01]
  BUILDINGS_VERTEX_STRIDE: 32, // bytes

  // GPU Storage Buffer sizes (Chapter 2.2 — Ultra 2048^2 default)
  SWE_STATE_BYTE_LENGTH: 2048 * 2048 * 4 * 4, // 67,108,864 (64 MB vec4<f32>)
  EDIT_LAYER_BYTE_LENGTH: 2048 * 2048 * 4 * 4, // 67,108,864 (64 MB vec4<f32>)
  LBM_DIST_BYTE_LENGTH: 1024 * 1024 * 9 * 4, // 37,748,736 (36 MB D2Q9 SoA f32)
  WIND_FIELD_TEX_BYTE_LENGTH: 1024 * 1024 * 8, // 8,388,608 (8 MB rgba16float)
  PARTICLE_STATE_STRIDE: 32, // 8 x f32: [x, z, prevX, prevZ, speed, age, life, seed]
  PARTICLE_TRAIL_NODES: 6, // 6-node Ribbon Trail Ring Buffer (6 x vec4<f32> = 96 B/particle)
  PARTICLE_TRAIL_NODE_BYTES: 16, // vec4<f32> [x, y, z, speed]
  PARTICLE_DEFAULT_COUNT: 500000, // 16 MB state + 48 MB trail = 64 MB
  STATS_OUT_U32_COUNT: 16,
  STATS_OUT_BYTE_LENGTH: 64, // 16 x u32

  // surface_params.rgba8 linear decoding ranges (Chapter 2.1)
  MANNING_MIN: 0.01,
  MANNING_MAX: 0.10,
  INFILTRATION_MAX_MMH: 80.0,
  DRAINAGE_MAX_MMH: 150.0,
} as const;

export interface GridByteSizes {
  gridSize: number;
  cellCount: number;
  demBytes: number;
  bldgMaskBytes: number;
  surfaceParamsBytes: number;
  sweStateBytes: number;
  editLayerBytes: number;
  baselineDepthBytes: number;
}

/**
 * Compute grid-parameterized GPU/binary byte sizes from manifest.gridSize
 * (supports both 1024^2 and 2048^2 grids).
 */
export function computeGridByteSizes(gridSize: number): GridByteSizes {
  const cellCount = gridSize * gridSize;
  return {
    gridSize,
    cellCount,
    demBytes: cellCount * 4,
    bldgMaskBytes: cellCount * 2 * 4,
    surfaceParamsBytes: cellCount * 4,
    sweStateBytes: cellCount * 4 * 4,
    editLayerBytes: cellCount * 4 * 4,
    baselineDepthBytes: cellCount * 4,
  };
}

export const LanduseCode = {
  Impervious: 0,
  Road: 1,
  Park: 2,
  River: 3,
} as const;

export type LanduseCodeValue = (typeof LanduseCode)[keyof typeof LanduseCode];

// ============================================================================
// 2. Offline Dataset Manifest & Metadata (Chapter 2.1)
// ============================================================================

export type DataSourceMode = 'real' | 'synthetic';

export interface ShibuyaManifest {
  gridSize: number; // 2048 (Ultra) | 1024 (coarse grid)
  worldSize: number; // 2048
  cellSize: number; // 1.0 (Ultra) | 2.0 (coarse grid)
  minElev: number;
  maxElev: number;
  buildingCount: number;
  originLatLon: [number, number]; // [35.658034, 139.701636]
  dataSource: DataSourceMode;
  // Extended provenance fields (non-breaking)
  epsg?: string;
  generatedAt?: string;
  vertexCount?: number;
  indexCount?: number;
  hasOrtho?: boolean;
  orthoSize?: number;
  hasHazardTruth?: boolean;
  sources?: Record<string, string>;
}

export interface BuildingMeta {
  id: number; // 1..N (array index is id - 1)
  name: string;
  centroid: [number, number]; // [x, z] in Local ENU (m)
  baseElev: number; // ground elevation (m)
  height: number; // building height above baseElev (m)
  footprintArea: number; // m^2
  usage: string;
}

export type PoiCategory = 'station' | 'hospital' | 'substation' | 'landmark';

export interface ShibuyaPoi {
  id: string;
  name: string;
  category: PoiCategory;
  x: number; // East (m), [-1024, +1024]
  z: number; // South (m), [-1024, +1024]
  elev: number; // meters
}

export interface BuildingsBinaryHeader {
  magic: number; // 0x53484231
  vertexCount: number;
  indexCount: number;
  reserved: number;
}

export interface LoadedShibuyaDataset {
  manifest: ShibuyaManifest;
  dem: Float32Array; // gridSize^2 (2048*2048 Ultra)
  bldgMask: Float32Array; // gridSize^2*2 [roofElevMeters, buildingId]
  surfaceParams: Uint8Array; // gridSize^2*4 [R:n, G:I, B:D, A:landuse]
  buildingsHeader: BuildingsBinaryHeader;
  buildingsVertices: Float32Array; // vertexCount * 8
  buildingsIndices: Uint32Array; // indexCount
  bldgMeta: BuildingMeta[];
  pois: ShibuyaPoi[];
  orthoBitmap?: ImageBitmap;
  hazardTruth?: Float32Array; // gridSize^2 (2048*2048 PLATEAU truth)
}

// ============================================================================
// 3. GPU 64-Byte StatsOut Protocol (Chapter 2.2)
// ============================================================================

/**
 * Raw 16 x u32 layout matching statsOut (64 bytes):
 * [0] cnt_lv1        : cells with 0.05 <= h < 0.20 m
 * [1] cnt_lv2        : cells with 0.20 <= h < 0.50 m
 * [2] cnt_lv3        : cells with 0.50 <= h < 1.00 m
 * [3] cnt_lv4        : cells with h >= 1.00 m
 * [4] maxDepth_mm    : max water depth in mm
 * [5] totalVol_dm3   : total water volume in dm^3 (liters)
 * [6] totalRain_dm3  : cumulative rainfall volume in dm^3
 * [7] totalDrain_dm3 : cumulative infiltrated + drained volume in dm^3
 * [8] floodedBldgCnt : count of buildings with adjacent depth > threshold
 * [9] maxVel_mms     : max flow velocity in mm/s
 * [10] cfl_x1000     : CFL number * 1000
 * [11] massErr_ppm   : mass conservation error in ppm
 * [12] tp            : truth validation True Positives
 * [13] fp            : truth validation False Positives
 * [14] fn            : truth validation False Negatives
 * [15] sqErr_sum     : scaled sum of squared depth errors
 */
export const StatsOutIndex = {
  CNT_LV1: 0,
  CNT_LV2: 1,
  CNT_LV3: 2,
  CNT_LV4: 3,
  MAX_DEPTH_MM: 4,
  TOTAL_VOL_DM3: 5,
  TOTAL_RAIN_DM3: 6,
  TOTAL_DRAIN_DM3: 7,
  FLOODED_BLDG_CNT: 8,
  MAX_VEL_MMS: 9,
  CFL_X1000: 10,
  MASS_ERR_PPM: 11,
  TP: 12,
  FP: 13,
  FN: 14,
  SQ_ERR_SUM: 15,
} as const;

export interface SimStats {
  /** Flooded area by depth tier in m^2 (each cell = 4 m^2) */
  areaLv1M2: number; // 0.05 - 0.20 m
  areaLv2M2: number; // 0.20 - 0.50 m
  areaLv3M2: number; // 0.50 - 1.00 m
  areaLv4M2: number; // >= 1.00 m
  totalFloodAreaM2: number;
  maxDepthM: number;
  totalVolumeM3: number;
  totalRainM3: number;
  totalDrainM3: number;
  floodedBuildingCount: number;
  maxVelocityMs: number;
  cfl: number;
  massErrorPercent: number;
  /** Optional PLATEAU truth comparison metrics */
  tp: number;
  fp: number;
  fn: number;
  csi: number;
  pod: number;
  rmseM: number;
}

export function decodeStatsOut(
  raw: Uint32Array,
  cellSizeM: number = SHIBUYA_CONSTANTS.CELL_SIZE_M,
): SimStats {
  const cellAreaM2 = cellSizeM * cellSizeM;
  const cntLv1 = raw[StatsOutIndex.CNT_LV1] ?? 0;
  const cntLv2 = raw[StatsOutIndex.CNT_LV2] ?? 0;
  const cntLv3 = raw[StatsOutIndex.CNT_LV3] ?? 0;
  const cntLv4 = raw[StatsOutIndex.CNT_LV4] ?? 0;

  const areaLv1M2 = cntLv1 * cellAreaM2;
  const areaLv2M2 = cntLv2 * cellAreaM2;
  const areaLv3M2 = cntLv3 * cellAreaM2;
  const areaLv4M2 = cntLv4 * cellAreaM2;

  const tp = raw[StatsOutIndex.TP] ?? 0;
  const fp = raw[StatsOutIndex.FP] ?? 0;
  const fn = raw[StatsOutIndex.FN] ?? 0;
  const sqErrSum = raw[StatsOutIndex.SQ_ERR_SUM] ?? 0;

  const csiDenom = tp + fp + fn;
  const podDenom = tp + fn;
  const csi = csiDenom > 0 ? tp / csiDenom : 0;
  const pod = podDenom > 0 ? tp / podDenom : 0;
  const rmseM = csiDenom > 0 ? Math.sqrt((sqErrSum / 100) / csiDenom) : 0;

  return {
    areaLv1M2,
    areaLv2M2,
    areaLv3M2,
    areaLv4M2,
    totalFloodAreaM2: areaLv1M2 + areaLv2M2 + areaLv3M2 + areaLv4M2,
    maxDepthM: (raw[StatsOutIndex.MAX_DEPTH_MM] ?? 0) / 1000,
    totalVolumeM3: (raw[StatsOutIndex.TOTAL_VOL_DM3] ?? 0) / 1000,
    totalRainM3: (raw[StatsOutIndex.TOTAL_RAIN_DM3] ?? 0) / 1000,
    totalDrainM3: (raw[StatsOutIndex.TOTAL_DRAIN_DM3] ?? 0) / 1000,
    floodedBuildingCount: raw[StatsOutIndex.FLOODED_BLDG_CNT] ?? 0,
    maxVelocityMs: (raw[StatsOutIndex.MAX_VEL_MMS] ?? 0) / 1000,
    cfl: (raw[StatsOutIndex.CFL_X1000] ?? 0) / 1000,
    massErrorPercent: (raw[StatsOutIndex.MASS_ERR_PPM] ?? 0) / 10000,
    tp,
    fp,
    fn,
    csi,
    pod,
    rmseM,
  };
}

// ============================================================================
// 4. Simulation, Rendering & Interaction Types
// ============================================================================

export type PhysicsMode = 'swe' | 'lbm' | 'coupled';
export type BasemapMode = 'cyber_dark' | 'gsi_ortho';
export type WaterRenderMode = 'optical' | 'depth_ramp' | 'velocity_ramp';
export type RainPresetId = '10yr' | '50yr' | '100yr' | 'extreme_2023' | 'custom';
export type WhatIfToolType = 'none' | 'floodwall' | 'building' | 'sponge' | 'pump' | 'profile';
export type CurtainMode = 'off' | 'baseline_vs_whatif' | 'swe_vs_truth';
export type RenderQualityTier = 'eco' | 'balanced' | 'ultra' | 'extreme';

export type GpuVendor = 'nvidia' | 'amd' | 'intel' | 'apple' | 'qualcomm' | 'arm' | 'software' | 'unknown';
export type GpuFormFactor = 'discrete' | 'laptop' | 'integrated' | 'software' | 'unknown';
export type VramDetectionSource = 'parsed' | 'database' | 'estimated' | 'user_override';

export interface QualityPresetSpec {
  tier: RenderQualityTier;
  label: string;
  shortLabel: string;
  badge: string;
  description: string;
  minVramGb: number;
  sampleCount: 1 | 4;
  enableGtao: boolean;
  enableBloom: boolean;
  csmEnabled: boolean;
  csmSize: 1024 | 2048;
  maxDpr: number;
  particleCount: ParticleDensityTier;
  sweSubsteps: number;
  sweCoupledSubsteps: number;
  lbmSubsteps: number;
  lbmCoupledSubsteps: number;
}

export interface GpuHardwareProfile {
  vendor: GpuVendor;
  vendorLabel: string;
  rawVendor: string;
  architecture: string;
  architectureLabel: string;
  rawDescription: string;
  webglRenderer: string;
  webglVendor: string;
  modelName: string;
  series: string;
  formFactor: GpuFormFactor;
  vramGb: number;
  vramSource: VramDetectionSource;
  vramVariantsGb?: readonly number[];
  computeScore: number; // 0..100 normalized GPU tier score
  recommendedTier: RenderQualityTier;
  recommendationReason: string;
  isFallbackAdapter: boolean;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxTextureDimension2D: number;
  timestampQuerySupported: boolean;
  float32FilterableSupported: boolean;
}

export interface TerrainPickResult {
  x: number;
  y: number;
  z: number;
  ix: number;
  iz: number;
  lat: number;
  lon: number;
}

export interface CameraPreset {
  id: 'overview' | 'dogenzaka' | 'hachiko' | 'shibuya_river';
  label: string;
  target: [number, number, number];
  distance: number;
  yaw: number;
  pitch: number;
}

export interface SweSimConfig {
  running: boolean;
  speedMultiplier: 1 | 5 | 20;
  substepsPerFrame: number;
  rainPreset: RainPresetId;
  customRainMmh: number;
  simTimeSec: number;
  currentRainMmh: number;
  waterRenderMode: WaterRenderMode;
}

export type ParticleDensityTier = 100000 | 250000 | 500000 | 1000000;
export type ParticleFieldMode = 'wind' | 'water';

export interface ParticleSystemConfig {
  enabled: boolean;
  count: ParticleDensityTier;
  fieldMode: ParticleFieldMode;
  trailNodes: number;
  vramBytes: number;
}

export interface LbmWindConfig {
  running: boolean;
  substepsPerFrame: number; // 4 - 8
  windSpeedMs: number; // 5 - 40 m/s
  windDirectionDeg: number; // 0 - 360 deg (meteorological: 0=N, 90=E, 180=S, 270=W)
  sliceHeightM: number; // 2 - 200 m AGL
  visualMode: 'speed' | 'vorticity';
  sliceOpacity: number; // 0.35 - 0.95
  sliceEnabled: boolean; // toggle horizontal LBM slice overlay
  totalSteps: number;
  particleCount: ParticleDensityTier;
  particlesEnabled: boolean;
}

export interface PassTelemetry {
  fps: number;
  frameMs: number;
  sweComputeMs: number;
  lbmComputeMs: number;
  particleComputeMs: number;
  renderMs: number;
  shadowMs?: number;
  postMs?: number;
  timestampQuerySupported: boolean;
}

// ============================================================================
// 5. What-If Spatial Editing, Stats, Baseline A/B & Hydro Profile Types
// ============================================================================

export type BuildingEditMode = 'build' | 'demolish';

export interface WhatIfToolParams {
  floodwallHeightM: number; // 0.5 - 5.0 m
  floodwallWidthM: number; // 4.0 - 12.0 m
  buildingMode: BuildingEditMode;
  buildingWidthM: number; // 20 - 80 m
  buildingDepthM: number; // 20 - 80 m
  buildingHeightM: number; // 30 - 250 m
  spongeRadiusM: number; // 20 - 120 m
  spongeInfilMmh: number; // 40 - 200 mm/h
  pumpRadiusM: number; // 20 - 80 m
  pumpDrainMmh: number; // 150 - 600 mm/h
}

export const DEFAULT_WHATIF_PARAMS: WhatIfToolParams = {
  floodwallHeightM: 2.0,
  floodwallWidthM: 6.0,
  buildingMode: 'build',
  buildingWidthM: 40,
  buildingDepthM: 40,
  buildingHeightM: 120,
  spongeRadiusM: 50,
  spongeInfilMmh: 120,
  pumpRadiusM: 42,
  pumpDrainMmh: 380,
};

export interface FloodwallOperation {
  kind: 'floodwall';
  id: number;
  points: [number, number][]; // world [x, z] polyline vertices
  heightM: number;
  widthM: number;
}

export interface BuildTowerOperation {
  kind: 'build_tower';
  id: number;
  x: number;
  z: number;
  baseElev: number;
  widthM: number;
  depthM: number;
  heightM: number;
}

export interface DemolishBuildingOperation {
  kind: 'demolish_bldg';
  id: number;
  bldgId: number;
  name: string;
  x: number;
  z: number;
}

export interface SpongeStrokeOperation {
  kind: 'sponge';
  id: number;
  points: [number, number][]; // stroke samples [x, z]
  radiusM: number;
  deltaIMmh: number;
}

export interface PumpStationOperation {
  kind: 'pump';
  id: number;
  x: number;
  z: number;
  baseElev: number;
  radiusM: number;
  deltaDMmh: number;
}

export type WhatIfOperation =
  | FloodwallOperation
  | BuildTowerOperation
  | DemolishBuildingOperation
  | SpongeStrokeOperation
  | PumpStationOperation;

export interface WhatIfSummary {
  totalOps: number;
  floodwallCount: number;
  builtTowerCount: number;
  demolishedCount: number;
  spongeStrokeCount: number;
  pumpStationCount: number;
}

export interface PoiFloodStatus {
  poi: ShibuyaPoi;
  depthM: number;
  maxDepthM: number;
  speedMs: number;
  riskLevel: 0 | 1 | 2 | 3 | 4; // 0=dry, 1=0.05..0.2, 2=0.2..0.5, 3=0.5..1.0, 4>=1.0
}

export interface BaselineSnapshot {
  capturedAtSimTimeSec: number;
  rainPreset: RainPresetId;
  customRainMmh: number;
  stats: SimStats;
}

export interface ProfileSegment {
  startX: number;
  startZ: number;
  endX: number;
  endZ: number;
  lengthM: number;
}

export interface ProfileSamplePoint {
  distM: number;
  x: number;
  z: number;
  bedElevM: number;
  waterDepthM: number;
  waterSurfaceM: number;
  speedMs: number;
  wallHeightM: number;
}

export interface ProfileLineData {
  segment: ProfileSegment;
  samples: ProfileSamplePoint[];
  maxDepthM: number;
  maxSpeedMs: number;
  minElevM: number;
  maxElevM: number;
}

// ============================================================================
// 6. PLATEAU Official Truth Validation, Split-Screen Curtain & Story Mode
// ============================================================================

export interface TruthValidationMetrics {
  hasTruthData: boolean;
  thresholdM: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  csi: number; // Critical Success Index (IoU) = TP / (TP + FP + FN)
  pod: number; // Probability of Detection (Hit Rate) = TP / (TP + FN)
  far: number; // False Alarm Ratio = FP / (TP + FP)
  rmseM: number; // Root Mean Square Error (m) over union wet open-ground cells
  biasM: number; // Mean Depth Bias (sim - truth) in meters
  simWetAreaM2: number;
  truthWetAreaM2: number;
}

export interface CurtainState {
  mode: CurtainMode;
  splitX: number; // normalized screen X in [0.05, 0.95]
}

export interface StoryModeState {
  active: boolean;
  paused: boolean;
  actIndex: number; // 0..4
  totalActs: number; // 5
  actTitle: string;
  subtitle: string;
  badge: string;
  elapsedSec: number;
  totalDurationSec: number;
  actProgress: number; // 0..1
}
