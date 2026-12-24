// Shibuya-4D WebGPU — Ultra Zero-Copy Physical, Scientific, Truth Heatmap & Split-Screen Curtain Water Shader
// - 1024x1024 water mesh aligned with 1024x1024 terrain mesh (zero Z-fighting at 2048^2 1.0m/px)
// - Linear HDR output (rgba16float) with CSM soft shadows, Beer-Lambert optical absorption,
//   Fresnel sky reflection, HDR solar glints, rapids foam, and scientific ramps
// - Comparison overlays:
//     * Spatial Agreement Error Heatmap (Green = Hit/TP, Red = Miss/FN, Orange = Over/FP)
//     * 3D Split-Screen Curtain Mode A: Left = Baseline (before What-If) | Right = Live What-If SWE
//     * 3D Split-Screen Curtain Mode B: Left = Self-Developed SWE max_h | Right = PLATEAU 13113 Official Truth

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  lightViewProj0: mat4x4<f32>,
  lightViewProj1: mat4x4<f32>,
  cameraPos: vec4<f32>,     // xyz = eye ENU, w = timeSec
  sunDir: vec4<f32>,        // xyz = normalized active light dir, w = basemapBlend
  sunColor: vec4<f32>,      // rgb = linear HDR directional light, w = sunElevation
  skyColor: vec4<f32>,      // rgb = linear HDR sky ambient, w = nightFactor
  terrainInfo: vec4<f32>,   // x = minElev, y = maxElev, z = worldSize, w = gridSize
  hoverPos: vec4<f32>,      // xyz = picked terrain ENU, w = hoverRadius
  fogColor: vec4<f32>,      // rgb = linear HDR fog/horizon color, w = fogDensity
  shadowParams: vec4<f32>,  // x = shadowMapSize (2048), y = shadowStrength, z = cascade0HalfExtent, w = qualityFlag
  curtainParams: vec4<f32>, // x = splitX [0..1], y = curtainMode, z = viewportWidthPx, w = truthHeatmap
};

struct WaterUniforms {
  renderMode: u32,        // 0 = optical, 1 = depth_ramp, 2 = velocity_ramp
  curtainMode: u32,       // 0 = off, 1 = baseline_vs_whatif, 2 = swe_vs_truth
  truthHeatmap: u32,      // 0 = off, 1 = spatial agreement error heatmap overlay
  useMaxH: u32,           // 1 = use sweState.w (max_h) for truth validation & Mode B left
  simTimeSec: f32,
  depthThreshold: f32,    // 0.015 m smooth wet/dry reveal threshold
  foamThreshold: f32,     // 1.2 m/s white rapids foam onset
  splitX: f32,            // normalized screen X [0.05..0.95]
  viewportWidthPx: f32,   // framebuffer width in pixels
  truthThreshold: f32,    // 0.05 m wet classification threshold for TP/FP/FN
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<uniform> water: WaterUniforms;
@group(0) @binding(2) var<storage, read> dem: array<f32>;
@group(0) @binding(3) var<storage, read> sweState: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bldgMask: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> editLayer: array<vec4<f32>>;
@group(0) @binding(6) var csmShadowTex: texture_depth_2d_array;
@group(0) @binding(7) var csmSampler: sampler_comparison;
@group(0) @binding(8) var<storage, read> baselineDepth: array<f32>;
@group(0) @binding(9) var<storage, read> hazardTruth: array<f32>;

const MESH_CELLS: u32 = 1024u;
const MESH_VERTS: u32 = 1025u;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) uv: vec2<f32>,
};

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn getGridSizeU() -> u32 {
  return max(1u, u32(round(scene.terrainInfo.w)));
}

fn getGridSizeI() -> i32 {
  return i32(getGridSizeU());
}

fn clampIdx(ix: i32, iz: i32) -> u32 {
  let gI = getGridSizeI();
  let cx = u32(clamp(ix, 0, gI - 1));
  let cz = u32(clamp(iz, 0, gI - 1));
  return cz * u32(gI) + cx;
}

fn isSolidCell(idx: u32) -> bool {
  let bldgId = bldgMask[idx].y;
  let deltaBldgH = editLayer[idx].w;
  return (bldgId > 0.5 && deltaBldgH >= -0.5) || (deltaBldgH > 0.5);
}

fn isOriginalBldgCell(idx: u32) -> bool {
  return bldgMask[idx].y > 0.5;
}

fn fetchDem(ix: i32, iz: i32) -> f32 {
  return dem[clampIdx(ix, iz)];
}

fn fetchDepthLive(ix: i32, iz: i32) -> f32 {
  let idx = clampIdx(ix, iz);
  if (isSolidCell(idx)) {
    return 0.0;
  }
  return max(0.0, sweState[idx].x);
}

fn fetchDepthMaxH(ix: i32, iz: i32) -> f32 {
  let idx = clampIdx(ix, iz);
  if (isSolidCell(idx)) {
    return 0.0;
  }
  let s = sweState[idx];
  return max(0.0, max(s.x, s.w));
}

fn fetchDepthBaseline(ix: i32, iz: i32) -> f32 {
  let idx = clampIdx(ix, iz);
  if (isOriginalBldgCell(idx)) {
    return 0.0;
  }
  return max(0.0, baselineDepth[idx]);
}

fn fetchDepthTruth(ix: i32, iz: i32) -> f32 {
  let idx = clampIdx(ix, iz);
  if (isSolidCell(idx)) {
    return 0.0;
  }
  return max(0.0, hazardTruth[idx]);
}

fn sampleDemBilinear(uv: vec2<f32>) -> f32 {
  let gF = scene.terrainInfo.w;
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let h00 = fetchDem(x0, z0);
  let h10 = fetchDem(x0 + 1, z0);
  let h01 = fetchDem(x0, z0 + 1);
  let h11 = fetchDem(x0 + 1, z0 + 1);
  return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

fn fetchCellHydro(ix: i32, iz: i32) -> vec4<f32> {
  let idx = clampIdx(ix, iz);
  if (isSolidCell(idx)) {
    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
  }
  let s = sweState[idx];
  let h = max(0.0, s.x);
  let maxH = max(h, max(0.0, s.w));
  let qxW = select(0.0, sweState[clampIdx(ix - 1, iz)].y, ix > 0);
  let qyN = select(0.0, sweState[clampIdx(ix, iz - 1)].z, iz > 0);
  let qxC = 0.5 * (s.y + qxW);
  let qyC = 0.5 * (s.z + qyN);
  return vec4<f32>(h, qxC, qyC, maxH);
}

fn sampleHydroBilinear(uv: vec2<f32>) -> vec4<f32> {
  let gF = scene.terrainInfo.w;
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let c00 = fetchCellHydro(x0, z0);
  let c10 = fetchCellHydro(x0 + 1, z0);
  let c01 = fetchCellHydro(x0, z0 + 1);
  let c11 = fetchCellHydro(x0 + 1, z0 + 1);

  let w00 = select(0.0, (1.0 - tx) * (1.0 - tz), c00.x >= 0.0);
  let w10 = select(0.0, tx * (1.0 - tz), c10.x >= 0.0);
  let w01 = select(0.0, (1.0 - tx) * tz, c01.x >= 0.0);
  let w11 = select(0.0, tx * tz, c11.x >= 0.0);

  let wSum = w00 + w10 + w01 + w11;
  if (wSum < 1e-4) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return (c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / wSum;
}

fn sampleScalarFieldBilinear(uv: vec2<f32>, useTruth: bool) -> f32 {
  let gF = scene.terrainInfo.w;
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let i00 = clampIdx(x0, z0);
  let i10 = clampIdx(x0 + 1, z0);
  let i01 = clampIdx(x0, z0 + 1);
  let i11 = clampIdx(x0 + 1, z0 + 1);

  var s00: bool;
  var s10: bool;
  var s01: bool;
  var s11: bool;
  var v00: f32;
  var v10: f32;
  var v01: f32;
  var v11: f32;

  if (useTruth) {
    s00 = isSolidCell(i00);
    s10 = isSolidCell(i10);
    s01 = isSolidCell(i01);
    s11 = isSolidCell(i11);
    v00 = max(0.0, hazardTruth[i00]);
    v10 = max(0.0, hazardTruth[i10]);
    v01 = max(0.0, hazardTruth[i01]);
    v11 = max(0.0, hazardTruth[i11]);
  } else {
    s00 = isOriginalBldgCell(i00);
    s10 = isOriginalBldgCell(i10);
    s01 = isOriginalBldgCell(i01);
    s11 = isOriginalBldgCell(i11);
    v00 = max(0.0, baselineDepth[i00]);
    v10 = max(0.0, baselineDepth[i10]);
    v01 = max(0.0, baselineDepth[i01]);
    v11 = max(0.0, baselineDepth[i11]);
  }

  let w00 = select((1.0 - tx) * (1.0 - tz), 0.0, s00);
  let w10 = select(tx * (1.0 - tz), 0.0, s10);
  let w01 = select((1.0 - tx) * tz, 0.0, s01);
  let w11 = select(tx * tz, 0.0, s11);
  let wSum = w00 + w10 + w01 + w11;
  if (wSum < 1e-4) {
    return 0.0;
  }
  return (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) / wSum;
}

fn sampleWaterSurfaceNormal(uv: vec2<f32>, centerEta: f32) -> vec3<f32> {
  let gF = scene.terrainInfo.w;
  let gMax = gF - 1.0;
  let gx = i32(clamp(floor(uv.x * gF), 0.0, gMax));
  let gz = i32(clamp(floor(uv.y * gF), 0.0, gMax));

  let iL = clampIdx(gx - 1, gz);
  let iR = clampIdx(gx + 1, gz);
  let iN = clampIdx(gx, gz - 1);
  let iS = clampIdx(gx, gz + 1);

  let eL = select(dem[iL] + max(0.0, sweState[iL].x), centerEta, isSolidCell(iL));
  let eR = select(dem[iR] + max(0.0, sweState[iR].x), centerEta, isSolidCell(iR));
  let eN = select(dem[iN] + max(0.0, sweState[iN].x), centerEta, isSolidCell(iN));
  let eS = select(dem[iS] + max(0.0, sweState[iS].x), centerEta, isSolidCell(iS));

  let twoDx = 2.0 * (scene.terrainInfo.z / gF);
  let dEdx = clamp((eR - eL) / twoDx, -0.6, 0.6);
  let dEdz = clamp((eS - eN) / twoDx, -0.6, 0.6);
  return normalize(vec3<f32>(-dEdx, 1.0, -dEdz));
}

fn sampleCascadeWater(lightClip: vec4<f32>, layer: i32, bias: f32) -> f32 {
  let ndc = lightClip.xyz / lightClip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let z = ndc.z - bias;
  if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || z <= 0.0 || z >= 1.0) {
    return 1.0;
  }
  let texel = 1.0 / max(scene.shadowParams.x, 512.0);
  var sum = textureSampleCompareLevel(csmShadowTex, csmSampler, uv, layer, z) * 2.0;
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>(-1.0, 0.0) * texel, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 1.0, 0.0) * texel, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 0.0,-1.0) * texel, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 0.0, 1.0) * texel, layer, z);
  return sum / 6.0;
}

fn sampleWaterShadow(worldPos: vec3<f32>) -> f32 {
  let wp = worldPos + vec3<f32>(0.0, 0.25, 0.0);
  let clip0 = scene.lightViewProj0 * vec4<f32>(wp, 1.0);
  let ndc0 = clip0.xyz / clip0.w;
  let edge0 = max(abs(ndc0.x), abs(ndc0.y));
  if (edge0 < 0.90) {
    return sampleCascadeWater(clip0, 0, 0.0007);
  }
  let clip1 = scene.lightViewProj1 * vec4<f32>(wp, 1.0);
  return sampleCascadeWater(clip1, 1, 0.0014);
}

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn valueNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbmFoam(p: vec2<f32>) -> f32 {
  var v = 0.0;
  var amp = 0.55;
  var pos = p;
  for (var i = 0; i < 3; i = i + 1) {
    v += amp * valueNoise(pos);
    pos = pos * 2.07 + vec2<f32>(17.3, 9.1);
    amp *= 0.48;
  }
  return v;
}

fn depthRampColor(h: f32) -> vec3<f32> {
  let c1 = srgbToLinear(vec3<f32>(0.14, 0.90, 0.98));
  let c2 = srgbToLinear(vec3<f32>(0.16, 0.48, 0.98));
  let c3 = srgbToLinear(vec3<f32>(0.99, 0.62, 0.12));
  let c4 = srgbToLinear(vec3<f32>(0.96, 0.16, 0.22));
  let c5 = srgbToLinear(vec3<f32>(0.76, 0.05, 0.38));

  if (h < 0.20) {
    return mix(c1, c2, clamp((h - 0.015) / 0.185, 0.0, 1.0));
  } else if (h < 0.50) {
    return mix(c2, c3, (h - 0.20) / 0.30);
  } else if (h < 1.00) {
    return mix(c3, c4, (h - 0.50) / 0.50);
  } else {
    return mix(c4, c5, clamp((h - 1.00) / 1.00, 0.0, 1.0));
  }
}

fn velocityRampColor(speed: f32) -> vec3<f32> {
  let t = clamp(speed / 2.2, 0.0, 1.0);
  let v0 = srgbToLinear(vec3<f32>(0.08, 0.36, 0.78));
  let v1 = srgbToLinear(vec3<f32>(0.04, 0.82, 0.92));
  let v2 = srgbToLinear(vec3<f32>(0.22, 0.94, 0.42));
  let v3 = srgbToLinear(vec3<f32>(0.99, 0.86, 0.12));
  let v4 = srgbToLinear(vec3<f32>(0.99, 0.20, 0.16));

  if (t < 0.25) {
    return mix(v0, v1, t * 4.0);
  } else if (t < 0.50) {
    return mix(v1, v2, (t - 0.25) * 4.0);
  } else if (t < 0.75) {
    return mix(v2, v3, (t - 0.50) * 4.0);
  } else {
    return mix(v3, v4, (t - 0.75) * 4.0);
  }
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  let vx = vid % MESH_VERTS;
  let vz = vid / MESH_VERTS;

  let u = f32(vx) / f32(MESH_CELLS);
  let v = f32(vz) / f32(MESH_CELLS);
  let uv = vec2<f32>(u, v);

  let worldSize = scene.terrainInfo.z;
  let halfWorld = worldSize * 0.5;
  let gF = scene.terrainInfo.w;
  let gMax = gF - 1.0;

  let worldX = -halfWorld + u * worldSize;
  let worldZ = -halfWorld + v * worldSize;
  let terrainY = sampleDemBilinear(uv);

  let gx = i32(clamp(floor(u * gF), 0.0, gMax));
  let gz = i32(clamp(floor(v * gF), 0.0, gMax));

  var hVert = 0.0;

  if (water.curtainMode == 0u && water.truthHeatmap == 0u) {
    let h00 = fetchDepthLive(gx, gz);
    let h10 = fetchDepthLive(gx + 1, gz);
    let h01 = fetchDepthLive(gx, gz + 1);
    let h11 = fetchDepthLive(gx + 1, gz + 1);
    hVert = max(max(h00, h10), max(h01, h11));
  } else if (water.curtainMode == 0u && water.truthHeatmap != 0u) {
    // Error heatmap sits cleanly over terrain covering both SWE max_h and PLATEAU truth extents
    let s00 = max(fetchDepthMaxH(gx, gz), fetchDepthTruth(gx, gz));
    let s10 = max(fetchDepthMaxH(gx + 1, gz), fetchDepthTruth(gx + 1, gz));
    let s01 = max(fetchDepthMaxH(gx, gz + 1), fetchDepthTruth(gx, gz + 1));
    let s11 = max(fetchDepthMaxH(gx + 1, gz + 1), fetchDepthTruth(gx + 1, gz + 1));
    hVert = min(max(max(s00, s10), max(s01, s11)) * 0.35 + 0.08, 0.45);
  } else {
    // Split-Screen Curtain Mode A (Baseline vs What-If) or Mode B (SWE vs PLATEAU Truth)
    let probeClip = scene.viewProj * vec4<f32>(worldX, terrainY, worldZ, 1.0);
    let vScreenU = (probeClip.x / max(abs(probeClip.w), 1e-4)) * 0.5 + 0.5;
    let isLeft = vScreenU < water.splitX;
    if (water.curtainMode == 1u) {
      if (isLeft) {
        hVert = max(
          max(fetchDepthBaseline(gx, gz), fetchDepthBaseline(gx + 1, gz)),
          max(fetchDepthBaseline(gx, gz + 1), fetchDepthBaseline(gx + 1, gz + 1)),
        );
      } else {
        hVert = max(
          max(fetchDepthLive(gx, gz), fetchDepthLive(gx + 1, gz)),
          max(fetchDepthLive(gx, gz + 1), fetchDepthLive(gx + 1, gz + 1)),
        );
      }
    } else {
      if (isLeft) {
        hVert = max(
          max(fetchDepthMaxH(gx, gz), fetchDepthMaxH(gx + 1, gz)),
          max(fetchDepthMaxH(gx, gz + 1), fetchDepthMaxH(gx + 1, gz + 1)),
        );
      } else {
        hVert = max(
          max(fetchDepthTruth(gx, gz), fetchDepthTruth(gx + 1, gz)),
          max(fetchDepthTruth(gx, gz + 1), fetchDepthTruth(gx + 1, gz + 1)),
        );
      }
    }
  }

  let worldY = terrainY + hVert + 0.04;

  var out: VertexOut;
  out.worldPos = vec3<f32>(worldX, worldY, worldZ);
  out.uv = uv;
  out.clipPos = scene.viewProj * vec4<f32>(out.worldPos, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Sample all needed fields and compute derivatives in uniform control flow FIRST
  let hydro = sampleHydroBilinear(in.uv);
  let screenU = in.clipPos.x / max(water.viewportWidthPx, 1.0);
  let isLeft = screenU < water.splitX;

  var h = hydro.x;
  var velRaw = vec2<f32>(hydro.y, hydro.z) / max(hydro.x, 0.06);
  var isStaticReferenceSide = false;

  if (water.curtainMode == 1u && isLeft) {
    // Curtain Mode A Left: Frozen Baseline Depth (Before What-If)
    h = sampleScalarFieldBilinear(in.uv, false);
    velRaw = vec2<f32>(0.0, 0.0);
    isStaticReferenceSide = true;
  } else if (water.curtainMode == 2u) {
    if (isLeft) {
      // Curtain Mode B Left: Self-Developed WebGPU SWE max_h
      h = select(hydro.x, hydro.w, water.useMaxH != 0u);
    } else {
      // Curtain Mode B Right: Official Project PLATEAU 13113 Hazard Truth
      h = sampleScalarFieldBilinear(in.uv, true);
      velRaw = vec2<f32>(0.0, 0.0);
      isStaticReferenceSide = true;
    }
  }

  let simMaxH = hydro.w;
  let truthH = select(0.0, sampleScalarFieldBilinear(in.uv, true), water.truthHeatmap != 0u);

  let contourCoord = select(h / 0.25, max(simMaxH, truthH) / 0.50, water.curtainMode == 0u && water.truthHeatmap != 0u);
  let contourFw = max(fwidth(contourCoord), 1e-4);

  let animT = scene.cameraPos.w;
  let basemapBlend = clamp(scene.sunDir.w, 0.0, 1.0);
  let nightFactor = clamp(scene.skyColor.w, 0.0, 1.0);
  let baseN = sampleWaterSurfaceNormal(in.uv, in.worldPos.y);
  let L = normalize(scene.sunDir.xyz);
  let V = normalize(scene.cameraPos.xyz - in.worldPos);
  let shadowVis = mix(1.0, sampleWaterShadow(in.worldPos), scene.shadowParams.y);

  // ==========================================================================
  // Spatial Agreement Error Heatmap Overlay (Green=TP, Red=FN, Orange=FP)
  // ==========================================================================
  if (water.curtainMode == 0u && water.truthHeatmap != 0u) {
    let thresh = water.truthThreshold;
    let simWet = simMaxH >= thresh;
    let truthWet = truthH >= thresh;

    if (!simWet && !truthWet) {
      discard;
    }

    var hmColor: vec3<f32>;
    var hmAlpha: f32;
    let ndl = max(dot(baseN, L), 0.0);
    let shade = 0.68 + 0.42 * ndl * shadowVis;

    if (simWet && truthWet) {
      // True Positive (TP / 吻合): Emerald green -> bright mint where depth residual is small
      let absErr = abs(simMaxH - truthH);
      let tightAgree = 1.0 - smoothstep(0.05, 0.75, absErr);
      let cTight = srgbToLinear(vec3<f32>(0.06, 0.92, 0.56));
      let cLoose = srgbToLinear(vec3<f32>(0.34, 0.78, 0.24));
      hmColor = mix(cLoose, cTight, tightAgree) * shade;
      hmAlpha = mix(0.62, 0.84, smoothstep(thresh, thresh + 0.45, max(simMaxH, truthH)));
    } else if (!simWet && truthWet) {
      // False Negative (FN / 漏报): Crimson red (PLATEAU predicts flooded, SWE dry)
      let pulse = 0.88 + 0.12 * sin(animT * 3.2);
      let cMissShallow = srgbToLinear(vec3<f32>(0.96, 0.24, 0.24));
      let cMissDeep = srgbToLinear(vec3<f32>(0.82, 0.06, 0.16));
      hmColor = mix(cMissShallow, cMissDeep, smoothstep(0.10, 1.20, truthH)) * shade * pulse;
      hmAlpha = mix(0.58, 0.86, smoothstep(thresh, thresh + 0.45, truthH));
    } else {
      // False Positive (FP / 过报): Vivid amber-orange (SWE predicts flooded, PLATEAU dry)
      let cOverShallow = srgbToLinear(vec3<f32>(1.00, 0.66, 0.12));
      let cOverDeep = srgbToLinear(vec3<f32>(0.96, 0.40, 0.06));
      hmColor = mix(cOverShallow, cOverDeep, smoothstep(0.10, 0.80, simMaxH)) * shade;
      hmAlpha = mix(0.54, 0.82, smoothstep(thresh, thresh + 0.35, simMaxH));
    }

    // Subtle 0.5m depth contour lines for scientific readability
    let distInt = abs(fract(contourCoord - 0.5) - 0.5);
    let isoLine = 1.0 - smoothstep(0.0, contourFw * 1.2, distInt);
    hmColor = mix(hmColor, vec3<f32>(1.05, 1.05, 1.05), isoLine * 0.24);

    let viewDist = length(scene.cameraPos.xyz - in.worldPos);
    let fogFactor = 1.0 - exp(-pow(viewDist * scene.fogColor.w, 1.65));
    hmColor = mix(hmColor, scene.fogColor.rgb, clamp(fogFactor, 0.0, 0.85));
    return vec4<f32>(hmColor, hmAlpha);
  }

  // ==========================================================================
  // Standard / Split-Screen Curtain Water Surface Rendering
  // ==========================================================================
  let hThresh = water.depthThreshold;
  if (h <= hThresh) {
    discard;
  }

  let edgeAlpha = smoothstep(hThresh, hThresh + 0.045, h);
  let rawSpeed = length(velRaw);
  let speed = min(rawSpeed, 10.0);
  let velDir = select(vec2<f32>(0.707, 0.707), velRaw / max(rawSpeed, 1e-4), rawSpeed > 0.04);

  // In velocity_ramp mode, static reference sides (Baseline / PLATEAU Truth) fall back cleanly to depth_ramp
  let effectiveMode = select(water.renderMode, 1u, isStaticReferenceSide && water.renderMode == 2u);

  var color = vec3<f32>(0.0);
  var alpha = 0.0;

  if (effectiveMode == 0u) {
    let pWorld = in.worldPos.xz;
    let flowShift = velDir * animT * (1.2 + min(speed, 3.5) * 1.4);
    let perpDir = vec2<f32>(-velDir.y, velDir.x);

    let w1 = sin(dot(pWorld - flowShift, velDir) * 1.65 + sin(dot(pWorld, perpDir) * 0.45) * 1.2);
    let w2 = cos(dot(pWorld + flowShift * 0.55, perpDir) * 2.15 + animT * 2.6);
    let w3 = sin(pWorld.x * 0.85 - pWorld.y * 0.72 + animT * 2.1);

    let rippleAmp = (0.045 + min(speed, 2.5) * 0.048) * smoothstep(0.015, 0.12, h);
    let N = normalize(
      baseN + vec3<f32>(
        (w1 * velDir.x + w2 * perpDir.x + w3 * 0.4) * rippleAmp,
        0.0,
        (w1 * velDir.y + w2 * perpDir.y - w3 * 0.4) * rippleAmp,
      ),
    );
    let H = normalize(L + V);

    let sigma = mix(vec3<f32>(2.15, 0.52, 0.20), vec3<f32>(1.85, 0.72, 0.44), basemapBlend);
    let transmittance = exp(-sigma * h * 1.45);
    // Give PLATEAU official truth side a subtle violet-indigo tint in optical mode so sides are unmistakably distinct
    let isTruthOptical = water.curtainMode == 2u && !isLeft;
    let shallowBase = mix(vec3<f32>(0.18, 0.88, 1.00), vec3<f32>(0.24, 0.62, 0.72), basemapBlend);
    let deepBase = mix(vec3<f32>(0.03, 0.25, 0.52), vec3<f32>(0.04, 0.18, 0.30), basemapBlend);
    let shallowCol = srgbToLinear(select(shallowBase, vec3<f32>(0.42, 0.76, 1.00), isTruthOptical));
    let deepCol = srgbToLinear(select(deepBase, vec3<f32>(0.14, 0.12, 0.52), isTruthOptical));
    var bodyCol = mix(deepCol, shallowCol, transmittance);

    let ndl = max(dot(N, L), 0.0);
    let waterLight = scene.skyColor.rgb * 0.55 + vec3<f32>(0.10, 0.16, 0.24) * (1.0 - nightFactor * 0.4) + scene.sunColor.rgb * ndl * shadowVis * 0.95;
    bodyCol *= waterLight;

    let ndv = clamp(dot(N, V), 0.0, 1.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 4.4);
    let skyReflDay = srgbToLinear(mix(vec3<f32>(0.24, 0.66, 0.96), vec3<f32>(0.64, 0.82, 0.98), basemapBlend));
    let skyReflNight = vec3<f32>(0.05, 0.16, 0.34);
    let skyRefl = mix(skyReflDay, skyReflNight, nightFactor);

    let specSharp = pow(max(dot(N, H), 0.0), 140.0) * 2.8 * shadowVis;
    let specBroad = pow(max(dot(N, H), 0.0), 22.0) * 0.35 * shadowVis;

    color = mix(bodyCol, skyRefl, clamp(fresnel * 0.68, 0.0, 0.80));
    color += scene.sunColor.rgb * (specSharp + specBroad);

    let shorelineRim = (1.0 - smoothstep(0.015, 0.06, h)) * 0.30;
    color += vec3<f32>(0.16, 0.85, 1.10) * shorelineRim * (0.55 + 0.45 * shadowVis);

    let speedMask = smoothstep(water.foamThreshold * 0.75, water.foamThreshold * 1.75, speed);
    let foamUV = vec2<f32>(
      dot(pWorld, velDir) * 0.24 - animT * (1.0 + speed * 0.38),
      dot(pWorld, perpDir) * 0.55,
    );
    let foamTex = fbmFoam(foamUV);
    let foam = clamp(speedMask * smoothstep(0.24, 0.70, foamTex) * smoothstep(0.02, 0.08, h), 0.0, 0.94);
    let foamCol = vec3<f32>(0.78, 0.94, 1.05) * (0.45 + 0.55 * shadowVis * (1.0 - nightFactor * 0.5));
    color = mix(color, foamCol, foam);

    let depthOpacity = clamp(1.0 - exp(-h * 4.4) * 0.58, 0.42, 0.95);
    alpha = edgeAlpha * clamp(max(depthOpacity, fresnel * 0.74) + foam * 0.28, 0.0, 0.96);
  } else if (effectiveMode == 1u) {
    let ramp = depthRampColor(h);
    let ndl = max(dot(baseN, L), 0.0);
    let H = normalize(L + V);
    let spec = pow(max(dot(baseN, H), 0.0), 42.0) * 0.28 * shadowVis;

    let distInt = abs(fract(contourCoord - 0.5) - 0.5);
    let isoLine = (1.0 - smoothstep(0.0, contourFw * 1.25, distInt)) * smoothstep(0.18, 0.26, h);

    color = ramp * (0.72 + 0.42 * ndl * shadowVis) + vec3<f32>(spec);
    color = mix(color, vec3<f32>(1.1, 1.1, 1.1), isoLine * 0.36);
    alpha = edgeAlpha * mix(0.66, 0.92, clamp(h / 0.75, 0.0, 1.0));
  } else {
    let ramp = velocityRampColor(speed);
    let ndl = max(dot(baseN, L), 0.0);

    let pWorld = in.worldPos.xz;
    let along = dot(pWorld, velDir) * 0.28 - animT * (1.2 + min(speed, 4.0) * 1.3);
    let across = dot(pWorld, vec2<f32>(-velDir.y, velDir.x)) * 0.65;
    let streak = smoothstep(0.62, 0.95, sin(along * 3.14159) * 0.5 + 0.5) *
                 smoothstep(0.35, 0.85, valueNoise(vec2<f32>(along * 0.45, across)));
    let streakWeight = smoothstep(0.22, 0.95, speed) * 0.45;

    color = ramp * (0.74 + 0.38 * ndl * shadowVis) + vec3<f32>(1.05, 1.12, 1.20) * streak * streakWeight;
    alpha = edgeAlpha * mix(0.64, 0.93, clamp(speed / 1.4, 0.0, 1.0));
  }

  let viewDist = length(scene.cameraPos.xyz - in.worldPos);
  let fogFactor = 1.0 - exp(-pow(viewDist * scene.fogColor.w, 1.65));
  color = mix(color, scene.fogColor.rgb, clamp(fogFactor, 0.0, 0.88));

  return vec4<f32>(color, alpha);
}
