// Shibuya-4D WebGPU — Ultra Flagship Terrain Render Shader
// - 1024x1024 fine GPU DEM-displaced terrain mesh (1.0m/px DEM)
// - 4096x4096 GPU mipmapped GSI orthophoto (0.5m/px, crosswalks razor-sharp)
// - 2-Cascade 2048^2 CSM PCF soft shadows + 24h dynamic sun/twilight/night lighting
// - Linear HDR output (rgba16float) for ACES Filmic + GTAO + Bloom post-processing
// - Full What-If surface overlays (Sponge City green zones, Pump ripples, Demolish footprints, Hover reticle)

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  lightViewProj0: mat4x4<f32>,
  lightViewProj1: mat4x4<f32>,
  cameraPos: vec4<f32>,    // xyz = eye ENU, w = timeSec
  sunDir: vec4<f32>,       // xyz = normalized active light dir, w = basemapBlend (0=cyber_dark, 1=gsi_ortho)
  sunColor: vec4<f32>,     // rgb = linear HDR directional light, w = sunElevation [-1..1]
  skyColor: vec4<f32>,     // rgb = linear HDR sky ambient, w = nightFactor [0..1]
  terrainInfo: vec4<f32>,  // x = minElev, y = maxElev, z = worldSize (2048), w = gridSize (2048)
  hoverPos: vec4<f32>,     // xyz = picked terrain ENU, w = hoverRadius
  fogColor: vec4<f32>,     // rgb = linear HDR fog/horizon color, w = fogDensity
  shadowParams: vec4<f32>, // x = shadowMapSize (2048), y = shadowStrength, z = cascade0HalfExtent, w = qualityFlag
  curtainParams: vec4<f32>, // x = splitX [0..1], y = curtainMode (0/1/2), z = viewportWidthPx, w = truthHeatmap
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<storage, read> dem: array<f32>;
@group(0) @binding(2) var<storage, read> surfaceParams: array<u32>;
@group(0) @binding(3) var orthoTex: texture_2d<f32>;
@group(0) @binding(4) var orthoSampler: sampler;
@group(0) @binding(5) var<storage, read> editLayer: array<vec4<f32>>;
@group(0) @binding(6) var csmShadowTex: texture_depth_2d_array;
@group(0) @binding(7) var csmSampler: sampler_comparison;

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

fn fetchDem(ix: i32, iz: i32) -> f32 {
  let gI = getGridSizeI();
  let gU = u32(gI);
  let cx = u32(clamp(ix, 0, gI - 1));
  let cz = u32(clamp(iz, 0, gI - 1));
  return dem[cz * gU + cx];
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

fn sampleEditBilinear(uv: vec2<f32>) -> vec4<f32> {
  let gF = scene.terrainInfo.w;
  let gU = getGridSizeU();
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = u32(floor(gx));
  let z0 = u32(floor(gz));
  let x1 = min(gU - 1u, x0 + 1u);
  let z1 = min(gU - 1u, z0 + 1u);
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let e00 = editLayer[z0 * gU + x0];
  let e10 = editLayer[z0 * gU + x1];
  let e01 = editLayer[z1 * gU + x0];
  let e11 = editLayer[z1 * gU + x1];
  return mix(mix(e00, e10, tx), mix(e01, e11, tx), tz);
}

fn sampleTerrainNormal(uv: vec2<f32>) -> vec3<f32> {
  let gF = scene.terrainInfo.w;
  let gMax = gF - 1.0;
  let gx = i32(clamp(floor(uv.x * gF), 0.0, gMax));
  let gz = i32(clamp(floor(uv.y * gF), 0.0, gMax));
  let hL = fetchDem(gx - 1, gz);
  let hR = fetchDem(gx + 1, gz);
  let hN = fetchDem(gx, gz - 1);
  let hS = fetchDem(gx, gz + 1);
  let twoDx = 2.0 * (scene.terrainInfo.z / gF);
  let dHdx = (hR - hL) / twoDx;
  let dHdz = (hS - hN) / twoDx;
  return normalize(vec3<f32>(-dHdx, 1.0, -dHdz));
}

fn sampleLanduseWeights(uv: vec2<f32>) -> vec4<f32> {
  let gF = scene.terrainInfo.w;
  let gU = getGridSizeU();
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = u32(floor(gx));
  let z0 = u32(floor(gz));
  let x1 = min(gU - 1u, x0 + 1u);
  let z1 = min(gU - 1u, z0 + 1u);
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let w00 = (1.0 - tx) * (1.0 - tz);
  let w10 = tx * (1.0 - tz);
  let w01 = (1.0 - tx) * tz;
  let w11 = tx * tz;

  let c00 = (surfaceParams[z0 * gU + x0] >> 24u) & 0xFFu;
  let c10 = (surfaceParams[z0 * gU + x1] >> 24u) & 0xFFu;
  let c01 = (surfaceParams[z1 * gU + x0] >> 24u) & 0xFFu;
  let c11 = (surfaceParams[z1 * gU + x1] >> 24u) & 0xFFu;

  var road = 0.0;
  var park = 0.0;
  var river = 0.0;

  if (c00 == 1u) { road += w00; } else if (c00 == 2u) { park += w00; } else if (c00 == 3u) { river += w00; }
  if (c10 == 1u) { road += w10; } else if (c10 == 2u) { park += w10; } else if (c10 == 3u) { river += w10; }
  if (c01 == 1u) { road += w01; } else if (c01 == 2u) { park += w01; } else if (c01 == 3u) { river += w01; }
  if (c11 == 1u) { road += w11; } else if (c11 == 2u) { park += w11; } else if (c11 == 3u) { river += w11; }

  return vec4<f32>(road, park, river, 0.0);
}

// ============================================================================
// 2-Cascade 2048^2 CSM PCF Soft Shadow Sampling
// ============================================================================
fn sampleCascadePcf(lightClip: vec4<f32>, layer: i32, bias: f32) -> f32 {
  let ndc = lightClip.xyz / lightClip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let z = ndc.z - bias;
  if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || z <= 0.0 || z >= 1.0) {
    return 1.0;
  }
  let texel = 1.0 / max(scene.shadowParams.x, 512.0);
  let spread = select(1.15, 1.45, layer == 0);

  // 9-tap soft PCF kernel (hardware bilinear comparison per tap)
  var sum = 0.0;
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>(-1.0, -1.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 0.0, -1.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 1.0, -1.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>(-1.0,  0.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv, layer, z) * 2.0;
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 1.0,  0.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>(-1.0,  1.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 0.0,  1.0) * texel * spread, layer, z);
  sum += textureSampleCompareLevel(csmShadowTex, csmSampler, uv + vec2<f32>( 1.0,  1.0) * texel * spread, layer, z);
  return sum / 10.0;
}

fn sampleCsmShadow(worldPos: vec3<f32>, N: vec3<f32>, L: vec3<f32>) -> f32 {
  let ndl = max(dot(N, L), 0.0);
  let normalOffset = N * (0.32 + 0.55 * (1.0 - ndl));
  let wp = worldPos + normalOffset;

  let clip0 = scene.lightViewProj0 * vec4<f32>(wp, 1.0);
  let ndc0 = clip0.xyz / clip0.w;
  let edge0 = max(abs(ndc0.x), abs(ndc0.y));
  let bias0 = 0.00055 + 0.0009 * (1.0 - ndl);
  let bias1 = 0.0011 + 0.0015 * (1.0 - ndl);

  if (edge0 < 0.86) {
    return sampleCascadePcf(clip0, 0, bias0);
  }
  let clip1 = scene.lightViewProj1 * vec4<f32>(wp, 1.0);
  let s1 = sampleCascadePcf(clip1, 1, bias1);
  if (edge0 < 0.98) {
    let s0 = sampleCascadePcf(clip0, 0, bias0);
    let blend = smoothstep(0.86, 0.98, edge0);
    return mix(s0, s1, blend);
  }
  return s1;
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
  let worldX = -halfWorld + u * worldSize;
  let worldZ = -halfWorld + v * worldSize;
  let worldY = sampleDemBilinear(uv);

  var out: VertexOut;
  out.worldPos = vec3<f32>(worldX, worldY, worldZ);
  out.uv = uv;
  out.clipPos = scene.viewProj * vec4<f32>(out.worldPos, 1.0);
  return out;
}

fn contourLine(value: f32, interval: f32, thicknessPx: f32) -> f32 {
  let scaled = value / interval;
  let distToInt = abs(fract(scaled - 0.5) - 0.5);
  let fw = max(fwidth(scaled), 1e-4);
  return 1.0 - smoothstep(0.0, fw * thicknessPx, distToInt);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let N = sampleTerrainNormal(in.uv);
  let L = normalize(scene.sunDir.xyz);
  let ndl = max(dot(N, L), 0.0);
  let timeSec = scene.cameraPos.w;
  let halfWorld = scene.terrainInfo.z * 0.5;
  let basemapBlend = clamp(scene.sunDir.w, 0.0, 1.0);
  let nightFactor = clamp(scene.skyColor.w, 0.0, 1.0);

  // Sample 2-Cascade CSM soft shadows
  let rawShadow = sampleCsmShadow(in.worldPos, N, L);
  let shadowVis = mix(1.0, rawShadow, scene.shadowParams.y);

  // --- Mode 0: Deep-Space Cyber-Dark GIS Terrain (linear HDR space) ---
  let elevNorm = clamp(
    (in.worldPos.y - scene.terrainInfo.x) / max(scene.terrainInfo.y - scene.terrainInfo.x, 1.0),
    0.0,
    1.0,
  );

  let colValley = srgbToLinear(vec3<f32>(0.030, 0.064, 0.122));
  let colMid = srgbToLinear(vec3<f32>(0.062, 0.118, 0.196));
  let colRim = srgbToLinear(vec3<f32>(0.116, 0.190, 0.295));
  var cyberAlbedo = select(
    mix(colMid, colRim, (elevNorm - 0.45) / 0.55),
    mix(colValley, colMid, elevNorm / 0.45),
    elevNorm < 0.45,
  );

  let slope = clamp(1.0 - N.y, 0.0, 1.0);
  cyberAlbedo += srgbToLinear(vec3<f32>(0.06, 0.15, 0.25)) * pow(slope, 0.72) * 1.4;

  // Landuse overlays (roads, parks, Shibuya River)
  let lu = sampleLanduseWeights(in.uv);
  let roadCol = srgbToLinear(vec3<f32>(0.11, 0.36, 0.56));
  let parkCol = srgbToLinear(vec3<f32>(0.05, 0.25, 0.20));
  let riverCol = srgbToLinear(vec3<f32>(0.04, 0.52, 0.84));
  cyberAlbedo = mix(cyberAlbedo, parkCol, lu.y * 0.76);
  cyberAlbedo = mix(cyberAlbedo, roadCol, lu.x * 0.78);
  cyberAlbedo = mix(cyberAlbedo, riverCol, lu.z * 0.88);

  // Dynamic 24h lighting + CSM soft shadow on Cyber-Dark terrain
  let cyberAmbient = mix(vec3<f32>(0.36, 0.46, 0.62), vec3<f32>(0.16, 0.24, 0.42), nightFactor);
  let cyberDirect = scene.sunColor.rgb * ndl * shadowVis * 0.72;
  var cyberCol = cyberAlbedo * (cyberAmbient + cyberDirect);

  // Subtle emissive topographic contours & ENU grid (stay crisp in shadow & night!)
  let minorContour = contourLine(in.worldPos.y, 2.0, 1.05);
  let majorContour = contourLine(in.worldPos.y, 10.0, 1.55);
  let gridX = contourLine(in.worldPos.x, 100.0, 0.95);
  let gridZ = contourLine(in.worldPos.z, 100.0, 0.95);
  let gridLine = max(gridX, gridZ);

  cyberCol += vec3<f32>(0.035, 0.16, 0.28) * minorContour * (0.45 + 0.35 * shadowVis);
  cyberCol += vec3<f32>(0.08, 0.48, 0.78) * majorContour * (0.65 + 0.35 * shadowVis);
  cyberCol += vec3<f32>(0.03, 0.14, 0.24) * gridLine * 0.42;

  // Warm street-level city bounce glow along major roads at night
  cyberCol += vec3<f32>(0.10, 0.065, 0.035) * lu.x * nightFactor * 0.45;

  // --- Mode 1: GSI 4096^2 Mipmapped Seamlessphoto Orthophoto (linear HDR space) ---
  let orthoSample = textureSample(orthoTex, orthoSampler, in.uv).rgb;
  let orthoAlbedo = srgbToLinear(orthoSample);
  let orthoAmbient = scene.skyColor.rgb * 0.52 + vec3<f32>(0.03, 0.04, 0.06) * (1.0 - nightFactor * 0.5);
  let orthoDirect = scene.sunColor.rgb * ndl * shadowVis * 1.12;
  var orthoCol = orthoAlbedo * (orthoAmbient + orthoDirect);
  // Subtle sodium/LED street illumination on roads at night in GSI photo mode
  orthoCol += vec3<f32>(0.14, 0.095, 0.045) * lu.x * nightFactor * 0.55;

  var color = mix(cyberCol, orthoCol, basemapBlend);

  // --- What-If Surface Visual Overlays (hidden on Baseline left side of Curtain Mode A) ---
  let screenU = in.clipPos.x / max(scene.curtainParams.z, 1.0);
  let hideWhatIfOnLeft = (scene.curtainParams.y > 0.5 && scene.curtainParams.y < 1.5) && (screenU < scene.curtainParams.x);
  let editVal = select(sampleEditBilinear(in.uv), vec4<f32>(0.0), hideWhatIfOnLeft);

  // 1) Sponge City Permeable Green Zone (editLayer.y = deltaI_mmh)
  if (editVal.y > 0.5) {
    let spongeStrength = clamp(editVal.y / 140.0, 0.25, 1.0);
    let gx = abs(fract((in.worldPos.x + in.worldPos.z) * 0.14) - 0.5);
    let gz = abs(fract((in.worldPos.x - in.worldPos.z) * 0.14) - 0.5);
    let ecoGrid = 1.0 - smoothstep(0.03, 0.11, min(gx, gz));
    let spongeBase = srgbToLinear(vec3<f32>(0.06, 0.72, 0.44)) * (0.55 + 0.55 * ndl * shadowVis);
    let spongeGlow = vec3<f32>(0.12, 0.92, 0.44);
    let spongeCol = mix(spongeBase, spongeGlow, ecoGrid * 0.48);
    let edgeSoft = smoothstep(0.5, 18.0, editVal.y);
    color = mix(color, spongeCol, edgeSoft * (0.50 + 0.26 * spongeStrength));
  }

  // 2) Emergency Drainage Pump Station Animated Inward Ripples (editLayer.z = deltaD_mmh)
  if (editVal.z > 0.5) {
    let pumpNorm = clamp(editVal.z / 380.0, 0.0, 1.0);
    let wave = sin(pumpNorm * 22.0 + timeSec * 5.5) * 0.5 + 0.5;
    let ring = smoothstep(0.62, 0.96, wave);
    let pumpFill = srgbToLinear(vec3<f32>(0.05, 0.46, 0.96));
    let pumpRing = vec3<f32>(0.18, 1.15, 1.35); // HDR glow for Bloom
    let pumpCol = mix(pumpFill, pumpRing, ring);
    let mask = smoothstep(0.5, 25.0, editVal.z);
    color = mix(color, pumpCol, mask * (0.36 + 0.46 * ring * pumpNorm));
  }

  // 3) Demolished Building Footprint Clear-Site Marker (editLayer.w < -0.5)
  if (editVal.w < -0.5) {
    let hatch = step(0.5, fract((in.worldPos.x + in.worldPos.z) * 0.25));
    let siteCol = srgbToLinear(mix(vec3<f32>(0.18, 0.22, 0.28), vec3<f32>(0.34, 0.30, 0.20), hatch * 0.4));
    color = mix(color, siteCol, 0.55);
  }

  // Crisp glowing perimeter frame delineating the 2048m x 2048m simulation domain
  let edgeDist = min(halfWorld - abs(in.worldPos.x), halfWorld - abs(in.worldPos.z));
  let borderGlow = 1.0 - smoothstep(0.0, 4.5, edgeDist);
  color = mix(color, vec3<f32>(0.08, 0.72, 1.15), borderGlow * 0.7);

  // Interactive Ray-DEM cursor hover reticle / active brush preview ring
  if (scene.hoverPos.w > 0.5) {
    let dHover = length(in.worldPos.xz - scene.hoverPos.xz);
    let radius = select(10.0, scene.hoverPos.w, scene.hoverPos.w > 1.5);
    let ringWidth = clamp(radius * 0.045, 0.8, 3.2);
    let ring = 1.0 - smoothstep(ringWidth * 0.35, ringWidth * 1.2, abs(dHover - radius));
    let centerDot = 1.0 - smoothstep(0.5, 2.2, dHover);
    let pulse = 0.78 + 0.22 * sin(timeSec * 4.5);
    let reticleColor = select(
      vec3<f32>(0.14, 1.05, 1.30),
      vec3<f32>(0.18, 1.10, 0.60),
      scene.hoverPos.w > 1.5,
    );
    let fillTint = select(0.0, (1.0 - smoothstep(radius * 0.95, radius, dHover)) * 0.14, scene.hoverPos.w > 1.5);
    color = mix(color, reticleColor, clamp((ring * 0.82 + centerDot * 0.9 + fillTint) * pulse, 0.0, 0.92));
  }

  // Smooth linear HDR atmospheric distance fog
  let viewDist = length(scene.cameraPos.xyz - in.worldPos);
  let fogFactor = 1.0 - exp(-pow(viewDist * scene.fogColor.w, 1.65));
  color = mix(color, scene.fogColor.rgb, clamp(fogFactor, 0.0, 0.88));

  return vec4<f32>(color, 1.0);
}
