// Shibuya-4D WebGPU — Ultra Flagship PLATEAU 13113 LoD2 Buildings Shader
// Vertex stride: 32 bytes [pos3, norm3, bldgId_f32, relHeight01] (TECHNICAL_SPEC.md, section 2.1)
// Features:
//   - PBR Cook-Torrance GGX glass curtain wall specular + Fresnel sky/horizon reflection
//   - 2-Cascade 2048^2 CSM PCF soft shadows (synchronized with 24h sun timeline)
//   - Procedural warm/cool architectural night window lights (smoothly emerge at dusk/night, HDR Bloom!)
//   - Preserves bldgFloodFlags 3D pulsing orange/red alert highlight & bldgDemolished culling

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  lightViewProj0: mat4x4<f32>,
  lightViewProj1: mat4x4<f32>,
  cameraPos: vec4<f32>,    // xyz = eye ENU, w = timeSec
  sunDir: vec4<f32>,       // xyz = normalized active light dir, w = basemapBlend
  sunColor: vec4<f32>,     // rgb = linear HDR directional light, w = sunElevation
  skyColor: vec4<f32>,     // rgb = linear HDR sky ambient, w = nightFactor [0..1]
  terrainInfo: vec4<f32>,  // x = minElev, y = maxElev, z = worldSize, w = gridSize
  hoverPos: vec4<f32>,     // xyz = picked terrain ENU, w = hoverRadius
  fogColor: vec4<f32>,     // rgb = linear HDR fog/horizon color, w = fogDensity
  shadowParams: vec4<f32>, // x = shadowMapSize (2048), y = shadowStrength, z = cascade0HalfExtent, w = sweActiveFlag
  curtainParams: vec4<f32>, // x = splitX [0..1], y = curtainMode (0/1/2), z = viewportWidthPx, w = truthHeatmap
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<storage, read> bldgFloodFlags: array<u32>;
@group(0) @binding(2) var<storage, read> bldgDemolished: array<u32>;
@group(0) @binding(3) var csmShadowTex: texture_depth_2d_array;
@group(0) @binding(4) var csmSampler: sampler_comparison;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) bldgId: f32,
  @location(3) relHeight01: f32,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) @interpolate(flat) bldgId: u32,
  @location(3) relHeight01: f32,
};

const PI: f32 = 3.14159265;

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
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
  let spread = select(1.05, 1.35, layer == 0);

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
  let wp = worldPos + N * (0.40 + 0.65 * (1.0 - ndl));

  let clip0 = scene.lightViewProj0 * vec4<f32>(wp, 1.0);
  let ndc0 = clip0.xyz / clip0.w;
  let edge0 = max(abs(ndc0.x), abs(ndc0.y));
  let bias0 = 0.0007 + 0.0012 * (1.0 - ndl);
  let bias1 = 0.0013 + 0.0018 * (1.0 - ndl);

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

// ============================================================================
// Cook-Torrance GGX PBR Microfacet Specular & Procedural Sky Environment Reflection
// ============================================================================
fn distributionGGX(ndh: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-5);
}

fn geometrySchlickGGX(ndv: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}

fn sampleProceduralSky(R: vec3<f32>, L: vec3<f32>, nightFactor: f32, basemapBlend: f32) -> vec3<f32> {
  let up = clamp(R.y, 0.0, 1.0);
  let horizonDay = mix(vec3<f32>(0.18, 0.36, 0.58), vec3<f32>(0.55, 0.68, 0.84), basemapBlend);
  let zenithDay = mix(vec3<f32>(0.06, 0.22, 0.48), vec3<f32>(0.16, 0.40, 0.76), basemapBlend);
  let horizonNight = vec3<f32>(0.04, 0.08, 0.16);
  let zenithNight = vec3<f32>(0.01, 0.025, 0.065);

  let horizon = mix(horizonDay, horizonNight, nightFactor);
  let zenith = mix(zenithDay, zenithNight, nightFactor);
  var sky = mix(horizon, zenith, pow(up, 0.55));

  // Warm sunset / golden-hour horizon band when sun is low
  let sunElev = scene.sunColor.w;
  let sunsetBand = exp(-abs(sunElev - 0.08) * 6.0) * (1.0 - nightFactor * 0.8);
  let sunAlign = pow(max(dot(R, L), 0.0), 6.0);
  sky += vec3<f32>(1.1, 0.42, 0.14) * sunsetBand * (0.35 + 0.85 * sunAlign) * (1.0 - up * 0.7);

  // Subtle reflected solar disk
  let sunDisk = pow(max(dot(R, L), 0.0), 120.0) * (1.0 - nightFactor * 0.85);
  sky += scene.sunColor.rgb * sunDisk * 1.4;

  // Ground bounce for downward reflections
  let ground = mix(vec3<f32>(0.025, 0.04, 0.065), vec3<f32>(0.08, 0.09, 0.11), basemapBlend) * (1.0 - nightFactor * 0.6);
  return mix(ground, sky, smoothstep(-0.15, 0.12, R.y));
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  let id = u32(max(0.0, round(in.bldgId)));
  out.worldPos = in.pos;
  out.normal = in.normal;
  out.bldgId = id;
  out.relHeight01 = clamp(in.relHeight01, 0.0, 1.0);

  // Cleanly cull demolished PLATEAU buildings by placing vertices behind near clip plane
  let demoLen = arrayLength(&bldgDemolished);
  if (id > 0u && id < demoLen && bldgDemolished[id] != 0u) {
    out.clipPos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    return out;
  }

  out.clipPos = scene.viewProj * vec4<f32>(in.pos, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
  let N = normalize(select(-in.normal, in.normal, isFront));
  let V = normalize(scene.cameraPos.xyz - in.worldPos);
  let L = normalize(scene.sunDir.xyz);
  let H = normalize(L + V);
  let R = reflect(-V, N);

  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);
  let isRoof = smoothstep(0.65, 0.88, N.y);
  let basemapBlend = clamp(scene.sunDir.w, 0.0, 1.0);
  let nightFactor = clamp(scene.skyColor.w, 0.0, 1.0);

  // Sample 2-Cascade CSM soft shadows
  let rawShadow = sampleCsmShadow(in.worldPos, N, L);
  let shadowVis = mix(1.0, rawShadow, scene.shadowParams.y);

  // Skyscraper height prominence (Shibuya Scramble Square, Hikarie, Stream, Cerulean rise 80m..245m)
  let towerFactor = smoothstep(42.0, 165.0, in.worldPos.y);
  let wallMask = 1.0 - isRoof;

  // Screen-space anti-aliased architectural curtain-wall window grid (3.8m story x 2.6m mullion bay)
  let storyCoord = in.worldPos.y / 3.8;
  let horizCoord = select(in.worldPos.x, in.worldPos.z, abs(N.x) > abs(N.z)) / 2.6;
  let storyFw = fwidth(storyCoord);
  let horizFw = fwidth(horizCoord);
  let gridFade = (1.0 - smoothstep(0.22, 0.62, storyFw)) * (1.0 - smoothstep(0.22, 0.68, horizFw));

  let fy = fract(storyCoord);
  let fx = fract(horizCoord);
  // Window pane interior (excluding spandrel beam & vertical mullion frame)
  let paneY = smoothstep(0.16, 0.24, fy) * (1.0 - smoothstep(0.76, 0.84, fy));
  let paneX = smoothstep(0.10, 0.18, fx) * (1.0 - smoothstep(0.82, 0.90, fx));
  let glassPane = paneX * paneY * wallMask;

  // Per-building deterministic architectural glass ratio (tall towers are sleek glass curtain walls)
  let bldgSeed = hash21(vec2<f32>(f32(in.bldgId) * 0.137, f32(in.bldgId) * 0.713));
  let glassRatio = clamp(mix(0.32, 0.92, towerFactor) + (bldgSeed - 0.5) * 0.22, 0.18, 0.96);
  let effectiveGlass = glassPane * glassRatio * gridFade + towerFactor * 0.35 * wallMask * (1.0 - gridFade);

  // --- Base Albedo (Linear HDR space) ---
  // Cyber-Dark sci-fi architectural steel & blue-tinted glass
  let cyberBase = srgbToLinear(vec3<f32>(0.105, 0.162, 0.248));
  let cyberUpper = srgbToLinear(mix(vec3<f32>(0.22, 0.40, 0.60), vec3<f32>(0.36, 0.70, 0.92), towerFactor));
  let cyberFacade = mix(cyberBase, cyberUpper, pow(in.relHeight01, 0.72));
  let cyberRoof = srgbToLinear(mix(vec3<f32>(0.16, 0.26, 0.40), vec3<f32>(0.30, 0.56, 0.76), towerFactor));
  let cyberAlbedo = mix(cyberFacade, cyberRoof, isRoof);

  // GSI Orthophoto realistic Tokyo concrete/glass architectural tones
  let concreteTint = mix(vec3<f32>(0.54, 0.56, 0.60), vec3<f32>(0.68, 0.70, 0.74), bldgSeed);
  let glassTint = mix(vec3<f32>(0.26, 0.38, 0.50), vec3<f32>(0.34, 0.52, 0.68), towerFactor);
  let orthoFacade = srgbToLinear(mix(concreteTint, glassTint, effectiveGlass * 0.85));
  let orthoRoof = srgbToLinear(mix(vec3<f32>(0.48, 0.50, 0.54), vec3<f32>(0.62, 0.64, 0.68), bldgSeed));
  let orthoAlbedo = mix(orthoFacade, orthoRoof, isRoof);

  var albedo = mix(cyberAlbedo, orthoAlbedo, basemapBlend * 0.85);
  // Subtle spandrel/story contrast even when viewed at medium distance
  let storyBand = smoothstep(0.28, 0.50, abs(fy - 0.5));
  albedo *= mix(1.0, 0.82 + 0.28 * storyBand, (1.0 - smoothstep(0.18, 0.55, storyFw)) * wallMask);

  // --- PBR Material Parameters ---
  let roughness = mix(0.66, 0.14, effectiveGlass);
  let metallic = mix(0.06, 0.38, effectiveGlass);
  let f0 = mix(vec3<f32>(0.045), mix(vec3<f32>(0.16, 0.24, 0.32), albedo, 0.35), effectiveGlass);

  // Cook-Torrance Direct Sun/Moon Specular + Diffuse
  let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh, 5.0);
  let D = distributionGGX(ndh, roughness);
  let G = geometrySchlickGGX(ndv, roughness) * geometrySchlickGGX(max(ndl, 0.001), roughness);
  let specDirect = (D * G * F) / max(4.0 * ndv * max(ndl, 0.001), 0.001);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);

  let directLight = scene.sunColor.rgb * ndl * shadowVis;
  var color = (kD * albedo / PI + specDirect * (0.7 + 0.6 * effectiveGlass)) * directLight * 2.65;

  // Hemisphere Sky + Urban Ground Bounce Ambient
  let backFill = max(dot(N, normalize(vec3<f32>(-L.x, 0.38, -L.z))), 0.0);
  let hemiUp = N.y * 0.5 + 0.5;
  let skyAmb = scene.skyColor.rgb * mix(0.32, 0.82, hemiUp);
  let cyberBoost = mix(vec3<f32>(0.12, 0.20, 0.32), vec3<f32>(0.03, 0.04, 0.06), basemapBlend);
  color += albedo * (skyAmb + cyberBoost * (1.0 - nightFactor * 0.45) + scene.skyColor.rgb * backFill * 0.22);

  // PBR Glass Curtain Wall Sky / Horizon Reflection (Fresnel)
  let fresnelV = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 4.2);
  let envRefl = sampleProceduralSky(R, L, nightFactor, basemapBlend);
  let reflStrength = mix(0.18, 1.05, effectiveGlass) * (1.0 - isRoof * 0.55);
  color += envRefl * fresnelV * reflStrength;

  // Cyber-Dark futuristic cyan skyline edge rim (fades gracefully in daylight GSI mode)
  let rimFresnel = pow(1.0 - ndv, 3.0);
  let cyberRim = (0.14 + 0.38 * in.relHeight01 + 0.24 * towerFactor) * rimFresnel * (1.0 - basemapBlend * 0.78);
  color += vec3<f32>(0.10, 0.74, 1.15) * cyberRim * (0.75 + 0.45 * nightFactor);

  // --- Procedural Night / Twilight Architectural Window Illumination (HDR -> Bloom!) ---
  let windowEmissiveActive = smoothstep(0.18, 0.78, nightFactor) + (1.0 - basemapBlend) * 0.14;
  if (windowEmissiveActive > 0.01 && wallMask > 0.1) {
    let winCell = vec2<f32>(floor(horizCoord) + f32(in.bldgId) * 0.17, floor(storyCoord) + f32(in.bldgId) * 0.31);
    let rnd = hash21(winCell);
    let floorRnd = hash21(vec2<f32>(f32(in.bldgId) * 0.29, floor(storyCoord)));
    // Office floors tend to have horizontal bands of lit windows; residential has scattered warm lights
    let litThreshold = mix(0.64, 0.42, towerFactor) + (floorRnd - 0.5) * 0.28;
    let isLit = step(litThreshold, rnd);
    let warmCol = vec3<f32>(1.28, 0.78, 0.30);   // warm Tokyo interior tungsten
    let coolCol = vec3<f32>(0.42, 0.82, 1.25);   // modern Shibuya office LED / neon cyan
    let winTint = mix(warmCol, coolCol, step(0.55, hash21(winCell + vec2<f32>(19.3, 7.1))) * (0.35 + 0.65 * towerFactor));
    // Fade crisp windows into soft glowing bands at far distance to prevent aliasing
    let winPattern = mix(0.24 * floorRnd, glassPane * isLit, gridFade);
    let heightBias = smoothstep(0.05, 0.22, in.relHeight01);
    color += winTint * winPattern * heightBias * windowEmissiveActive * (0.58 + 0.78 * nightFactor);
  }

  // Subtle pinpoint red aviation obstruction beacons on Shibuya supertall roof corners (> 150m) at night
  if (nightFactor > 0.25 && isRoof > 0.75 && in.worldPos.y > 150.0) {
    let bx = step(0.92, fract(in.worldPos.x * 0.065));
    let bz = step(0.92, fract(in.worldPos.z * 0.065));
    let blink = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(scene.cameraPos.w * 2.8 + f32(in.bldgId)), 3.0);
    color += vec3<f32>(2.8, 0.14, 0.08) * bx * bz * blink * nightFactor;
  }

  // --- Flooded Building 3D Pulsing Alert Highlight (active in SWE & Coupled modes only) ---
  let flagsLen = arrayLength(&bldgFloodFlags);
  if (scene.shadowParams.w > 0.5 && in.bldgId > 0u && in.bldgId < flagsLen) {
    let floodMm = bldgFloodFlags[in.bldgId];
    if (floodMm >= 50u) {
      let severity = clamp((f32(floodMm) - 50.0) / 650.0, 0.0, 1.0);
      let pulse = 0.55 + 0.45 * sin(scene.cameraPos.w * 5.2 + f32(in.bldgId) * 0.31);
      let alertAmber = vec3<f32>(1.45, 0.52, 0.04);
      let alertRed = vec3<f32>(1.85, 0.10, 0.12);
      let alertCol = mix(alertAmber, alertRed, severity);
      let bottomBoost = mix(1.0, 0.42, in.relHeight01);
      color = mix(color, alertCol * (0.95 + 0.45 * pulse), (0.48 + 0.38 * severity) * bottomBoost);
    }
  }

  // Smooth linear HDR atmospheric distance fog matching terrain
  let viewDist = length(scene.cameraPos.xyz - in.worldPos);
  let fogFactor = 1.0 - exp(-pow(viewDist * scene.fogColor.w, 1.65));
  color = mix(color, scene.fogColor.rgb, clamp(fogFactor, 0.0, 0.88));

  return vec4<f32>(color, 1.0);
}
