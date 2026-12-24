// Shibuya-4D WebGPU — 2.5D Horizontal Wind Speed & Vorticity Slice Shader
//
// Compatible with HDR rgba16float + 4x MSAA (Ultra) and 1x (Balanced) dual pipelines.
// Renders a terrain-following horizontal cut at exact AGL height y = dem(x, z) + z_slice,
// matching LBM's dynamic obstacle rule (roofElev > dem + z_slice) with zero Z-fighting.
//   - Mode 0: Relative wind speed colormap (highlights Venturi channeling & leeward calm wakes)
//             with procedural velocity-aligned advected flow streaks and iso-speed contours.
//   - Mode 1: Diverging 2D vorticity colormap (highlights alternating Karman vortex streets).

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  lightViewProj0: mat4x4<f32>,
  lightViewProj1: mat4x4<f32>,
  cameraPos: vec4<f32>,    // xyz = eye ENU, w = timeSec
  sunDir: vec4<f32>,       // xyz = normalized active light dir, w = basemapBlend
  sunColor: vec4<f32>,     // rgb = linear HDR directional light, w = sunElevation
  skyColor: vec4<f32>,     // rgb = linear HDR sky ambient, w = nightFactor
  terrainInfo: vec4<f32>,  // x = minElev, y = maxElev, z = worldSize, w = gridSize
  hoverPos: vec4<f32>,     // xyz = picked terrain ENU, w = hoverRadius
  fogColor: vec4<f32>,     // rgb = linear HDR fog/horizon color, w = fogDensity
  shadowParams: vec4<f32>, // x = shadowMapSize, y = shadowStrength, z = cascade0HalfExtent, w = qualityFlag
  curtainParams: vec4<f32>, // x = splitX [0..1], y = curtainMode (0/1/2), z = viewportWidthPx, w = truthHeatmap
};

struct WindSliceUniforms {
  visualMode: u32,    // 0 = wind speed & Venturi channeling, 1 = vorticity (Karman vortex street)
  lbmSize: u32,       // 1024
  _pad0: u32,
  _pad1: u32,
  sliceHeightM: f32,  // z_slice in [2, 200] m AGL
  inletSpeedMs: f32,  // reference freestream speed (5..40 m/s)
  sliceOpacity: f32,  // 0.35..0.95
  simTimeSec: f32,    // animated flow streak clock
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<uniform> wind: WindSliceUniforms;
@group(0) @binding(2) var<storage, read> dem: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<u32>;
@group(0) @binding(4) var windFieldTex: texture_2d<f32>;
@group(0) @binding(5) var windSampler: sampler;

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

fn sampleDemBilinear(uv: vec2<f32>) -> f32 {
  let gF = scene.terrainInfo.w;
  let gI = i32(max(1.0, round(gF)));
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let x1 = min(x0 + 1, gI - 1);
  let z1 = min(z0 + 1, gI - 1);
  let fx = fract(gx);
  let fz = fract(gz);

  let row0 = u32(z0) * u32(gI);
  let row1 = u32(z1) * u32(gI);
  let h00 = dem[row0 + u32(x0)];
  let h10 = dem[row0 + u32(x1)];
  let h01 = dem[row1 + u32(x0)];
  let h11 = dem[row1 + u32(x1)];
  return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
}

fn fetchSolid(ix: i32, iz: i32, n: i32) -> u32 {
  let cx = u32(clamp(ix, 0, n - 1));
  let cz = u32(clamp(iz, 0, n - 1));
  return solidMask[cz * u32(n) + cx];
}

// High-contrast scientific CFD speed colormap (sRGB stops -> linear HDR)
// ratio = local_speed / inlet_speed:
//   0.00..0.30 : Leeward wake / calm dead zone (deep indigo)
//   0.30..0.75 : Sheltered urban flow (cobalt -> cyan)
//   0.75..1.08 : Freestream wind (emerald -> lime)
//   1.08..1.42 : Venturi channeling acceleration (amber -> orange)
//   1.42..1.85 : Extreme Venturi jet (crimson -> luminous gold-white HDR)
fn speedColormap(ratio: f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.04, 0.09, 0.30); // 0.00 dead wake
  let c1 = vec3<f32>(0.09, 0.36, 0.86); // 0.35 slow sheltered
  let c2 = vec3<f32>(0.06, 0.78, 0.90); // 0.72 moderate cyan
  let c3 = vec3<f32>(0.16, 0.84, 0.46); // 1.00 freestream emerald
  let c4 = vec3<f32>(0.98, 0.84, 0.14); // 1.25 channeling gold
  let c5 = vec3<f32>(0.99, 0.34, 0.12); // 1.50 strong Venturi orange-red
  let c6 = vec3<f32>(1.00, 0.92, 0.76); // 1.85+ extreme jet core

  var srgb: vec3<f32>;
  if (ratio < 0.35) {
    srgb = mix(c0, c1, smoothstep(0.0, 0.35, ratio));
  } else if (ratio < 0.72) {
    srgb = mix(c1, c2, (ratio - 0.35) / 0.37);
  } else if (ratio < 1.00) {
    srgb = mix(c2, c3, (ratio - 0.72) / 0.28);
  } else if (ratio < 1.25) {
    srgb = mix(c3, c4, (ratio - 1.00) / 0.25);
  } else if (ratio < 1.50) {
    srgb = mix(c4, c5, (ratio - 1.25) / 0.25);
  } else {
    srgb = mix(c5, c6, clamp((ratio - 1.50) / 0.40, 0.0, 1.0));
  }

  let lin = srgbToLinear(srgb);
  // Subtle HDR lift on strong Venturi jets (> 1.25x freestream) for Ultra Bloom highlight
  let jetBoost = 1.0 + 0.65 * smoothstep(1.18, 1.65, ratio);
  return lin * jetBoost;
}

// Diverging vorticity colormap (blue/cyan = CW negative curl, red/amber = CCW positive curl)
fn vorticityColormap(normCurl: f32) -> vec3<f32> {
  let mag = clamp(abs(normCurl), 0.0, 1.5);
  let neutral = srgbToLinear(vec3<f32>(0.05, 0.09, 0.16));

  if (normCurl >= 0.0) {
    let mid = srgbToLinear(vec3<f32>(0.92, 0.18, 0.20));
    let hi = srgbToLinear(vec3<f32>(1.00, 0.82, 0.34));
    let col = select(
      mix(neutral, mid, clamp(mag / 0.65, 0.0, 1.0)),
      mix(mid, hi, clamp((mag - 0.65) / 0.70, 0.0, 1.0)),
      mag > 0.65,
    );
    return col * (1.0 + 0.55 * smoothstep(0.65, 1.35, mag));
  } else {
    let mid = srgbToLinear(vec3<f32>(0.10, 0.50, 0.98));
    let hi = srgbToLinear(vec3<f32>(0.68, 0.96, 1.00));
    let col = select(
      mix(neutral, mid, clamp(mag / 0.65, 0.0, 1.0)),
      mix(mid, hi, clamp((mag - 0.65) / 0.70, 0.0, 1.0)),
      mag > 0.65,
    );
    return col * (1.0 + 0.55 * smoothstep(0.65, 1.35, mag));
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
  let wx = -halfWorld + u * worldSize;
  let wz = -halfWorld + v * worldSize;

  let groundY = sampleDemBilinear(uv);
  let wy = groundY + wind.sliceHeightM;

  var out: VertexOut;
  out.worldPos = vec3<f32>(wx, wy, wz);
  out.uv = uv;
  out.clipPos = scene.viewProj * vec4<f32>(out.worldPos, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Sample windFieldTex FIRST in uniform control flow (WGSL requirement before any discard)
  let wf = textureSample(windFieldTex, windSampler, in.uv);
  let ux = wf.x;
  let uy = wf.y;
  let speed = wf.z;
  let curl = wf.w;

  let nI = i32(wind.lbmSize);
  let nF = f32(wind.lbmSize);
  let lx = clamp(i32(floor(in.uv.x * nF)), 0, nI - 1);
  let lz = clamp(i32(floor(in.uv.y * nF)), 0, nI - 1);

  let centerSolid = fetchSolid(lx, lz, nI);
  if (centerSolid != 0u) {
    discard;
  }

  // Detect 1-cell fluid perimeter around piercing skyscrapers at height z_slice
  let nSolid =
    fetchSolid(lx - 1, lz, nI) +
    fetchSolid(lx + 1, lz, nI) +
    fetchSolid(lx, lz - 1, nI) +
    fetchSolid(lx, lz + 1, nI);
  let bldgRim = select(0.0, 1.0, nSolid > 0u);

  let inlet = max(wind.inletSpeedMs, 1.0);
  let ratio = speed / inlet;

  var hdrColor: vec3<f32>;
  var alpha: f32;

  if (wind.visualMode == 0u) {
    // --- Mode 0: Wind Speed & Venturi Channeling ---
    hdrColor = speedColormap(ratio);

    // Subtle velocity-aligned animated advected streaks (visually conveys flow direction & speed)
    if (speed > 0.15 * inlet) {
      let dir = vec2<f32>(ux, uy) / max(speed, 0.001);
      let perp = vec2<f32>(-dir.y, dir.x);
      let p2 = in.worldPos.xz;
      let along = dot(p2, dir);
      let across = dot(p2, perp);

      // Phase advances smoothly with local speed
      let animRate = clamp(speed * 0.55, 2.0, 26.0);
      let lane = 0.5 + 0.5 * sin(across * 0.42);
      let wave = 0.5 + 0.5 * sin(along * 0.16 - wind.simTimeSec * animRate * 0.35 + sin(across * 0.09) * 2.2);
      let streak = pow(lane * wave, 3.0) * smoothstep(0.25, 1.15, ratio);
      hdrColor += vec3<f32>(0.22, 0.28, 0.34) * streak * (0.45 + 0.55 * smoothstep(1.0, 1.5, ratio));
    }

    // Fine iso-speed contour lines every 0.25 * inletSpeed
    let contourPhase = abs(fract(ratio * 4.0 + 0.5) - 0.5);
    let contour = 1.0 - smoothstep(0.0, 0.045, contourPhase);
    hdrColor = mix(hdrColor, hdrColor * 1.32 + vec3<f32>(0.03, 0.04, 0.05), contour * 0.28);

    // Adaptive opacity: clear Venturi jets & calm wakes, semi-transparent freestream so city stays crisp
    let wakeWeight = 1.0 - smoothstep(0.15, 0.55, ratio);
    let jetWeight = smoothstep(1.02, 1.45, ratio);
    let baseAlpha = 0.48 + 0.24 * wakeWeight + 0.34 * jetWeight;
    alpha = clamp(baseAlpha * wind.sliceOpacity, 0.14, 0.92);
  } else {
    // --- Mode 1: 2D Vorticity / Karman Vortex Street ---
    let curlScale = max(0.70 * (inlet / 18.0), 0.22);
    let normCurl = curl / curlScale;
    let absNorm = abs(normCurl);

    hdrColor = vorticityColormap(normCurl);

    // Crisp vortex ring contours
    let ringPhase = abs(fract(absNorm * 2.5 + 0.5) - 0.5);
    let ring = (1.0 - smoothstep(0.0, 0.06, ringPhase)) * smoothstep(0.18, 0.65, absNorm);
    hdrColor += vec3<f32>(0.10, 0.10, 0.12) * ring;

    // Irrotational freestream stays subtle so alternating red/blue Karman eddies pop dramatically
    let vortexVisibility = smoothstep(0.08, 0.72, absNorm);
    let baseAlpha = mix(0.18, 0.90, vortexVisibility);
    alpha = clamp(baseAlpha * wind.sliceOpacity, 0.10, 0.94);
  }

  // Crisp glowing obstacle-cut rim right where skyscrapers pierce z_slice
  if (bldgRim > 0.5) {
    let rimCol = select(
      vec3<f32>(0.45, 0.92, 1.25),
      vec3<f32>(1.15, 0.85, 0.35),
      wind.visualMode == 1u,
    );
    hdrColor = mix(hdrColor, rimCol, 0.62);
    alpha = max(alpha, min(0.92, wind.sliceOpacity + 0.18));
  }

  // Smooth fade-out at outer 2.5% domain boundary
  let edgeDist = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
  let edgeFade = smoothstep(0.0, 0.025, edgeDist);
  alpha *= edgeFade;

  // Match HDR scene atmospheric distance fog
  let viewDist = length(scene.cameraPos.xyz - in.worldPos);
  let fogDensity = scene.fogColor.w;
  let fogFactor = 1.0 - exp(-viewDist * viewDist * fogDensity * fogDensity);
  hdrColor = mix(hdrColor, scene.fogColor.rgb, clamp(fogFactor * 0.72, 0.0, 0.78));

  return vec4<f32>(hdrColor, alpha);
}
