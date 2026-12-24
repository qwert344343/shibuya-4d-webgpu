// Shibuya-4D WebGPU — HDR Anti-Aliased Multi-Segment Fluid Ribbon Particle Shader
//
// Compatible with HDR rgba16float + 4x MSAA (Ultra) and 1x (Balanced) dual pipelines.
// Zero-Copy reads ParticleState (32 B) & 6-node Ribbon Trail Buffer (96 B) directly from compute.
// Instanced triangle-strip rendering: draw(12, particleCount) -> 6 node pairs = 5 quads/ribbon.
// Features:
//   - Camera-facing billboard ribbon expansion with screen-space anti-alias floor (no shimmering)
//   - HDR scientific streamline colormaps triggering soft-knee Bloom on strong Venturi jets
//   - Smooth cross-ribbon core glow + trail head-to-tail taper + lifecycle fade-in/out
//   - Depth-tested against 7,999 PLATEAU LoD2 skyscrapers (depthCompare: less-equal, zero clipping)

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

struct ParticleRenderUniforms {
  fieldMode: u32,       // 0 = wind, 1 = water
  particleCount: u32,
  _pad0: u32,
  _pad1: u32,
  refSpeedMs: f32,      // wind: inletSpeedMs (5..40); water: 1.8 m/s
  baseHalfWidthM: f32,  // world-space ribbon half width (m)
  opacityScale: f32,    // density-compensated alpha multiplier
  viewportHeightPx: f32,
};

struct ParticleState {
  x: f32,
  z: f32,
  prevX: f32,
  prevZ: f32,
  speed: f32,
  age: f32,
  life: f32,
  seed: f32,
};

const TRAIL_NODES: u32 = 6u;

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<uniform> pRender: ParticleRenderUniforms;
@group(0) @binding(2) var<storage, read> particles: array<ParticleState>;
@group(0) @binding(3) var<storage, read> trails: array<vec4<f32>>;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) trailT: f32,     // 0.0 at head -> 1.0 at tail
  @location(1) across: f32,     // -1.0 .. +1.0 across ribbon width
  @location(2) speedRatio: f32, // normalized speed ratio
  @location(3) lifeFade: f32,   // smooth spawn-in / expire-out envelope
  @location(4) viewDist: f32,   // distance to camera for atmospheric fog
};

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// HDR Wind Streamline Colormap (triggers soft-knee Bloom > 1.05 on Venturi jets)
fn windRibbonColor(ratio: f32, headHighlight: f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.10, 0.28, 0.82); // 0.00 leeward wake cobalt
  let c1 = vec3<f32>(0.08, 0.72, 0.96); // 0.55 urban canyon cyan
  let c2 = vec3<f32>(0.16, 0.94, 0.68); // 0.95 freestream aqua-emerald
  let c3 = vec3<f32>(1.00, 0.86, 0.22); // 1.25 Venturi channeling gold
  let c4 = vec3<f32>(1.00, 0.36, 0.14); // 1.50 high-shear Venturi orange-crimson
  let c5 = vec3<f32>(1.00, 0.95, 0.84); // 1.85+ incandescent jet core

  var srgb: vec3<f32>;
  if (ratio < 0.55) {
    srgb = mix(c0, c1, smoothstep(0.0, 0.55, ratio));
  } else if (ratio < 0.95) {
    srgb = mix(c1, c2, (ratio - 0.55) / 0.40);
  } else if (ratio < 1.25) {
    srgb = mix(c2, c3, (ratio - 0.95) / 0.30);
  } else if (ratio < 1.50) {
    srgb = mix(c3, c4, (ratio - 1.25) / 0.25);
  } else {
    srgb = mix(c4, c5, clamp((ratio - 1.50) / 0.40, 0.0, 1.0));
  }

  let lin = srgbToLinear(srgb);
  // Subtle night lift + strong HDR emission on Venturi acceleration (>1.15x inlet) for Bloom
  let nightBoost = 1.0 + 0.35 * scene.skyColor.w;
  let venturiBloom = 0.78 + 1.55 * smoothstep(1.08, 1.68, ratio);
  let headGlow = 1.0 + 0.45 * headHighlight;
  return lin * venturiBloom * headGlow * nightBoost;
}

// HDR Hydrodynamic Water Streamline Colormap (complements optical Beer-Lambert water)
fn waterRibbonColor(ratio: f32, headHighlight: f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.08, 0.52, 0.92); // slow pooling cerulean
  let c1 = vec3<f32>(0.10, 0.88, 0.98); // street runoff electric cyan
  let c2 = vec3<f32>(0.68, 0.97, 1.00); // fast slope flow ice-white
  let c3 = vec3<f32>(1.00, 0.92, 0.62); // extreme rapids foam-gold

  var srgb: vec3<f32>;
  if (ratio < 0.45) {
    srgb = mix(c0, c1, smoothstep(0.0, 0.45, ratio));
  } else if (ratio < 0.90) {
    srgb = mix(c1, c2, (ratio - 0.45) / 0.45);
  } else {
    srgb = mix(c2, c3, clamp((ratio - 0.90) / 0.55, 0.0, 1.0));
  }

  let lin = srgbToLinear(srgb);
  let rapidsBloom = 0.85 + 1.15 * smoothstep(0.75, 1.35, ratio);
  return lin * rapidsBloom * (1.0 + 0.40 * headHighlight);
}

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VertexOut {
  var out: VertexOut;

  let p = particles[iid];
  let minSpd = select(0.03, 0.15, pRender.fieldMode == 0u);
  let lifeFrac = clamp(p.age / max(p.life, 0.05), 0.0, 1.0);
  let fadeIn = smoothstep(0.0, 0.12, lifeFrac);
  let fadeOut = 1.0 - smoothstep(0.76, 1.0, lifeFrac);
  let lifeFade = fadeIn * fadeOut;

  let baseIdx = iid * TRAIL_NODES;
  let headNode = trails[baseIdx];
  let tailNode = trails[baseIdx + (TRAIL_NODES - 1u)];
  let ribbonSpanSq = dot(headNode.xyz - tailNode.xyz, headNode.xyz - tailNode.xyz);

  // Immediately hardware-cull dormant, zero-length, or freshly-collapsed ribbons (zero fragment cost)
  if (p.speed < minSpd || lifeFade <= 0.005 || ribbonSpanSq < 0.04) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.trailT = 1.0;
    out.across = 0.0;
    out.speedRatio = 0.0;
    out.lifeFade = 0.0;
    out.viewDist = 1000.0;
    return out;
  }

  let nodeIdx = vid >> 1u;             // 0..5 (head -> tail)
  let side = f32(vid & 1u) * 2.0 - 1.0; // -1.0 or +1.0
  let trailT = f32(nodeIdx) / f32(TRAIL_NODES - 1u);

  let curNode = trails[baseIdx + nodeIdx];
  let prevIdx = select(nodeIdx - 1u, 0u, nodeIdx == 0u);
  let nextIdx = min(nodeIdx + 1u, TRAIL_NODES - 1u);
  let prevPos = trails[baseIdx + prevIdx].xyz;
  let nextPos = trails[baseIdx + nextIdx].xyz;

  var tangent = prevPos - nextPos;
  let tanLenSq = dot(tangent, tangent);
  if (tanLenSq < 1e-6) {
    tangent = headNode.xyz - tailNode.xyz;
  }
  let tanDir = normalize(tangent + vec3<f32>(1e-5, 0.0, 0.0));

  let toCam = scene.cameraPos.xyz - curNode.xyz;
  let viewDist = length(toCam);
  let viewDir = toCam / max(viewDist, 1e-3);

  // Camera-facing perpendicular ribbon expansion
  var sideVec = cross(tanDir, viewDir);
  let sideLenSq = dot(sideVec, sideVec);
  if (sideLenSq < 1e-5) {
    sideVec = vec3<f32>(-tanDir.z, 0.0, tanDir.x);
  }
  sideVec = normalize(sideVec);

  // Sleek aerodynamic width profile: crisp rounded head tapering smoothly to needle tail
  let headCap = smoothstep(0.0, 0.14, trailT + 0.05);
  let tailTaper = 1.0 - trailT * 0.84;
  let speedRatio = curNode.w / max(pRender.refSpeedMs, 0.1);
  let speedWidthBoost = 0.85 + 0.42 * smoothstep(0.85, 1.55, speedRatio);

  // World-space width + subtle distance-adaptive floor so ribbons stay silky without sub-pixel flicker
  let distFloor = viewDist * (0.90 / max(pRender.viewportHeightPx, 360.0));
  let halfWidth = max(pRender.baseHalfWidthM * speedWidthBoost, distFloor) * headCap * tailTaper;

  let worldPos = curNode.xyz + sideVec * (side * halfWidth);

  out.clipPos = scene.viewProj * vec4<f32>(worldPos, 1.0);
  out.trailT = trailT;
  out.across = side;
  out.speedRatio = speedRatio;
  out.lifeFade = lifeFade;
  out.viewDist = viewDist;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Smooth anti-aliased cross-ribbon profile with luminous filament core
  let absAcross = abs(in.across);
  let edgeProfile = 1.0 - smoothstep(0.18, 1.0, absAcross);
  if (edgeProfile <= 0.002) {
    discard;
  }

  let coreGlow = exp(-absAcross * absAcross * 4.2);
  let headHighlight = (1.0 - smoothstep(0.0, 0.28, in.trailT)) * coreGlow;

  // Smooth exponential trail decay from head (1.0) to tail (0.0)
  let trailAlpha = pow(max(0.0, 1.0 - in.trailT), 1.38);

  var hdrColor: vec3<f32>;
  var speedAlpha: f32;

  if (pRender.fieldMode == 0u) {
    hdrColor = windRibbonColor(in.speedRatio, headHighlight);
    // Boost visual clarity on moving flow & Venturi jets while keeping calm wakes soft
    speedAlpha = mix(0.28, 1.0, smoothstep(0.10, 0.95, in.speedRatio));
  } else {
    hdrColor = waterRibbonColor(in.speedRatio, headHighlight);
    speedAlpha = mix(0.32, 1.0, smoothstep(0.08, 0.70, in.speedRatio));
  }

  // Luminous incandescent filament spine along ribbon centerline
  hdrColor += hdrColor * (0.38 * coreGlow);

  // Atmospheric distance fog matching HDR scene
  let fogDensity = scene.fogColor.w;
  let fogFactor = 1.0 - exp(-in.viewDist * in.viewDist * fogDensity * fogDensity);
  hdrColor = mix(hdrColor, scene.fogColor.rgb, clamp(fogFactor * 0.60, 0.0, 0.72));

  let alpha = clamp(
    edgeProfile * trailAlpha * in.lifeFade * speedAlpha * pRender.opacityScale,
    0.0,
    0.92,
  );
  return vec4<f32>(hdrColor, alpha);
}
