// Shibuya-4D WebGPU — 3D What-If Infrastructure & Hydro Profile Overlay Shader (HDR)
// Renders into linear HDR rgba16float target (compatible with 4xMSAA Ultra & 1x Balanced + ACES/Bloom):
//   matTag 0: Extruded 3D Floodwalls (concrete + hazard chevron top cap)
//   matTag 1: Newly Constructed Skyscrapers (modern emerald/cyan glass curtain wall)
//   matTag 2: Emergency Pump Station Beacons (industrial housing + HDR pulsing cyan ring)
//   matTag 3: Translucent Preview / Hydrological Profile Laser Curtain & Pins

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

@group(0) @binding(0) var<uniform> scene: SceneUniforms;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) matTag: f32, // 0=floodwall, 1=tower, 2=pump, 3=translucent curtain/preview
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) matTag: f32,
};

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.worldPos = in.pos;
  out.normal = in.normal;
  out.color = in.color;
  out.matTag = in.matTag;
  out.clipPos = scene.viewProj * vec4<f32>(in.pos, 1.0);
  return out;
}

@fragment
fn fs_main_opaque(in: VertexOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
  let N = normalize(select(-in.normal, in.normal, isFront));
  let V = normalize(scene.cameraPos.xyz - in.worldPos);
  let L = normalize(scene.sunDir.xyz);
  let H = normalize(L + V);
  let ndl = max(dot(N, L), 0.0);
  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = pow(1.0 - ndv, 3.0);
  let spec = pow(max(dot(N, H), 0.0), 48.0);
  let timeSec = scene.cameraPos.w;
  let nightFactor = clamp(scene.skyColor.w, 0.0, 1.0);
  let isTop = smoothstep(0.65, 0.9, N.y);

  // Compute screen-space derivative in uniform control flow before per-material branching
  let storyCoord = in.worldPos.y / 3.8;
  let storyFw = fwidth(storyCoord);

  // In Split-Screen Curtain Mode A (Baseline vs What-If), clip What-If 3D structures on Baseline left half
  let screenU = in.clipPos.x / max(scene.curtainParams.z, 1.0);
  if (scene.curtainParams.y > 0.5 && scene.curtainParams.y < 1.5 && screenU < scene.curtainParams.x) {
    discard;
  }

  let baseLin = srgbToLinear(in.color);
  let lightSum = scene.skyColor.rgb * 0.5 + scene.sunColor.rgb * ndl * 0.95 + vec3<f32>(0.12, 0.16, 0.22);
  var color = baseLin;

  if (in.matTag < 0.5) {
    // 0: Reinforced Floodwall with glowing amber/black hazard crown stripe
    let stripe = step(0.5, fract((in.worldPos.x + in.worldPos.z) * 0.22));
    let wallSide = srgbToLinear(vec3<f32>(0.24, 0.31, 0.40)) * lightSum;
    let topHazard = srgbToLinear(mix(vec3<f32>(0.98, 0.68, 0.08), vec3<f32>(0.18, 0.22, 0.28), stripe * 0.65)) * (0.65 + 0.55 * lightSum);
    color = mix(wallSide, topHazard, isTop);
    color += vec3<f32>(1.15, 0.68, 0.08) * fresnel * 0.42;
  } else if (in.matTag < 1.5) {
    // 1: Newly Constructed Skyscraper (PBR emerald-cyan glass curtain wall + night window glow)
    let storyFade = 1.0 - smoothstep(0.18, 0.55, storyFw);
    let band = smoothstep(0.30, 0.50, abs(fract(storyCoord) - 0.5));
    var facade = baseLin * lightSum;
    facade *= mix(1.0, 0.78 + 0.36 * band, storyFade * (1.0 - isTop));
    let roofCol = srgbToLinear(vec3<f32>(0.18, 0.55, 0.58)) * lightSum;
    color = mix(facade, roofCol, isTop);
    color += vec3<f32>(0.25, 1.15, 0.95) * (spec * 0.65 + fresnel * 0.62);
    color += vec3<f32>(0.18, 0.95, 0.85) * band * storyFade * (1.0 - isTop) * (0.18 + 0.65 * nightFactor);
  } else {
    // 2: Emergency Pump Station Beacon / Profile Endpoint Marker (HDR bloom-capable beacon)
    let pulse = 0.72 + 0.28 * sin(timeSec * 5.2);
    color = baseLin * lightSum + baseLin * (0.95 * pulse + fresnel * 0.85);
  }

  let viewDist = length(scene.cameraPos.xyz - in.worldPos);
  let fogFactor = 1.0 - exp(-pow(viewDist * scene.fogColor.w, 1.65));
  color = mix(color, scene.fogColor.rgb, clamp(fogFactor, 0.0, 0.88));

  return vec4<f32>(color, 1.0);
}

@fragment
fn fs_main_translucent(in: VertexOut) -> @location(0) vec4<f32> {
  let timeSec = scene.cameraPos.w;
  let scan = 0.65 + 0.35 * sin(in.worldPos.y * 0.9 - timeSec * 4.5);
  let glow = srgbToLinear(in.color) * (1.25 + 0.55 * scan);
  return vec4<f32>(glow, 0.46);
}
