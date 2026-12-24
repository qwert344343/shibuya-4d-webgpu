// Shibuya-4D WebGPU — Cinematic HDR Post-Processing Pipeline
// Passes:
//   1. fs_gtao          : Half-res Ground-Truth Ambient Occlusion (horizon-based, reads 4x MSAA depth)
//   2. fs_gtao_blur     : 3x3 edge-preserving depth-aware bilateral AO blur
//   3. fs_bloom_extract : Quarter-res HDR bright-pass extraction (soft knee threshold)
//   4. fs_bloom_blur_h  : Quarter-res 9-tap Gaussian horizontal blur
//   5. fs_bloom_blur_v  : Quarter-res 9-tap Gaussian vertical blur
//   6. fs_composite     : HDR + GTAO + Bloom -> ACES Filmic Tone Mapping -> sRGB gamma

struct PostUniforms {
  invViewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,    // xyz = eye ENU, w = exposure
  screenParams: vec4<f32>, // x = fullW, y = fullH, z = 1/fullW, w = 1/fullH
  postFlags: vec4<f32>,    // x = bloomIntensity, y = gtaoStrength, z = bloomThreshold, w = nightFactor
  camPlanes: vec4<f32>,    // x = near, y = far, z = basemapBlend, w = qualityFlag
};

struct FullscreenOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: FullscreenOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv = uvs[vid];
  return out;
}

// Group 0: Shared uniforms & linear clamp sampler
@group(0) @binding(0) var<uniform> post: PostUniforms;
@group(0) @binding(1) var linearSampler: sampler;

// Group 1 (Pass-specific textures — distinct binding slots so one WGSL module compiles cleanly)
@group(1) @binding(0) var depthMsaaTex: texture_depth_multisampled_2d;
@group(1) @binding(1) var srcTex: texture_2d<f32>;
@group(1) @binding(2) var hdrTex: texture_2d<f32>;
@group(1) @binding(3) var aoTex: texture_2d<f32>;
@group(1) @binding(4) var bloomTex: texture_2d<f32>;

// ============================================================================
// Helper: Reconstruct World Position from Full-Res Pixel Depth (WebGPU Z in [0,1])
// ============================================================================
fn loadDepthClamped(px: vec2<i32>) -> f32 {
  let maxCoord = vec2<i32>(i32(post.screenParams.x) - 1, i32(post.screenParams.y) - 1);
  let c = clamp(px, vec2<i32>(0, 0), maxCoord);
  return textureLoad(depthMsaaTex, c, 0);
}

fn worldPosFromUvDepth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let wp = post.invViewProj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6);
}

fn interleavedGradientNoise(p: vec2<f32>) -> f32 {
  let magic = vec3<f32>(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(p, magic.xy)));
}

// ============================================================================
// Pass 1: Half-Resolution Ground-Truth Ambient Occlusion (GTAO)
// Packs [ao, normalizedLinearDist, 0, 1] into rgba8unorm for bilateral filtering
// ============================================================================
@fragment
fn fs_gtao(in: FullscreenOut) -> @location(0) vec4<f32> {
  let fullSize = post.screenParams.xy;
  let fullPx = vec2<i32>(in.uv * fullSize);
  let centerDepth = loadDepthClamped(fullPx);

  // Sky / far background: no occlusion
  if (centerDepth >= 0.9999) {
    return vec4<f32>(1.0, 1.0, 0.0, 1.0);
  }

  let centerPos = worldPosFromUvDepth(in.uv, centerDepth);
  let toEye = post.cameraPos.xyz - centerPos;
  let viewDist = length(toEye);
  let V = toEye / max(viewDist, 1e-4);

  // Reconstruct geometric normal from neighboring depth pixels (central differences choosing closest neighbor)
  let uvR = in.uv + vec2<f32>(post.screenParams.z * 2.0, 0.0);
  let uvL = in.uv - vec2<f32>(post.screenParams.z * 2.0, 0.0);
  let uvD = in.uv + vec2<f32>(0.0, post.screenParams.w * 2.0);
  let uvU = in.uv - vec2<f32>(0.0, post.screenParams.w * 2.0);

  let pR = worldPosFromUvDepth(uvR, loadDepthClamped(fullPx + vec2<i32>(2, 0)));
  let pL = worldPosFromUvDepth(uvL, loadDepthClamped(fullPx + vec2<i32>(-2, 0)));
  let pD = worldPosFromUvDepth(uvD, loadDepthClamped(fullPx + vec2<i32>(0, 2)));
  let pU = worldPosFromUvDepth(uvU, loadDepthClamped(fullPx + vec2<i32>(0, -2)));

  let dX = select(centerPos - pL, pR - centerPos, length(pR - centerPos) < length(centerPos - pL));
  let dY = select(centerPos - pU, pD - centerPos, length(pD - centerPos) < length(centerPos - pU));

  // Skip thin silhouette edges where both neighbors jump across a depth discontinuity
  let maxEdgeJump = clamp(viewDist * 0.04, 4.0, 32.0);
  if (length(dX) > maxEdgeJump || length(dY) > maxEdgeJump) {
    return vec4<f32>(1.0, clamp(viewDist / 2500.0, 0.0, 1.0), 0.0, 1.0);
  }

  var N = normalize(cross(dY, dX));
  if (dot(N, V) < 0.0) {
    N = -N;
  }

  // World-space AO radius tuned for Tokyo urban canyons & building bases (16m)
  let worldRadius = clamp(viewDist * 0.028, 7.0, 22.0);
  let pxRadius = clamp((worldRadius / max(viewDist, 20.0)) * fullSize.y * 0.80, 5.0, 36.0);

  let rotAngle = interleavedGradientNoise(in.pos.xy) * 3.14159265;
  var occSum = 0.0;
  let numDirs = 3;
  let numSteps = 2;

  for (var d = 0; d < numDirs; d = d + 1) {
    let angle = rotAngle + f32(d) * (3.14159265 / f32(numDirs));
    let dir = vec2<f32>(cos(angle), sin(angle));

    var maxSinPos = -1.0;
    var maxSinNeg = -1.0;

    for (var s = 1; s <= numSteps; s = s + 1) {
      let frac = (f32(s) - 0.30) / f32(numSteps);
      let stepPx = dir * (pxRadius * frac);

      // +dir sample
      let sPxP = fullPx + vec2<i32>(round(stepPx));
      let sUvP = (vec2<f32>(sPxP) + 0.5) * post.screenParams.zw;
      let sDepthP = loadDepthClamped(sPxP);
      if (sDepthP < 0.9999) {
        let diffP = worldPosFromUvDepth(sUvP, sDepthP) - centerPos;
        let distP = length(diffP);
        if (distP > 0.45 && distP < worldRadius * 1.35) {
          let sinH = dot(diffP / distP, N);
          let falloff = clamp(1.0 - (distP / (worldRadius * 1.35)), 0.0, 1.0);
          maxSinPos = max(maxSinPos, sinH * falloff * falloff);
        }
      }

      // -dir sample
      let sPxN = fullPx - vec2<i32>(round(stepPx));
      let sUvN = (vec2<f32>(sPxN) + 0.5) * post.screenParams.zw;
      let sDepthN = loadDepthClamped(sPxN);
      if (sDepthN < 0.9999) {
        let diffN = worldPosFromUvDepth(sUvN, sDepthN) - centerPos;
        let distN = length(diffN);
        if (distN > 0.45 && distN < worldRadius * 1.35) {
          let sinH = dot(diffN / distN, N);
          let falloff = clamp(1.0 - (distN / (worldRadius * 1.35)), 0.0, 1.0);
          maxSinNeg = max(maxSinNeg, sinH * falloff * falloff);
        }
      }
    }

    let hP = clamp(maxSinPos, 0.0, 0.92);
    let hN = clamp(maxSinNeg, 0.0, 0.92);
    occSum += 0.5 * (hP + hN);
  }

  let rawOcc = clamp((occSum / f32(numDirs)) * 1.15, 0.0, 0.72);
  let distFade = 1.0 - smoothstep(1400.0, 3000.0, viewDist);
  let ao = clamp(1.0 - rawOcc * distFade, 0.44, 1.0);
  let distKey = clamp(viewDist / 2500.0, 0.0, 1.0);

  return vec4<f32>(ao, distKey, 0.0, 1.0);
}

// ============================================================================
// Pass 2: 3x3 Depth-Aware Bilateral Filter for Smooth Noise-Free GTAO
// ============================================================================
@fragment
fn fs_gtao_blur(in: FullscreenOut) -> @location(0) vec4<f32> {
  let texel = post.screenParams.zw * 2.0; // half-res texel size
  let center = textureSample(srcTex, linearSampler, in.uv);
  var aoSum = center.r * 2.5;
  var wSum = 2.5;

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      let s = textureSample(srcTex, linearSampler, in.uv + vec2<f32>(f32(dx), f32(dy)) * texel);
      let dDiff = abs(s.g - center.g);
      let edgeW = exp(-dDiff * 240.0);
      let spatialW = select(0.75, 1.0, dx == 0 || dy == 0);
      let w = edgeW * spatialW;
      aoSum += s.r * w;
      wSum += w;
    }
  }

  let ao = clamp(aoSum / max(wSum, 1e-4), 0.44, 1.0);
  return vec4<f32>(ao, center.g, 0.0, 1.0);
}

// ============================================================================
// Pass 3: Quarter-Res HDR Bright-Pass Bloom Extraction (Soft Knee)
// ============================================================================
@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
  let texel = post.screenParams.zw * 2.0;
  // 4-tap box downsample from HDR resolve buffer to suppress specular fireflies
  let c0 = textureSample(srcTex, linearSampler, in.uv + vec2<f32>(-texel.x, -texel.y)).rgb;
  let c1 = textureSample(srcTex, linearSampler, in.uv + vec2<f32>( texel.x, -texel.y)).rgb;
  let c2 = textureSample(srcTex, linearSampler, in.uv + vec2<f32>(-texel.x,  texel.y)).rgb;
  let c3 = textureSample(srcTex, linearSampler, in.uv + vec2<f32>( texel.x,  texel.y)).rgb;
  let col = max((c0 + c1 + c2 + c3) * 0.25, vec3<f32>(0.0));

  let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  let thresh = post.postFlags.z;
  let knee = thresh * 0.45;
  let soft = clamp(luma - thresh + knee, 0.0, 2.0 * knee);
  let softContrib = (soft * soft) / max(4.0 * knee, 1e-4);
  let contrib = max(luma - thresh, softContrib) / max(luma, 1e-4);

  // Clamp bloom energy to prevent runaway whiteout on extreme specular glints
  let bright = min(col * contrib, vec3<f32>(4.5));
  return vec4<f32>(bright, 1.0);
}

// ============================================================================
// Pass 4 & 5: Quarter-Res Separable 9-Tap Gaussian Bloom Blur (H & V)
// ============================================================================
fn gaussianBlur(uv: vec2<f32>, stepVec: vec2<f32>) -> vec3<f32> {
  var acc = textureSample(srcTex, linearSampler, uv).rgb * 0.227027;
  acc += textureSample(srcTex, linearSampler, uv + stepVec * 1.384615).rgb * 0.316216;
  acc += textureSample(srcTex, linearSampler, uv - stepVec * 1.384615).rgb * 0.316216;
  acc += textureSample(srcTex, linearSampler, uv + stepVec * 3.230769).rgb * 0.070270;
  acc += textureSample(srcTex, linearSampler, uv - stepVec * 3.230769).rgb * 0.070270;
  return acc;
}

@fragment
fn fs_bloom_blur_h(in: FullscreenOut) -> @location(0) vec4<f32> {
  let stepVec = vec2<f32>(post.screenParams.z * 4.0, 0.0);
  return vec4<f32>(gaussianBlur(in.uv, stepVec), 1.0);
}

@fragment
fn fs_bloom_blur_v(in: FullscreenOut) -> @location(0) vec4<f32> {
  let stepVec = vec2<f32>(0.0, post.screenParams.w * 4.0);
  return vec4<f32>(gaussianBlur(in.uv, stepVec), 1.0);
}

// ============================================================================
// Pass 6: Final Composite — GTAO + Bloom + ACES Filmic Tone Mapping + sRGB
// ============================================================================
fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
  var hdr = max(textureSample(hdrTex, linearSampler, in.uv).rgb, vec3<f32>(0.0));

  // Apply GTAO (aoTex is 1x1 white in Balanced mode, smooth half-res AO in Ultra mode)
  let aoSample = textureSample(aoTex, linearSampler, in.uv).r;
  let gtaoStrength = post.postFlags.y;
  let aoFactor = mix(1.0, aoSample, gtaoStrength);
  // Preserve bright emissives (window glow, flood alert pulses, specular highlights) from AO darkening
  let luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
  let emissiveProtect = smoothstep(0.65, 1.6, luma);
  hdr *= mix(aoFactor, 1.0, emissiveProtect);

  // Additive gentle HDR Bloom (bloomTex is 1x1 black in Balanced mode)
  let bloom = textureSample(bloomTex, linearSampler, in.uv).rgb;
  hdr += bloom * post.postFlags.x;

  // Exposure + ACES Filmic Tone Mapping
  let exposure = post.cameraPos.w;
  var mapped = acesFilmic(hdr * exposure);

  // Subtle cinematic edge vignette (very gentle so HUD & edges stay legible)
  let centered = in.uv * 2.0 - 1.0;
  let vig = 1.0 - dot(centered, centered) * 0.075;
  mapped *= clamp(vig, 0.86, 1.0);

  // Linear -> sRGB gamma encoding for bgra8unorm swapchain
  let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
