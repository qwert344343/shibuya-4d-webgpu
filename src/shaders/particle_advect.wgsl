// Shibuya-4D WebGPU — GPU Ribbon Particle RK2 Advection Compute Shader
//
// GPU resources:
//   - Particle state buffer: 32 B/particle [x, z, prevX, prevZ, speed, age, life, seed]
//     (500k Ultra = 16 MB; 1,000k Extreme = 32 MB; 100k Balanced = 3.2 MB)
//   - 6-node Ribbon Trail Ring Buffer: 6 x vec4<f32> [x, y, z, speed] = 96 B/particle
//     (500k Ultra = 48 MB; 1,000k Extreme = 96 MB) — Zero-copy shared with render_particles.wgsl
//   - Dual-field RK2 Midpoint Integration:
//       * fieldMode == 0: Hardware bilinear sampling of LBM 1024^2 windFieldTex (rgba16float)
//       * fieldMode == 1: Staggered bilinear sampling of SWE 2048^2 sweState velocity field
//   - Deterministic PCG hash respawn on solid collision, domain exit, dry ground, or age > life

struct ParticleUniforms {
  particleCount: u32,     // 100000 | 500000 | 1000000
  fieldMode: u32,         // 0 = wind (LBM windFieldTex), 1 = water (SWE sweState)
  lbmSize: u32,           // 1024
  sweGridSize: u32,       // 2048
  worldSize: f32,         // 2048.0
  dtSec: f32,             // clamped frame dt (s)
  sliceHeightM: f32,      // LBM z_slice in [2, 200] m AGL
  deltaSliceHeightM: f32, // sliceHeightM - prevSliceHeightM (for smooth vertical glide)
  inletDirX: f32,         // normalized freestream wind X (+East)
  inletDirZ: f32,         // normalized freestream wind Z (+South)
  refSpeedMs: f32,        // wind: inletSpeedMs; water: 1.8 m/s
  advectScale: f32,       // visual advection time scale
  frameIndex: u32,        // monotonic frame counter
  forceInit: u32,         // 1 = initialize all particles with staggered lifecycles
  pausedFlag: f32,        // >0.5 = freeze advection (still honors deltaSliceHeightM)
  _pad0: f32,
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

@group(0) @binding(0) var<uniform> params: ParticleUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read_write> trails: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dem: array<f32>;
@group(0) @binding(4) var<storage, read> solidMask: array<u32>;
@group(0) @binding(5) var windFieldTex: texture_2d<f32>;
@group(0) @binding(6) var windSampler: sampler;
@group(0) @binding(7) var<storage, read> sweState: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> bldgMask: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read> editLayer: array<vec4<f32>>;

// ============================================================================
// Deterministic PCG Hash RNG (zero spatial correlation across 1M particles)
// ============================================================================
fn pcgHash(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
  *rng = pcgHash(*rng);
  return f32(*rng & 0x00FFFFFFu) / 16777216.0;
}

// ============================================================================
// Terrain, Obstacle & Velocity Samplers (ENU World Space: [-halfWorld, +halfWorld])
// ============================================================================
fn worldToUv(pos: vec2<f32>) -> vec2<f32> {
  let halfWorld = params.worldSize * 0.5;
  return (pos + vec2<f32>(halfWorld)) / params.worldSize;
}

fn clampSweIdx(ix: i32, iz: i32) -> u32 {
  let gI = i32(params.sweGridSize);
  let cx = u32(clamp(ix, 0, gI - 1));
  let cz = u32(clamp(iz, 0, gI - 1));
  return cz * params.sweGridSize + cx;
}

fn isWaterSolidCell(idx: u32) -> bool {
  let bldgId = bldgMask[idx].y;
  let deltaBldgH = editLayer[idx].w;
  return (bldgId > 0.5 && deltaBldgH >= -0.5) || (deltaBldgH > 0.5);
}

fn isSolidAt(pos: vec2<f32>) -> bool {
  let uv = worldToUv(pos);
  if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998) {
    return true;
  }
  if (params.fieldMode == 0u) {
    let nI = i32(params.lbmSize);
    let ix = clamp(i32(floor(uv.x * f32(nI))), 0, nI - 1);
    let iz = clamp(i32(floor(uv.y * f32(nI))), 0, nI - 1);
    return solidMask[u32(iz) * params.lbmSize + u32(ix)] != 0u;
  } else {
    let gI = i32(params.sweGridSize);
    let ix = clamp(i32(floor(uv.x * f32(gI))), 0, gI - 1);
    let iz = clamp(i32(floor(uv.y * f32(gI))), 0, gI - 1);
    return isWaterSolidCell(u32(iz) * params.sweGridSize + u32(ix));
  }
}

fn sampleDemBilinear(pos: vec2<f32>) -> f32 {
  let uv = clamp(worldToUv(pos), vec2<f32>(0.0), vec2<f32>(1.0));
  let gF = f32(params.sweGridSize);
  let gI = i32(params.sweGridSize);
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let x1 = min(x0 + 1, gI - 1);
  let z1 = min(z0 + 1, gI - 1);
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let row0 = u32(z0) * params.sweGridSize;
  let row1 = u32(z1) * params.sweGridSize;
  let h00 = dem[row0 + u32(x0)];
  let h10 = dem[row0 + u32(x1)];
  let h01 = dem[row1 + u32(x0)];
  let h11 = dem[row1 + u32(x1)];
  return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

// Staggered Arakawa-C SWE cell-centered velocity & depth: returns vec3(vx, vz, h)
fn fetchSweCellVel(ix: i32, iz: i32) -> vec3<f32> {
  let idx = clampSweIdx(ix, iz);
  if (isWaterSolidCell(idx)) {
    return vec3<f32>(0.0, 0.0, -1.0);
  }
  let s = sweState[idx];
  let h = max(0.0, s.x);
  if (h < 0.014) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  let qxW = select(0.0, sweState[clampSweIdx(ix - 1, iz)].y, ix > 0);
  let qyN = select(0.0, sweState[clampSweIdx(ix, iz - 1)].z, iz > 0);
  let qxC = 0.5 * (s.y + qxW);
  let qyC = 0.5 * (s.z + qyN);
  let invH = 1.0 / max(h, 0.025);
  let vx = clamp(qxC * invH, -8.0, 8.0);
  let vz = clamp(qyC * invH, -8.0, 8.0);
  return vec3<f32>(vx, vz, h);
}

fn sampleSweBilinear(pos: vec2<f32>) -> vec3<f32> {
  let uv = clamp(worldToUv(pos), vec2<f32>(0.0), vec2<f32>(1.0));
  let gF = f32(params.sweGridSize);
  let gx = clamp(uv.x * gF - 0.5, 0.0, gF - 1.0001);
  let gz = clamp(uv.y * gF - 0.5, 0.0, gF - 1.0001);
  let x0 = i32(floor(gx));
  let z0 = i32(floor(gz));
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let c00 = fetchSweCellVel(x0, z0);
  let c10 = fetchSweCellVel(x0 + 1, z0);
  let c01 = fetchSweCellVel(x0, z0 + 1);
  let c11 = fetchSweCellVel(x0 + 1, z0 + 1);

  let w00 = select(0.0, (1.0 - tx) * (1.0 - tz), c00.z >= 0.0);
  let w10 = select(0.0, tx * (1.0 - tz), c10.z >= 0.0);
  let w01 = select(0.0, (1.0 - tx) * tz, c01.z >= 0.0);
  let w11 = select(0.0, tx * tz, c11.z >= 0.0);

  let wSum = w00 + w10 + w01 + w11;
  if (wSum < 1e-4) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  return (c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / wSum;
}

// Unified field sampler: returns vec3(vx_ms, vz_ms, aux)
//   Wind mode : aux = speed_ms from windFieldTex
//   Water mode: aux = local water depth h (meters)
fn sampleField(pos: vec2<f32>) -> vec3<f32> {
  if (params.fieldMode == 0u) {
    let uv = clamp(worldToUv(pos), vec2<f32>(0.001), vec2<f32>(0.999));
    let wf = textureSampleLevel(windFieldTex, windSampler, uv, 0.0);
    // Finite guard against any half-float edge anomaly
    if (!(wf.x > -200.0 && wf.x < 200.0 && wf.y > -200.0 && wf.y < 200.0)) {
      return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>(wf.x, wf.y, length(wf.xy));
  } else {
    return sampleSweBilinear(pos);
  }
}

fn evalParticleY(pos: vec2<f32>, waterH: f32) -> f32 {
  let groundY = sampleDemBilinear(pos);
  if (params.fieldMode == 0u) {
    return groundY + params.sliceHeightM;
  } else {
    // Sit cleanly just above optical water surface with subtle clearance to avoid Z-fighting
    return groundY + max(waterH, 0.02) + 0.16;
  }
}

// ============================================================================
// Respawn Generator: Windward Inflow + Uniform Full-Domain Coverage
// ============================================================================
fn spawnParticle(
  pid: u32,
  rng: ptr<function, u32>,
  staggerAge: bool,
) -> ParticleState {
  let halfWorld = params.worldSize * 0.5;
  let margin = 12.0;
  let span = params.worldSize - margin * 2.0;

  var spawnPos = vec2<f32>(0.0, 0.0);
  var found = false;
  var sampled = vec3<f32>(0.0, 0.0, 0.0);

  if (params.fieldMode == 0u) {
    // Wind mode: 24% windward boundary inflow + 76% uniform domain distribution
    let useWindward = (!staggerAge) && (rand01(rng) < 0.24);
    let maxTries = 6u;
    for (var attempt = 0u; attempt < maxTries; attempt = attempt + 1u) {
      var cand: vec2<f32>;
      if (useWindward && attempt == 0u) {
        let absX = abs(params.inletDirX);
        let absZ = abs(params.inletDirZ);
        let pickXEdge = rand01(rng) * (absX + absZ + 1e-4) < absX;
        let jitterIn = margin + rand01(rng) * 32.0;
        let along = -halfWorld + margin + rand01(rng) * span;
        if (pickXEdge) {
          let edgeX = select(halfWorld - jitterIn, -halfWorld + jitterIn, params.inletDirX >= 0.0);
          cand = vec2<f32>(edgeX, along);
        } else {
          let edgeZ = select(halfWorld - jitterIn, -halfWorld + jitterIn, params.inletDirZ >= 0.0);
          cand = vec2<f32>(along, edgeZ);
        }
      } else {
        cand = vec2<f32>(
          -halfWorld + margin + rand01(rng) * span,
          -halfWorld + margin + rand01(rng) * span,
        );
      }

      if (!isSolidAt(cand)) {
        spawnPos = cand;
        sampled = sampleField(cand);
        found = true;
        break;
      }
    }

    if (!found) {
      spawnPos = vec2<f32>(
        -halfWorld + margin + rand01(rng) * span,
        -halfWorld + margin + rand01(rng) * span,
      );
      sampled = vec3<f32>(0.0, 0.0, 0.0);
    }

    let speed = select(0.0, length(sampled.xy), found);
    let life = 2.4 + rand01(rng) * 3.8; // 2.4 - 6.2 s
    let age = select(0.0, rand01(rng) * life, staggerAge);
    let wy = evalParticleY(spawnPos, 0.0);

    // Pre-seed short initial trail backwards along local flow on first init so frame 0 looks rich
    let baseIdx = pid * TRAIL_NODES;
    let spdValid = speed > 0.25 && found;
    let dir = select(vec2<f32>(0.0, 0.0), sampled.xy / max(speed, 1e-4), spdValid);
    let initStep = select(0.0, clamp(speed * 0.14, 0.8, 3.2), staggerAge && spdValid);

    for (var k = 0u; k < TRAIL_NODES; k = k + 1u) {
      let backPos = clamp(
        spawnPos - dir * (f32(k) * initStep),
        vec2<f32>(-halfWorld + margin),
        vec2<f32>(halfWorld - margin),
      );
      let safePos = select(spawnPos, backPos, k == 0u || !isSolidAt(backPos));
      trails[baseIdx + k] = vec4<f32>(safePos.x, wy, safePos.y, speed);
    }

    var st: ParticleState;
    st.x = spawnPos.x;
    st.z = spawnPos.y;
    st.prevX = spawnPos.x;
    st.prevZ = spawnPos.y;
    st.speed = speed;
    st.age = age;
    st.life = life;
    st.seed = rand01(rng);
    return st;
  } else {
    // Water streamline mode: seek wet flowing street cells (12 deterministic candidates)
    for (var attempt = 0u; attempt < 12u; attempt = attempt + 1u) {
      var cand: vec2<f32>;
      if (attempt < 6u) {
        // Focus first 6 tries on central Shibuya valley & Dogenzaka slope [-580, +580]
        cand = vec2<f32>(
          (rand01(rng) * 2.0 - 1.0) * 580.0,
          (rand01(rng) * 2.0 - 1.0) * 580.0,
        );
      } else {
        cand = vec2<f32>(
          -halfWorld + margin + rand01(rng) * span,
          -halfWorld + margin + rand01(rng) * span,
        );
      }

      if (!isSolidAt(cand)) {
        let s = sampleSweBilinear(cand);
        let spd = length(s.xy);
        if (s.z > 0.012 && spd > 0.015) {
          spawnPos = cand;
          sampled = s;
          found = true;
          break;
        }
      }
    }

    let baseIdx = pid * TRAIL_NODES;
    if (!found) {
      // Dormant placeholder while dry; short lifetime retries quickly as storm intensifies
      for (var k = 0u; k < TRAIL_NODES; k = k + 1u) {
        trails[baseIdx + k] = vec4<f32>(0.0, -500.0, 0.0, 0.0);
      }
      var dormant: ParticleState;
      dormant.x = 0.0;
      dormant.z = 0.0;
      dormant.prevX = 0.0;
      dormant.prevZ = 0.0;
      dormant.speed = 0.0;
      dormant.age = 0.0;
      dormant.life = 0.25 + rand01(rng) * 0.45;
      dormant.seed = rand01(rng);
      return dormant;
    }

    let speed = length(sampled.xy);
    let life = 1.6 + rand01(rng) * 2.6; // 1.6 - 4.2 s
    let age = select(0.0, rand01(rng) * life, staggerAge);
    let wy = evalParticleY(spawnPos, sampled.z);

    for (var k = 0u; k < TRAIL_NODES; k = k + 1u) {
      trails[baseIdx + k] = vec4<f32>(spawnPos.x, wy, spawnPos.y, speed);
    }

    var st: ParticleState;
    st.x = spawnPos.x;
    st.z = spawnPos.y;
    st.prevX = spawnPos.x;
    st.prevZ = spawnPos.y;
    st.speed = speed;
    st.age = age;
    st.life = life;
    st.seed = rand01(rng);
    return st;
  }
}

// ============================================================================
// Main Compute Entry: RK2 Midpoint Advection + 6-Node Ribbon Trail Ring Update
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.x;
  if (pid >= params.particleCount) {
    return;
  }

  var rng = pcgHash(pid ^ (params.frameIndex * 1664525u + 1013904223u));

  // 1. First-frame / Mode-switch / Density-resize clean initialization
  if (params.forceInit != 0u) {
    particles[pid] = spawnParticle(pid, &rng, true);
    return;
  }

  var p = particles[pid];
  let baseIdx = pid * TRAIL_NODES;

  // Smoothly shift all 6 trail nodes vertically when user drags z_slice slider
  if (params.fieldMode == 0u && abs(params.deltaSliceHeightM) > 1e-4) {
    for (var k = 0u; k < TRAIL_NODES; k = k + 1u) {
      var node = trails[baseIdx + k];
      node.y += params.deltaSliceHeightM;
      trails[baseIdx + k] = node;
    }
  }

  // If paused, hold positions (except solid-mask respawn if z_slice moved into a building)
  if (params.pausedFlag > 0.5) {
    if (params.fieldMode == 0u && isSolidAt(vec2<f32>(p.x, p.z))) {
      particles[pid] = spawnParticle(pid, &rng, false);
    }
    return;
  }

  let dt = params.dtSec;
  p.age += dt;

  // Dormant water particle retry check
  if (params.fieldMode == 1u && p.speed <= 1e-4) {
    if (p.age >= p.life) {
      particles[pid] = spawnParticle(pid, &rng, false);
    } else {
      particles[pid] = p;
    }
    return;
  }

  let pos = vec2<f32>(p.x, p.z);
  let halfWorld = params.worldSize * 0.5;
  let bound = halfWorld - 6.0;

  // Respawn if aged out, out of bounds, or newly engulfed by a solid building / z_slice drop
  if (
    p.age >= p.life ||
    abs(pos.x) > bound ||
    abs(pos.y) > bound ||
    isSolidAt(pos)
  ) {
    particles[pid] = spawnParticle(pid, &rng, false);
    return;
  }

  // 2. RK2 Midpoint Integration
  let stepDt = dt * params.advectScale;
  let s1 = sampleField(pos);
  let v1 = s1.xy;
  let midPos = pos + v1 * (0.5 * stepDt);

  if (abs(midPos.x) > bound || abs(midPos.y) > bound || isSolidAt(midPos)) {
    particles[pid] = spawnParticle(pid, &rng, false);
    return;
  }

  let s2 = sampleField(midPos);
  let v2 = s2.xy;
  let nextPos = pos + v2 * stepDt;

  // Validate destination against NaN, domain border, and building mask
  if (
    !(nextPos.x > -bound && nextPos.x < bound && nextPos.y > -bound && nextPos.y < bound) ||
    isSolidAt(nextPos)
  ) {
    particles[pid] = spawnParticle(pid, &rng, false);
    return;
  }

  let speed = length(v2);

  // Water mode dry-out or stall check
  if (params.fieldMode == 1u) {
    if (s2.z < 0.011 || speed < 0.012) {
      particles[pid] = spawnParticle(pid, &rng, false);
      return;
    }
  } else {
    // Wind mode: gently retire deeply trapped dead-zone particles after half-life
    if (speed < 0.12 && p.age > p.life * 0.45) {
      particles[pid] = spawnParticle(pid, &rng, false);
      return;
    }
  }

  // 3. Smooth vertical tracking & 6-node Ribbon Trail Ring Roll
  let wy = evalParticleY(nextPos, select(0.0, s2.z, params.fieldMode == 1u));
  let headNode = vec4<f32>(nextPos.x, wy, nextPos.y, speed);

  let segSpacing = select(
    clamp(speed * 1.85, 0.85, 3.0),  // water: 4.2 - 15 m ribbon length
    clamp(speed * 0.24, 1.8, 7.2),   // wind : 9.0 - 36 m ribbon length
    params.fieldMode == 0u,
  );

  let node1 = trails[baseIdx + 1u];
  let distToNode1 = length(nextPos - node1.xz);

  if (distToNode1 >= segSpacing) {
    // Roll 6-node history ring back by 1 slot
    trails[baseIdx + 5u] = trails[baseIdx + 4u];
    trails[baseIdx + 4u] = trails[baseIdx + 3u];
    trails[baseIdx + 3u] = trails[baseIdx + 2u];
    trails[baseIdx + 2u] = trails[baseIdx + 1u];
    trails[baseIdx + 1u] = trails[baseIdx + 0u];
    trails[baseIdx + 0u] = headNode;
  } else {
    // Continuous head advancement + smooth tail glide (zero frame-rate popping!)
    trails[baseIdx + 0u] = headNode;
    let moveDist = length(nextPos - pos);
    let tailPull = clamp(moveDist / max(segSpacing, 0.2), 0.0, 0.45);
    trails[baseIdx + 5u] = mix(trails[baseIdx + 5u], trails[baseIdx + 4u], tailPull);
  }

  // 4. Write updated 32-byte particle state
  p.prevX = pos.x;
  p.prevZ = pos.y;
  p.x = nextPos.x;
  p.z = nextPos.y;
  p.speed = speed;
  particles[pid] = p;
}
