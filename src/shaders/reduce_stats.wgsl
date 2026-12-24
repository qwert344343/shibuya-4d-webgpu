// Shibuya-4D WebGPU — GPU Parallel Tree Reduction, Building Flood Alerting,
// POI Sampling, Hydrological Profile Sampling & Baseline Snapshot Shader
//
// 64-byte statsOut layout (16 x u32):
//   [0] cnt_lv1        (0.05 <= h < 0.20 m)
//   [1] cnt_lv2        (0.20 <= h < 0.50 m)
//   [2] cnt_lv3        (0.50 <= h < 1.00 m)
//   [3] cnt_lv4        (h >= 1.00 m)
//   [4] maxDepth_mm
//   [5] totalVol_dm3
//   [6] totalRain_dm3
//   [7] totalDrain_dm3
//   [8] floodedBldgCnt (bldgFloodFlags[id] >= 50 mm)
//   [9] maxVel_mms
//   [10] cfl_x1000
//   [11] massErr_ppm
//   [12..15] tp, fp, fn, sqErr_sum (reserved for PLATEAU truth validation)

struct StatsUniforms {
  gridSize: u32,
  bldgCount: u32,
  numWorkgroups: u32,
  poiCount: u32,
  worldSize: f32,
  cellSize: f32,
  lastSubDt: f32,
  profileSampleCount: u32,
  profStartX: f32,
  profStartZ: f32,
  profEndX: f32,
  profEndZ: f32,
  gravity: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
};

struct PartialStat {
  cntLv1: u32,
  cntLv2: u32,
  cntLv3: u32,
  cntLv4: u32,
  maxDepthMm: u32,
  maxVelMms: u32,
  volM3: f32,
  _pad: f32,
};

// Group 0: Shared read-only simulation & geospatial inputs
@group(0) @binding(0) var<uniform> params: StatsUniforms;
@group(0) @binding(1) var<storage, read> sweState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dem: array<f32>;
@group(0) @binding(3) var<storage, read> bldgMask: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> editLayer: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> massAccum: array<vec4<f32>>;

// Group 1: Pass-specific outputs (each entry point statically uses <= 6 storage buffers total)
@group(1) @binding(0) var<storage, read_write> partialStats: array<PartialStat>;
@group(1) @binding(1) var<storage, read_write> bldgFloodFlags: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> statsOut: array<u32>;
@group(1) @binding(3) var<storage, read> poiCoords: array<vec2<f32>>;
@group(1) @binding(4) var<storage, read_write> poiOut: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> profileOut: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> baselineDepth: array<f32>;

// Shared workgroup reduction memory: 3 * 256 * 16B = 12,288 B (< 16 KB WebGPU guaranteed limit)
var<workgroup> wgU0: array<vec4<u32>, 256>;
var<workgroup> wgU1: array<vec4<u32>, 256>;
var<workgroup> wgF0: array<vec4<f32>, 256>;

fn isSolidCell(idx: u32) -> bool {
  let bldgId = bldgMask[idx].y;
  let deltaBldgH = editLayer[idx].w;
  return (bldgId > 0.5 && deltaBldgH >= -0.5) || (deltaBldgH > 0.5);
}

fn safeDepth(v: f32) -> f32 {
  return select(0.0, max(0.0, v), v >= 0.0 && v <= 40.0);
}

fn cellSpeed(ix: u32, iz: u32, N: u32, h: f32, s: vec4<f32>) -> f32 {
  if (h < 0.02) {
    return 0.0;
  }
  let idx = iz * N + ix;
  let qxW = select(0.0, sweState[idx - 1u].y, ix > 0u);
  let qyN = select(0.0, sweState[idx - N].z, iz > 0u);
  let qxC = 0.5 * (s.y + qxW);
  let qyC = 0.5 * (s.z + qyN);
  let spd = length(vec2<f32>(qxC, qyC)) / max(h, 0.05);
  return select(0.0, min(spd, 10.0), spd >= 0.0 && spd <= 100.0);
}

// ============================================================================
// Pass 1: 2D Grid Tree Reduction + Building Perimeter Flood Alert Coupling
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn reduce_grid(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) numWg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let N = params.gridSize;
  let inBounds = gid.x < N && gid.y < N;

  var cnts = vec4<u32>(0u);
  var maxVals = vec4<u32>(0u); // x = maxDepthMm, y = maxVelMms
  var vol = 0.0;

  if (inBounds) {
    let ix = gid.x;
    let iz = gid.y;
    let idx = iz * N + ix;

    let bIdF = bldgMask[idx].y;
    let deltaBldgH = editLayer[idx].w;
    let intactBldg = bIdF > 0.5 && deltaBldgH >= -0.5;
    let solid = intactBldg || (deltaBldgH > 0.5);

    if (intactBldg) {
      // Check 4 cardinal open neighbors for water pounding against this building's perimeter
      let bId = u32(round(bIdF));
      if (bId > 0u && bId < params.bldgCount) {
        var adjH: f32 = 0.0;
        if (ix > 0u && !isSolidCell(idx - 1u)) {
          adjH = max(adjH, safeDepth(sweState[idx - 1u].x));
        }
        if (ix + 1u < N && !isSolidCell(idx + 1u)) {
          adjH = max(adjH, safeDepth(sweState[idx + 1u].x));
        }
        if (iz > 0u && !isSolidCell(idx - N)) {
          adjH = max(adjH, safeDepth(sweState[idx - N].x));
        }
        if (iz + 1u < N && !isSolidCell(idx + N)) {
          adjH = max(adjH, safeDepth(sweState[idx + N].x));
        }
        if (adjH >= 0.05) {
          let mm = u32(clamp(round(adjH * 1000.0), 0.0, 40000.0));
          atomicMax(&bldgFloodFlags[bId], mm);
        }
      }
    } else if (!solid) {
      let s = sweState[idx];
      let h = safeDepth(s.x);
      let cellArea = params.cellSize * params.cellSize;
      vol = h * cellArea;

      if (h >= 1.00) {
        cnts.w = 1u;
      } else if (h >= 0.50) {
        cnts.z = 1u;
      } else if (h >= 0.20) {
        cnts.y = 1u;
      } else if (h >= 0.05) {
        cnts.x = 1u;
      }

      if (h > 0.001) {
        maxVals.x = u32(clamp(round(h * 1000.0), 0.0, 40000.0));
        let spd = cellSpeed(ix, iz, N, h, s);
        maxVals.y = u32(clamp(round(spd * 1000.0), 0.0, 10000.0));
      }
    }
  }

  wgU0[lid] = cnts;
  wgU1[lid] = maxVals;
  wgF0[lid] = vec4<f32>(vol, 0.0, 0.0, 0.0);
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgU0[lid] = wgU0[lid] + wgU0[lid + stride];
      wgU1[lid] = max(wgU1[lid], wgU1[lid + stride]);
      wgF0[lid].x = wgF0[lid].x + wgF0[lid + stride].x;
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let wgIdx = wid.y * numWg.x + wid.x;
    var p: PartialStat;
    p.cntLv1 = wgU0[0].x;
    p.cntLv2 = wgU0[0].y;
    p.cntLv3 = wgU0[0].z;
    p.cntLv4 = wgU0[0].w;
    p.maxDepthMm = wgU1[0].x;
    p.maxVelMms = wgU1[0].y;
    p.volM3 = wgF0[0].x;
    p._pad = 0.0;
    partialStats[wgIdx] = p;
  }
}

// ============================================================================
// Pass 2: Finalize 64-Byte statsOut (16 x u32) from Partial Stats + Mass Balance + Buildings
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn finalize_stats(@builtin(local_invocation_index) lid: u32) {
  var cnts = vec4<u32>(0u);
  var maxDepthMm: u32 = 0u;
  var maxVelMms: u32 = 0u;
  var floodedBldg: u32 = 0u;

  var volM3 = 0.0;
  var rainM3 = 0.0;
  var drainM3 = 0.0;
  var outAndDispM3 = 0.0;

  let nWg = params.numWorkgroups;
  for (var i: u32 = lid; i < nWg; i = i + 256u) {
    let p = partialStats[i];
    cnts.x += p.cntLv1;
    cnts.y += p.cntLv2;
    cnts.z += p.cntLv3;
    cnts.w += p.cntLv4;
    maxDepthMm = max(maxDepthMm, p.maxDepthMm);
    maxVelMms = max(maxVelMms, p.maxVelMms);
    volM3 += p.volM3;

    let m = massAccum[i];
    rainM3 += m.x;
    drainM3 += m.y;
    outAndDispM3 += m.z + m.w;
  }

  for (var b: u32 = 1u + lid; b < params.bldgCount; b = b + 256u) {
    if (atomicLoad(&bldgFloodFlags[b]) >= 50u) {
      floodedBldg += 1u;
    }
  }

  wgU0[lid] = cnts;
  wgU1[lid] = vec4<u32>(maxDepthMm, maxVelMms, floodedBldg, 0u);
  wgF0[lid] = vec4<f32>(volM3, rainM3, drainM3, outAndDispM3);
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgU0[lid] = wgU0[lid] + wgU0[lid + stride];
      wgU1[lid].x = max(wgU1[lid].x, wgU1[lid + stride].x);
      wgU1[lid].y = max(wgU1[lid].y, wgU1[lid + stride].y);
      wgU1[lid].z = wgU1[lid].z + wgU1[lid + stride].z;
      wgF0[lid] = wgF0[lid] + wgF0[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let totalVolM3 = max(0.0, wgF0[0].x);
    let totalRainM3 = max(0.0, wgF0[0].y);
    let totalDrainM3 = max(0.0, wgF0[0].z);
    let totalOutDispM3 = max(0.0, wgF0[0].w);

    let maxD = f32(wgU1[0].x) * 0.001;
    let maxV = f32(wgU1[0].y) * 0.001;
    let waveC = sqrt(params.gravity * maxD);
    let cfl = select(0.0, (maxV + waveC) * params.lastSubDt / max(params.cellSize, 0.1), maxD > 0.001);

    let expectedVol = max(0.0, totalRainM3 - totalDrainM3 - totalOutDispM3);
    var massErrPpm: u32 = 0u;
    if (totalRainM3 > 0.1) {
      let relErr = abs(totalVolM3 - expectedVol) / totalRainM3;
      massErrPpm = u32(clamp(round(relErr * 1000000.0), 0.0, 1000000.0));
    }

    let u32MaxF = 4294967040.0;
    statsOut[0] = wgU0[0].x;
    statsOut[1] = wgU0[0].y;
    statsOut[2] = wgU0[0].z;
    statsOut[3] = wgU0[0].w;
    statsOut[4] = wgU1[0].x;
    statsOut[5] = u32(clamp(round(totalVolM3 * 1000.0), 0.0, u32MaxF));
    statsOut[6] = u32(clamp(round(totalRainM3 * 1000.0), 0.0, u32MaxF));
    statsOut[7] = u32(clamp(round((totalDrainM3 + totalOutDispM3) * 1000.0), 0.0, u32MaxF));
    statsOut[8] = wgU1[0].z;
    statsOut[9] = wgU1[0].y;
    statsOut[10] = u32(clamp(round(cfl * 1000.0), 0.0, 999999.0));
    statsOut[11] = massErrPpm;
    // Reserved for PLATEAU truth validation (TP, FP, FN, sqErr_sum)
    statsOut[12] = 0u;
    statsOut[13] = 0u;
    statsOut[14] = 0u;
    statsOut[15] = 0u;
  }
}

// ============================================================================
// Pass 3: Sample 26 Key Shibuya POIs (5x5 street-front non-solid neighborhood)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn sample_pois(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.x;
  if (pid >= params.poiCount) {
    return;
  }

  let N = params.gridSize;
  let Ni = i32(N);
  let halfWorld = params.worldSize * 0.5;
  let coord = poiCoords[pid];
  let cx = clamp(i32(floor((coord.x + halfWorld) / params.cellSize)), 0, Ni - 1);
  let cz = clamp(i32(floor((coord.y + halfWorld) / params.cellSize)), 0, Ni - 1);

  var bestH: f32 = 0.0;
  var bestMaxH: f32 = 0.0;
  var bestSpeed: f32 = 0.0;
  let groundY = dem[u32(cz) * N + u32(cx)];

  // Search physical ~15m street-front window scaled by cellSize so POIs anchored inside
  // station/building footprints accurately report street-level inundation at both 1024^2 and 2048^2.
  let rad = clamp(i32(round(7.0 / max(params.cellSize, 0.5))), 3, 8);
  for (var dz: i32 = -rad; dz <= rad; dz = dz + 1) {
    let iz = clamp(cz + dz, 0, Ni - 1);
    for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
      let ix = clamp(cx + dx, 0, Ni - 1);
      let idx = u32(iz) * N + u32(ix);
      if (!isSolidCell(idx)) {
        let s = sweState[idx];
        let h = safeDepth(s.x);
        let mh = safeDepth(s.w);
        if (h > bestH) {
          bestH = h;
          bestSpeed = cellSpeed(u32(ix), u32(iz), N, h, s);
        }
        if (mh > bestMaxH) {
          bestMaxH = mh;
        }
      }
    }
  }

  poiOut[pid] = vec4<f32>(bestH, bestSpeed, bestMaxH, groundY);
}

// ============================================================================
// Pass 4: Dynamic Hydrological Longitudinal Profile Sampling (128 points @ 20 Hz)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn sample_profile(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sid = gid.x;
  let count = params.profileSampleCount;
  if (sid >= count) {
    return;
  }

  let t = select(0.0, f32(sid) / f32(count - 1u), count > 1u);
  let wx = mix(params.profStartX, params.profEndX, t);
  let wz = mix(params.profStartZ, params.profEndZ, t);

  let N = params.gridSize;
  let Nf = f32(N);
  let halfWorld = params.worldSize * 0.5;
  let gx = clamp((wx + halfWorld) / params.cellSize - 0.5, 0.0, Nf - 1.0001);
  let gz = clamp((wz + halfWorld) / params.cellSize - 0.5, 0.0, Nf - 1.0001);
  let x0 = u32(floor(gx));
  let z0 = u32(floor(gz));
  let x1 = min(N - 1u, x0 + 1u);
  let z1 = min(N - 1u, z0 + 1u);
  let tx = gx - f32(x0);
  let tz = gz - f32(z0);

  let i00 = z0 * N + x0;
  let i10 = z0 * N + x1;
  let i01 = z1 * N + x0;
  let i11 = z1 * N + x1;

  // Bilinear DEM bed elevation
  let bedElev = mix(
    mix(dem[i00], dem[i10], tx),
    mix(dem[i01], dem[i11], tx),
    tz,
  );

  // Floodwall height at nearest cell
  let nearX = u32(clamp(round(gx), 0.0, Nf - 1.0));
  let nearZ = u32(clamp(round(gz), 0.0, Nf - 1.0));
  let nearIdx = nearZ * N + nearX;
  let wallH = max(0.0, editLayer[nearIdx].x);

  // Solid-masked bilinear water depth & velocity
  let w00 = select((1.0 - tx) * (1.0 - tz), 0.0, isSolidCell(i00));
  let w10 = select(tx * (1.0 - tz), 0.0, isSolidCell(i10));
  let w01 = select((1.0 - tx) * tz, 0.0, isSolidCell(i01));
  let w11 = select(tx * tz, 0.0, isSolidCell(i11));
  let wSum = w00 + w10 + w01 + w11;

  var depth = 0.0;
  var speed = 0.0;
  if (wSum > 1e-4) {
    let h00 = safeDepth(sweState[i00].x);
    let h10 = safeDepth(sweState[i10].x);
    let h01 = safeDepth(sweState[i01].x);
    let h11 = safeDepth(sweState[i11].x);
    depth = (h00 * w00 + h10 * w10 + h01 * w01 + h11 * w11) / wSum;

    let v00 = cellSpeed(x0, z0, N, h00, sweState[i00]);
    let v10 = cellSpeed(x1, z0, N, h10, sweState[i10]);
    let v01 = cellSpeed(x0, z1, N, h01, sweState[i01]);
    let v11 = cellSpeed(x1, z1, N, h11, sweState[i11]);
    speed = (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) / wSum;
  }

  profileOut[sid] = vec4<f32>(bedElev, depth, speed, wallH);
}

// ============================================================================
// Pass 5: Capture Baseline Depth Snapshot (gridSize^2 x f32) for A/B & Curtain
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn capture_baseline(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = params.gridSize;
  if (gid.x >= N || gid.y >= N) {
    return;
  }
  let idx = gid.y * N + gid.x;
  baselineDepth[idx] = select(safeDepth(sweState[idx].x), 0.0, isSolidCell(idx));
}
