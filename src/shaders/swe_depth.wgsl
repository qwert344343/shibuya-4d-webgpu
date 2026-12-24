// Shibuya-4D WebGPU — Mass-Conserving Depth & Source/Sink Continuity Solver + Static Pre-Bake
// Entry points:
//   - bake_static: Combines dem + bldgMask + surfaceParams + editLayer into compact sweStatic (64 MB @ 2048^2)
//                  whenever What-If edits mutate editLayer (0.15ms), cutting per-substep DRAM reads by >2x!
//   - main:        Mass-conserving continuity update dh/dt = -(dqx/dx + dqy/dz) + R(t) - I - D
//                  + race-free workgroup reduction into massAccum[wgIdx].

struct SweUniforms {
  gridSize: u32,
  substepIndex: u32,
  flags: u32,
  _pad0: u32,
  dx: f32,
  dt: f32,
  gravity: f32,
  rainRateMs: f32,
  minDepth: f32,
  maxVel: f32,
  theta: f32,
  simTimeSec: f32,
  _reserved: vec4<f32>,
};

// Depth pass bindings (Group 0)
@group(0) @binding(0) var<uniform> sim: SweUniforms;
@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> stateOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sweStatic: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> massAccum: array<vec4<f32>>;

// Bake-static pass bindings (Group 1 — separate binding group so single WGSL module compiles cleanly)
@group(1) @binding(0) var<storage, read> demIn: array<f32>;
@group(1) @binding(1) var<storage, read> bldgMaskIn: array<vec2<f32>>;
@group(1) @binding(2) var<storage, read> surfaceParamsIn: array<u32>;
@group(1) @binding(3) var<storage, read> editLayerIn: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> sweStaticOut: array<vec4<f32>>;

const MMH_TO_MS: f32 = 1.0 / 3600000.0;

var<workgroup> wgMass: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn bake_static(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = sim.gridSize;
  if (gid.x >= N || gid.y >= N) {
    return;
  }
  let idx = gid.y * N + gid.x;

  let bldgId = bldgMaskIn[idx].y;
  let edit = editLayerIn[idx];
  let isSolid = (bldgId > 0.5 && edit.w >= -0.5) || (edit.w > 0.5);

  let effBed = demIn[idx] + max(0.0, edit.x);

  let packed = surfaceParamsIn[idx];
  let rByte = f32(packed & 0xFFu);
  let gByte = f32((packed >> 8u) & 0xFFu);
  let bByte = f32((packed >> 16u) & 0xFFu);

  let nVal = 0.01 + (rByte / 255.0) * 0.09;
  let baseI_mmh = (gByte / 255.0) * 80.0;
  let baseD_mmh = (bByte / 255.0) * 150.0;
  let totalI = max(0.0, baseI_mmh + edit.y);
  let totalD = max(0.0, baseD_mmh + edit.z);
  let sinkMs = (totalI + totalD) * MMH_TO_MS;

  sweStaticOut[idx] = vec4<f32>(effBed, nVal * nVal, sinkMs, select(0.0, 1.0, isSolid));
}

fn openOutflow(h: f32, dt: f32, dx: f32) -> f32 {
  if (h <= sim.minDepth) {
    return 0.0;
  }
  let qCrit = 0.5 * h * sqrt(sim.gravity * h);
  let qLim = 0.24 * h * dx / max(dt, 1e-4);
  let q = min(qCrit, qLim);
  return select(0.0, q, q >= 0.0 && q <= 1e4);
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) numWg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let N = sim.gridSize;
  let inBounds = gid.x < N && gid.y < N;
  var localMass = vec4<f32>(0.0);

  if (inBounds) {
    let ix = gid.x;
    let iz = gid.y;
    let idx = iz * N + ix;
    let dx = sim.dx;
    let cellArea = dx * dx;

    let st = sweStatic[idx];
    if (st.w > 0.5) {
      let displacedH = max(0.0, stateIn[idx].w);
      stateOut[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      localMass = vec4<f32>(0.0, 0.0, 0.0, displacedH * cellArea);
    } else {
      let sI = stateIn[idx];
      let hOld = select(0.0, max(0.0, sI.x), sI.x >= 0.0 && sI.x <= 40.0);
      let qxE = select(0.0, sI.y, abs(sI.y) <= 1e4);
      let qyS = select(0.0, sI.z, abs(sI.z) <= 1e4);
      let maxHOld = select(hOld, max(sI.w, hOld), sI.w >= 0.0 && sI.w <= 40.0);

      let dt = max(sim.dt, 1e-4);
      let openBoundary = (sim.flags & 1u) != 0u;

      var qxW: f32 = 0.0;
      if (ix > 0u) {
        let rawW = stateIn[idx - 1u].y;
        qxW = select(0.0, rawW, abs(rawW) <= 1e4);
      } else if (openBoundary) {
        qxW = -openOutflow(hOld, dt, dx);
      }

      var qyN: f32 = 0.0;
      if (iz > 0u) {
        let rawN = stateIn[idx - N].z;
        qyN = select(0.0, rawN, abs(rawN) <= 1e4);
      } else if (openBoundary) {
        qyN = -openOutflow(hOld, dt, dx);
      }

      let divQ = (qxE - qxW + qyS - qyN) / dx;
      let hAfterDiv = max(0.0, hOld - dt * divQ);

      let dRain = sim.rainRateMs * dt;
      let avail = hAfterDiv + dRain;
      let dSinkActual = min(avail, st.z * dt);
      let hNewRaw = avail - dSinkActual;
      let hNew = select(0.0, min(hNewRaw, 40.0), hNewRaw > 0.0 && hNewRaw < 1e6);

      var boundaryOutFlux: f32 = 0.0;
      if (ix + 1u == N) {
        boundaryOutFlux += qxE;
      }
      if (ix == 0u) {
        boundaryOutFlux += -qxW;
      }
      if (iz + 1u == N) {
        boundaryOutFlux += qyS;
      }
      if (iz == 0u) {
        boundaryOutFlux += -qyN;
      }
      let dOutflowVol = boundaryOutFlux * dt * dx;
      let cappedLoss = max(0.0, hNewRaw - hNew) * cellArea;

      localMass = vec4<f32>(
        dRain * cellArea,
        dSinkActual * cellArea,
        dOutflowVol,
        cappedLoss,
      );

      let maxHNew = max(maxHOld, hNew);
      stateOut[idx] = vec4<f32>(hNew, qxE, qyS, maxHNew);
    }
  }

  wgMass[lid] = localMass;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgMass[lid] = wgMass[lid] + wgMass[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let wgIdx = wid.y * numWg.x + wid.x;
    massAccum[wgIdx] = massAccum[wgIdx] + wgMass[0];
  }
}
