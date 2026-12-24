// Shibuya-4D WebGPU — Local Inertial Shallow Water Flux Solver
// Implements Bates et al. (2010) / de Almeida et al. (2012) LISFLOOD-FP formulation using
// pre-baked sweStatic [effectiveBed, manningN_sq, totalSinkMs, isSolidFlag] for 2x lower DRAM bandwidth at 2048^2.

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

@group(0) @binding(0) var<uniform> sim: SweUniforms;
@group(0) @binding(1) var<storage, read> stateIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> stateOut: array<vec4<f32>>;
// Pre-baked per-cell static hydraulic descriptor: [effectiveBed, manningN^2, totalSinkMs, isSolid (0/1)]
@group(0) @binding(3) var<storage, read> sweStatic: array<vec4<f32>>;

fn sanitizeFinite(v: f32, limit: f32) -> f32 {
  return select(0.0, clamp(v, -limit, limit), v >= -limit && v <= limit);
}

fn computeFaceFlux(
  hI: f32,
  zI: f32,
  n2I: f32,
  hJ: f32,
  zJ: f32,
  n2J: f32,
  qStar: f32,
  dt: f32,
  dx: f32,
) -> f32 {
  let etaI = zI + hI;
  let etaJ = zJ + hJ;
  let hFlow = max(etaI, etaJ) - max(zI, zJ);

  if (hFlow <= sim.minDepth) {
    return 0.0;
  }

  let n2Face = 0.5 * (n2I + n2J);
  let slope = (etaJ - etaI) / dx;

  // Bates (2010) semi-implicit local inertial momentum equation
  let h73 = pow(max(hFlow, 1e-3), 2.3333333);
  let friction = sim.gravity * dt * n2Face * abs(qStar) / h73;
  let denom = clamp(1.0 + friction, 1.0, 1e12);
  var q = (qStar - sim.gravity * hFlow * dt * slope) / denom;

  // Physical velocity & sub-CFL guard
  let cflVel = 0.48 * dx / max(dt, 1e-4);
  let qVelCap = hFlow * min(sim.maxVel, cflVel);
  q = clamp(q, -qVelCap, qVelCap);

  // Strict anti-drying donor flux limiter (sum of 4 outgoing faces <= 0.96 * h_donor)
  let maxOutI = 0.24 * hI * dx / max(dt, 1e-4);
  let maxOutJ = 0.24 * hJ * dx / max(dt, 1e-4);
  q = clamp(q, -maxOutJ, maxOutI);

  return sanitizeFinite(q, 1e4);
}

fn openOutflow(h: f32, dt: f32, dx: f32) -> f32 {
  if (h <= sim.minDepth) {
    return 0.0;
  }
  let qCrit = 0.5 * h * sqrt(sim.gravity * h);
  let qLim = 0.24 * h * dx / max(dt, 1e-4);
  return sanitizeFinite(min(qCrit, qLim), 1e4);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = sim.gridSize;
  if (gid.x >= N || gid.y >= N) {
    return;
  }

  let ix = gid.x;
  let iz = gid.y;
  let idx = iz * N + ix;

  let stI = sweStatic[idx];
  if (stI.w > 0.5) {
    let sPrev = stateIn[idx];
    let displacedH = select(0.0, max(0.0, sPrev.x), sPrev.x > 0.0 && sPrev.x <= 40.0);
    stateOut[idx] = vec4<f32>(0.0, 0.0, 0.0, displacedH);
    return;
  }

  let sI = stateIn[idx];
  let hI = select(0.0, max(0.0, sI.x), sI.x >= 0.0 && sI.x <= 40.0);
  let maxHI = select(hI, max(sI.w, hI), sI.w >= 0.0 && sI.w <= 40.0);
  let zI = stI.x;
  let n2I = stI.y;
  let dt = max(sim.dt, 1e-4);
  let dx = sim.dx;

  // --- East face flux qx between (ix, iz) and (ix + 1, iz) ---
  var qxNew: f32 = 0.0;
  if (ix + 1u < N) {
    let idxE = idx + 1u;
    let stE = sweStatic[idxE];
    if (stE.w <= 0.5) {
      let sE = stateIn[idxE];
      let hE = select(0.0, max(0.0, sE.x), sE.x >= 0.0 && sE.x <= 40.0);
      if (hI > sim.minDepth || hE > sim.minDepth) {
        let qC = sanitizeFinite(sI.y, 1e4);
        var qL = qC;
        if (ix > 0u && sweStatic[idx - 1u].w <= 0.5) {
          qL = sanitizeFinite(stateIn[idx - 1u].y, 1e4);
        }
        var qR = qC;
        if (ix + 2u < N && sweStatic[idxE + 1u].w <= 0.5) {
          qR = sanitizeFinite(sE.y, 1e4);
        }
        let qStar = sim.theta * qC + 0.5 * (1.0 - sim.theta) * (qL + qR);
        qxNew = computeFaceFlux(hI, zI, n2I, hE, stE.x, stE.y, qStar, dt, dx);
      }
    }
  } else if ((sim.flags & 1u) != 0u) {
    qxNew = openOutflow(hI, dt, dx);
  }

  // --- South face flux qy between (ix, iz) and (ix, iz + 1) ---
  var qyNew: f32 = 0.0;
  if (iz + 1u < N) {
    let idxS = idx + N;
    let stS = sweStatic[idxS];
    if (stS.w <= 0.5) {
      let sS = stateIn[idxS];
      let hS = select(0.0, max(0.0, sS.x), sS.x >= 0.0 && sS.x <= 40.0);
      if (hI > sim.minDepth || hS > sim.minDepth) {
        let qC = sanitizeFinite(sI.z, 1e4);
        var qU = qC;
        if (iz > 0u && sweStatic[idx - N].w <= 0.5) {
          qU = sanitizeFinite(stateIn[idx - N].z, 1e4);
        }
        var qD = qC;
        if (iz + 2u < N && sweStatic[idxS + N].w <= 0.5) {
          qD = sanitizeFinite(sS.z, 1e4);
        }
        let qStar = sim.theta * qC + 0.5 * (1.0 - sim.theta) * (qU + qD);
        qyNew = computeFaceFlux(hI, zI, n2I, hS, stS.x, stS.y, qStar, dt, dx);
      }
    }
  } else if ((sim.flags & 1u) != 0u) {
    qyNew = openOutflow(hI, dt, dx);
  }

  stateOut[idx] = vec4<f32>(hI, qxNew, qyNew, maxHI);
}
