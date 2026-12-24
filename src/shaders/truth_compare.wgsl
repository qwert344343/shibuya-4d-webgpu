// Shibuya-4D WebGPU — GPU Per-Pixel PLATEAU Official Truth Validation Engine
//
// Compares 2048^2 SWE max_h (sweState[idx].w) against official PLATEAU 13113
// hazard_truth.f32 on all open-ground (non-building) cells using two-stage
// workgroup tree reduction:
//   - Pass 1 (reduce_truth): 16x16 workgroups accumulate (tp, fp, fn, tn, sqErrSum, biasSum)
//   - Pass 2 (finalize_truth): single 256-thread workgroup writes:
//       * statsOut[12..15] = [tp, fp, fn, sqErr_sum_x100]
//       * Extended 32-byte truthOut [tp, fp, fn, tn, bitcast<u32>(sqErrSum), bitcast<u32>(biasSum), simWet, truthWet]
//
// Zero CPU loops, zero stall, 100% grid-size parameterized (1024^2 or 2048^2).

struct TruthUniforms {
  gridSize: u32,
  numWorkgroups: u32,
  useMaxH: u32,      // 1 = compare sweState.w (max_h), 0 = compare live sweState.x (h)
  _pad0: u32,
  wetThresholdM: f32, // default 0.05 m
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
};

struct TruthPartial {
  tp: u32,
  fp: u32,
  fn_cnt: u32,
  tn: u32,
  sqErrSum: f32,
  biasSum: f32,
  simWet: u32,
  truthWet: u32,
};

@group(0) @binding(0) var<uniform> params: TruthUniforms;
@group(0) @binding(1) var<storage, read> sweState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> hazardTruth: array<f32>;
@group(0) @binding(3) var<storage, read> bldgMask: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> editLayer: array<vec4<f32>>;

@group(1) @binding(0) var<storage, read_write> partials: array<TruthPartial>;
@group(1) @binding(1) var<storage, read_write> statsOut: array<u32>;
@group(1) @binding(2) var<storage, read_write> truthOut: array<u32>;

// Shared workgroup reduction memory: 256 * (16 + 8 + 8) = 8,192 B (< 16 KB limit)
var<workgroup> wgCounts: array<vec4<u32>, 256>; // tp, fp, fn, tn
var<workgroup> wgErrs: array<vec2<f32>, 256>;   // sqErrSum, biasSum
var<workgroup> wgWets: array<vec2<u32>, 256>;   // simWet, truthWet

fn isSolidCell(idx: u32) -> bool {
  let bldgId = bldgMask[idx].y;
  let deltaBldgH = editLayer[idx].w;
  return (bldgId > 0.5 && deltaBldgH >= -0.5) || (deltaBldgH > 0.5);
}

fn safeDepth(v: f32) -> f32 {
  return select(0.0, max(0.0, v), v >= 0.0 && v <= 40.0);
}

// ============================================================================
// Pass 1: 2D Grid Per-Pixel Comparison & Shared-Memory Workgroup Tree Reduction
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn reduce_truth(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) numWg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let N = params.gridSize;
  var c = vec4<u32>(0u);
  var e = vec2<f32>(0.0);
  var w = vec2<u32>(0u);

  if (gid.x < N && gid.y < N) {
    let idx = gid.y * N + gid.x;
    if (!isSolidCell(idx)) {
      let s = sweState[idx];
      let simH = safeDepth(select(s.x, max(s.x, s.w), params.useMaxH != 0u));
      let truthH = safeDepth(hazardTruth[idx]);
      let thresh = params.wetThresholdM;

      let simWet = simH >= thresh;
      let truthWet = truthH >= thresh;

      if (simWet) {
        w.x = 1u;
      }
      if (truthWet) {
        w.y = 1u;
      }

      if (simWet && truthWet) {
        c.x = 1u; // TP
      } else if (simWet && !truthWet) {
        c.y = 1u; // FP
      } else if (!simWet && truthWet) {
        c.z = 1u; // FN
      } else {
        c.w = 1u; // TN
      }

      if (simWet || truthWet) {
        let diff = simH - truthH;
        e.x = diff * diff;
        e.y = diff;
      }
    }
  }

  wgCounts[lid] = c;
  wgErrs[lid] = e;
  wgWets[lid] = w;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgCounts[lid] = wgCounts[lid] + wgCounts[lid + stride];
      wgErrs[lid] = wgErrs[lid] + wgErrs[lid + stride];
      wgWets[lid] = wgWets[lid] + wgWets[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let wgIdx = wid.y * numWg.x + wid.x;
    var p: TruthPartial;
    p.tp = wgCounts[0].x;
    p.fp = wgCounts[0].y;
    p.fn_cnt = wgCounts[0].z;
    p.tn = wgCounts[0].w;
    p.sqErrSum = wgErrs[0].x;
    p.biasSum = wgErrs[0].y;
    p.simWet = wgWets[0].x;
    p.truthWet = wgWets[0].y;
    partials[wgIdx] = p;
  }
}

// ============================================================================
// Pass 2: Finalize statsOut[12..15] & Extended 32-Byte Truth Validation Output
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn finalize_truth(@builtin(local_invocation_index) lid: u32) {
  var c = vec4<u32>(0u);
  var e = vec2<f32>(0.0);
  var w = vec2<u32>(0u);

  let nWg = params.numWorkgroups;
  for (var i: u32 = lid; i < nWg; i = i + 256u) {
    let p = partials[i];
    c.x += p.tp;
    c.y += p.fp;
    c.z += p.fn_cnt;
    c.w += p.tn;
    e.x += p.sqErrSum;
    e.y += p.biasSum;
    w.x += p.simWet;
    w.y += p.truthWet;
  }

  wgCounts[lid] = c;
  wgErrs[lid] = e;
  wgWets[lid] = w;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid < stride) {
      wgCounts[lid] = wgCounts[lid] + wgCounts[lid + stride];
      wgErrs[lid] = wgErrs[lid] + wgErrs[lid + stride];
      wgWets[lid] = wgWets[lid] + wgWets[lid + stride];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let tp = wgCounts[0].x;
    let fp = wgCounts[0].y;
    let fnCnt = wgCounts[0].z;
    let tn = wgCounts[0].w;
    let sqErrSum = max(0.0, wgErrs[0].x);
    let biasSum = wgErrs[0].y;

    // Write directly into the 64-byte statsOut[12..15]
    // Scaled by 100 (0.01 m^2 resolution) so even 2M union cells never overflow u32.
    statsOut[12] = tp;
    statsOut[13] = fp;
    statsOut[14] = fnCnt;
    statsOut[15] = u32(clamp(round(sqErrSum * 100.0), 0.0, 4294967040.0));

    // Extended exact f32 metrics for TruthValidator (32 bytes = 8 x u32)
    truthOut[0] = tp;
    truthOut[1] = fp;
    truthOut[2] = fnCnt;
    truthOut[3] = tn;
    truthOut[4] = bitcast<u32>(sqErrSum);
    truthOut[5] = bitcast<u32>(biasSum);
    truthOut[6] = wgWets[0].x;
    truthOut[7] = wgWets[0].y;
  }
}
