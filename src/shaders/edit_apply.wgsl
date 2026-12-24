// Shibuya-4D WebGPU — Real-Time What-If Spatial Edit Compute Shader
// Writes directly to the zero-copy editLayer buffer:
//   vec4<f32> = [deltaZ_wall (m), deltaI_mmh, deltaD_mmh, deltaBldgH (m; < -0.5 = demolish)]
// Parameterized by gridSize / worldSize / cellSize for seamless 1024^2 -> 2048^2 scaling.

struct EditApplyUniforms {
  gridSize: u32,
  opType: u32,        // 1=floodwall seg, 2=build tower, 3=demolish bldg, 4=sponge seg, 5=pump station
  targetBldgId: u32,  // used when opType == 3
  _pad0: u32,
  worldSize: f32,
  cellSize: f32,
  p0x: f32,
  p0z: f32,
  p1x: f32,
  p1z: f32,
  radius: f32,
  value: f32,
  _reserved: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: EditApplyUniforms;
@group(0) @binding(1) var<storage, read_write> editLayer: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bldgMask: array<vec2<f32>>;

fn distPointToSegment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let ab = b - a;
  let lenSq = dot(ab, ab);
  if (lenSq < 1e-6) {
    return length(p - a);
  }
  let t = clamp(dot(p - a, ab) / lenSq, 0.0, 1.0);
  let proj = a + ab * t;
  return length(p - proj);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = params.gridSize;
  if (gid.x >= N || gid.y >= N) {
    return;
  }

  let ix = gid.x;
  let iz = gid.y;
  let idx = iz * N + ix;

  let halfWorld = params.worldSize * 0.5;
  let wx = -halfWorld + (f32(ix) + 0.5) * params.cellSize;
  let wz = -halfWorld + (f32(iz) + 0.5) * params.cellSize;
  let p = vec2<f32>(wx, wz);

  var cur = editLayer[idx];

  if (params.opType == 1u) {
    // Floodwall / Levee polyline segment -> write deltaZ_wall (edit.x)
    let a = vec2<f32>(params.p0x, params.p0z);
    let b = vec2<f32>(params.p1x, params.p1z);
    let d = distPointToSegment(p, a, b);
    // Guarantee minimum half-width >= 0.85 * cellSize so diagonal walls are strictly watertight
    let effRadius = max(params.radius, params.cellSize * 0.85);
    if (d <= effRadius) {
      cur.x = max(cur.x, params.value);
      editLayer[idx] = cur;
    }
  } else if (params.opType == 2u) {
    // Construct new skyscraper -> write deltaBldgH (edit.w > 0.5)
    let halfW = max(params.p1x, params.cellSize);
    let halfD = max(params.p1z, params.cellSize);
    if (abs(wx - params.p0x) <= halfW && abs(wz - params.p0z) <= halfD) {
      cur.w = max(cur.w, params.value);
      editLayer[idx] = cur;
    }
  } else if (params.opType == 3u) {
    // Demolish existing PLATEAU building -> write deltaBldgH = -1.0 on matching bldgId
    let bId = u32(max(0.0, round(bldgMask[idx].y)));
    if (params.targetBldgId > 0u && bId == params.targetBldgId) {
      cur.w = -1.0;
      editLayer[idx] = cur;
    }
  } else if (params.opType == 4u) {
    // Sponge city permeable surface stroke -> write deltaI_mmh (edit.y)
    let a = vec2<f32>(params.p0x, params.p0z);
    let b = vec2<f32>(params.p1x, params.p1z);
    let d = distPointToSegment(p, a, b);
    let r = max(params.radius, params.cellSize);
    if (d <= r) {
      let falloff = smoothstep(0.0, 0.25, clamp(1.0 - d / r, 0.0, 1.0));
      cur.y = max(cur.y, params.value * falloff);
      editLayer[idx] = cur;
    }
  } else if (params.opType == 5u) {
    // Emergency drainage pump station -> additive radial deltaD_mmh (edit.z)
    let center = vec2<f32>(params.p0x, params.p0z);
    let d = length(p - center);
    let r = max(params.radius, params.cellSize);
    if (d <= r) {
      let norm = 1.0 - d / r;
      let radialWeight = 0.28 + 0.72 * norm;
      cur.z = min(cur.z + params.value * radialWeight, 1500.0);
      editLayer[idx] = cur;
    }
  }
}
