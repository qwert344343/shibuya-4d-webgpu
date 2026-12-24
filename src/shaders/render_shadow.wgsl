// Shibuya-4D WebGPU — Cascaded Shadow Map (CSM 2 Cascades x 2048^2) Depth Caster Shader
// Renders:
//   - vs_buildings: 7,999 PLATEAU 13113 LoD2 buildings (32B vertex stride, respects bldgDemolished culling!)
//   - vs_whatif:    What-If opaque 3D floodwalls & newly constructed skyscrapers (40B vertex stride)

struct ShadowUniforms {
  lightViewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow: ShadowUniforms;
@group(0) @binding(1) var<storage, read> bldgDemolished: array<u32>;

struct BuildingVertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) bldgId: f32,
  @location(3) relHeight01: f32,
};

struct WhatIfVertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) matTag: f32,
};

@vertex
fn vs_buildings(in: BuildingVertexIn) -> @builtin(position) vec4<f32> {
  let id = u32(max(0.0, round(in.bldgId)));
  let demoLen = arrayLength(&bldgDemolished);
  if (id > 0u && id < demoLen && bldgDemolished[id] != 0u) {
    // Demolished building immediately stops casting shadows
    return vec4<f32>(0.0, 0.0, -2.0, 1.0);
  }
  return shadow.lightViewProj * vec4<f32>(in.pos, 1.0);
}

@vertex
fn vs_whatif(in: WhatIfVertexIn) -> @builtin(position) vec4<f32> {
  return shadow.lightViewProj * vec4<f32>(in.pos, 1.0);
}
