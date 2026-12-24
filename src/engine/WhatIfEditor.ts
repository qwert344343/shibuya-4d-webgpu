/**
 * Shibuya-4D WebGPU — Real-Time What-If Spatial Editor & 3D Infrastructure Overlay
 *
 * Implements 4 real-time GPU spatial brushes writing directly to the zero-copy editLayer buffer
 * (vec4<f32>: [deltaZ_wall, deltaI_mmh, deltaD_mmh, deltaBldgH]) + Undo / Clear All:
 *   1. Floodwall / Levee polyline (deltaZ_wall: 0.5 - 5.0 m) + extruded 3D barrier mesh
 *   2. Construct / Demolish Skyscraper (deltaBldgH: +30..250 m or -1.0 demolish) + 3D tower mesh
 *   3. Sponge City permeable brush (deltaI_mmh: +40..200 mm/h) + terrain emerald highlight
 *   4. Emergency Pump Station (deltaD_mmh: +150..600 mm/h) + 3D beacon & terrain ripples
 * Plus live 3D drag preview & glowing Hydrological Profile transect curtain.
 */

import editApplyCode from '../shaders/edit_apply.wgsl?raw';
import renderWhatIfCode from '../shaders/render_whatif.wgsl?raw';
import {
  DEFAULT_WHATIF_PARAMS,
  type BuildTowerOperation,
  type DemolishBuildingOperation,
  type FloodwallOperation,
  type ProfileSegment,
  type PumpStationOperation,
  type SpongeStrokeOperation,
  type WhatIfOperation,
  type WhatIfSummary,
  type WhatIfToolParams,
  type WhatIfToolType,
} from '../types/sim';
import type { GpuShibuyaAssets } from './DataLoader';

const EDIT_UNIFORM_BYTES = 64; // 16 x 4B
const WORKGROUP_SIZE = 16;
const VERTEX_FLOATS = 10; // [pos3, norm3, col3, matTag]
const VERTEX_STRIDE = VERTEX_FLOATS * 4; // 40 bytes

const OP_FLOODWALL = 1;
const OP_BUILD_TOWER = 2;
const OP_DEMOLISH_BLDG = 3;
const OP_SPONGE = 4;
const OP_PUMP = 5;

interface MeshBuilder {
  verts: number[];
  indices: number[];
}

function createMeshBuilder(): MeshBuilder {
  return { verts: [], indices: [] };
}

function pushVertex(
  mb: MeshBuilder,
  px: number,
  py: number,
  pz: number,
  nx: number,
  ny: number,
  nz: number,
  r: number,
  g: number,
  b: number,
  matTag: number,
): number {
  const idx = mb.verts.length / VERTEX_FLOATS;
  mb.verts.push(px, py, pz, nx, ny, nz, r, g, b, matTag);
  return idx;
}

function pushQuad(
  mb: MeshBuilder,
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  n: [number, number, number],
  col: [number, number, number],
  matTag: number,
): void {
  const i0 = pushVertex(mb, p0[0], p0[1], p0[2], n[0], n[1], n[2], col[0], col[1], col[2], matTag);
  const i1 = pushVertex(mb, p1[0], p1[1], p1[2], n[0], n[1], n[2], col[0], col[1], col[2], matTag);
  const i2 = pushVertex(mb, p2[0], p2[1], p2[2], n[0], n[1], n[2], col[0], col[1], col[2], matTag);
  const i3 = pushVertex(mb, p3[0], p3[1], p3[2], n[0], n[1], n[2], col[0], col[1], col[2], matTag);
  mb.indices.push(i0, i1, i2, i0, i2, i3);
}

function pushBox(
  mb: MeshBuilder,
  cx: number,
  baseY: number,
  cz: number,
  w: number,
  h: number,
  d: number,
  col: [number, number, number],
  matTag: number,
): void {
  const hw = w * 0.5;
  const hd = d * 0.5;
  const y0 = baseY;
  const y1 = baseY + h;
  const x0 = cx - hw;
  const x1 = cx + hw;
  const z0 = cz - hd;
  const z1 = cz + hd;

  // +Y Top
  pushQuad(mb, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], col, matTag);
  // +Z South
  pushQuad(mb, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], col, matTag);
  // -Z North
  pushQuad(mb, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], col, matTag);
  // +X East
  pushQuad(mb, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], col, matTag);
  // -X West
  pushQuad(mb, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], col, matTag);
}

function pushPrismSegment(
  mb: MeshBuilder,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  halfWidth: number,
  height: number,
  col: [number, number, number],
  matTag: number,
): void {
  const dx = bx - ax;
  const dz = bz - az;
  const len = Math.hypot(dx, dz);
  if (len < 0.2) return;
  const nx = -dz / len;
  const nz = dx / len;
  const ox = nx * halfWidth;
  const oz = nz * halfWidth;

  const yBaseA = ay - 0.6;
  const yTopA = ay + height;
  const yBaseB = by - 0.6;
  const yTopB = by + height;

  // Left side
  pushQuad(
    mb,
    [ax + ox, yBaseA, az + oz],
    [bx + ox, yBaseB, bz + oz],
    [bx + ox, yTopB, bz + oz],
    [ax + ox, yTopA, az + oz],
    [nx, 0, nz],
    col,
    matTag,
  );
  // Right side
  pushQuad(
    mb,
    [bx - ox, yBaseB, bz - oz],
    [ax - ox, yBaseA, az - oz],
    [ax - ox, yTopA, az - oz],
    [bx - ox, yTopB, bz - oz],
    [-nx, 0, -nz],
    col,
    matTag,
  );
  // Top cap
  pushQuad(
    mb,
    [ax - ox, yTopA, az - oz],
    [ax + ox, yTopA, az + oz],
    [bx + ox, yTopB, bz + oz],
    [bx - ox, yTopB, bz - oz],
    [0, 1, 0],
    col,
    matTag,
  );
  // Start & end caps
  const tx = dx / len;
  const tz = dz / len;
  pushQuad(
    mb,
    [ax - ox, yBaseA, az - oz],
    [ax + ox, yBaseA, az + oz],
    [ax + ox, yTopA, az + oz],
    [ax - ox, yTopA, az - oz],
    [-tx, 0, -tz],
    col,
    matTag,
  );
  pushQuad(
    mb,
    [bx + ox, yBaseB, bz + oz],
    [bx - ox, yBaseB, bz - oz],
    [bx - ox, yTopB, bz - oz],
    [bx + ox, yTopB, bz + oz],
    [tx, 0, tz],
    col,
    matTag,
  );
}

interface DynamicMeshGpu {
  vb: GPUBuffer | null;
  ib: GPUBuffer | null;
  indexCount: number;
}

export class WhatIfEditor {
  private readonly device: GPUDevice;
  private readonly assets: GpuShibuyaAssets;
  private readonly editLayerBuffer: GPUBuffer;
  private readonly gridSize: number;
  private readonly worldSize: number;
  private readonly halfWorld: number;
  private readonly cellSize: number;
  private readonly dispatchGroups: number;

  // Compute pipeline for writing to editLayer
  private readonly editUniformBuffer: GPUBuffer;
  private readonly editUniformRaw = new ArrayBuffer(EDIT_UNIFORM_BYTES);
  private readonly editUniformU32 = new Uint32Array(this.editUniformRaw);
  private readonly editUniformF32 = new Float32Array(this.editUniformRaw);
  private readonly editPipeline: GPUComputePipeline;
  private readonly editBindGroup: GPUBindGroup;

  // Render pipelines for 3D floodwalls, skyscrapers, pump beacons, & translucent profile/previews
  // Dual variants: 4x MSAA (Ultra HDR) & 1x (Balanced HDR) for instant zero-stall switching
  private readonly opaquePipelineMsaa: GPURenderPipeline;
  private readonly opaquePipelineSingle: GPURenderPipeline;
  private readonly translucentPipelineMsaa: GPURenderPipeline;
  private readonly translucentPipelineSingle: GPURenderPipeline;
  private readonly renderBindGroup: GPUBindGroup;

  private opaqueMesh: DynamicMeshGpu = { vb: null, ib: null, indexCount: 0 };
  private translucentMesh: DynamicMeshGpu = { vb: null, ib: null, indexCount: 0 };
  private opaqueMeshBytes = 0;
  private translucentMeshBytes = 0;
  private geometryDirty = false;

  // Tool & command history state
  private activeTool: WhatIfToolType = 'none';
  private params: WhatIfToolParams = { ...DEFAULT_WHATIF_PARAMS };
  private operations: WhatIfOperation[] = [];
  private nextOpId = 1;
  private readonly demolishedFlagsCpu: Uint32Array;

  // Active in-progress drag / profile line
  private activeFloodwallPoints: [number, number][] | null = null;
  private activeSpongePoints: [number, number][] | null = null;
  private hoverPos: [number, number, number] | null = null;
  private profileSegment: ProfileSegment | null = null;
  private profileDraftStart: [number, number] | null = null;

  private readonly onEditLayerChanged?: () => void;
  private destroyed = false;

  constructor(
    device: GPUDevice,
    hdrFormat: GPUTextureFormat,
    depthFormat: GPUTextureFormat,
    sceneUniformBuffer: GPUBuffer,
    assets: GpuShibuyaAssets,
    editLayerBuffer: GPUBuffer,
    onEditLayerChanged?: () => void,
  ) {
    this.device = device;
    this.assets = assets;
    this.editLayerBuffer = editLayerBuffer;
    this.onEditLayerChanged = onEditLayerChanged;

    const { gridSize, worldSize, cellSize } = assets.dataset.manifest;
    this.gridSize = gridSize;
    this.worldSize = worldSize;
    this.halfWorld = worldSize * 0.5;
    this.cellSize = cellSize;
    this.dispatchGroups = Math.ceil(gridSize / WORKGROUP_SIZE);
    this.demolishedFlagsCpu = new Uint32Array(assets.bldgFloodFlagsCount);

    // 1. edit_apply.wgsl Compute Pipeline
    this.editUniformBuffer = device.createBuffer({
      label: 'shibuya-whatif-edit-uniforms',
      size: EDIT_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const editModule = device.createShaderModule({
      label: 'edit_apply.wgsl',
      code: editApplyCode,
    });

    const editBgl = device.createBindGroupLayout({
      label: 'shibuya-whatif-edit-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.editPipeline = device.createComputePipeline({
      label: 'shibuya-whatif-edit-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [editBgl] }),
      compute: { module: editModule, entryPoint: 'main' },
    });

    this.editBindGroup = device.createBindGroup({
      label: 'shibuya-whatif-edit-bg',
      layout: editBgl,
      entries: [
        { binding: 0, resource: { buffer: this.editUniformBuffer } },
        { binding: 1, resource: { buffer: this.editLayerBuffer } },
        { binding: 2, resource: { buffer: assets.bldgMaskBuffer } },
      ],
    });

    // 2. render_whatif.wgsl Render Pipelines (Opaque 3D Structures + Translucent Preview/Profile)
    const renderModule = device.createShaderModule({
      label: 'render_whatif.wgsl',
      code: renderWhatIfCode,
    });

    const renderBgl = device.createBindGroupLayout({
      label: 'shibuya-whatif-render-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
    });

    const renderLayout = device.createPipelineLayout({ bindGroupLayouts: [renderBgl] });
    const vertexBufferLayout: GPUVertexBufferLayout = {
      arrayStride: VERTEX_STRIDE,
      stepMode: 'vertex',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x3' },
        { shaderLocation: 3, offset: 36, format: 'float32' },
      ],
    };

    const makeOpaquePipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-whatif-opaque-pipeline-${sampleCount}x`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main', buffers: [vertexBufferLayout] },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main_opaque',
          targets: [{ format: hdrFormat }],
        },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
        depthStencil: {
          format: depthFormat,
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
        multisample: { count: sampleCount },
      });

    const makeTranslucentPipeline = (sampleCount: 1 | 4): GPURenderPipeline =>
      device.createRenderPipeline({
        label: `shibuya-whatif-translucent-pipeline-${sampleCount}x`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main', buffers: [vertexBufferLayout] },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main_translucent',
          targets: [
            {
              format: hdrFormat,
              blend: {
                color: {
                  srcFactor: 'src-alpha',
                  dstFactor: 'one-minus-src-alpha',
                  operation: 'add',
                },
                alpha: {
                  srcFactor: 'one',
                  dstFactor: 'one-minus-src-alpha',
                  operation: 'add',
                },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
        depthStencil: {
          format: depthFormat,
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
        multisample: { count: sampleCount },
      });

    this.opaquePipelineMsaa = makeOpaquePipeline(4);
    this.opaquePipelineSingle = makeOpaquePipeline(1);
    this.translucentPipelineMsaa = makeTranslucentPipeline(4);
    this.translucentPipelineSingle = makeTranslucentPipeline(1);

    this.renderBindGroup = device.createBindGroup({
      label: 'shibuya-whatif-render-bg',
      layout: renderBgl,
      entries: [{ binding: 0, resource: { buffer: sceneUniformBuffer } }],
    });
  }

  public getActiveTool(): WhatIfToolType {
    return this.activeTool;
  }

  public setActiveTool(tool: WhatIfToolType): void {
    this.activeTool = tool;
    this.activeFloodwallPoints = null;
    this.activeSpongePoints = null;
    this.profileDraftStart = null;
    this.geometryDirty = true;
    this.onEditLayerChanged?.();
  }

  public getParams(): WhatIfToolParams {
    return { ...this.params };
  }

  public updateParams(patch: Partial<WhatIfToolParams>): WhatIfToolParams {
    this.params = { ...this.params, ...patch };
    this.geometryDirty = true;
    return this.getParams();
  }

  public getHoverRadiusForTerrain(): number {
    if (!this.hoverPos) return 0;
    if (this.activeTool === 'sponge') return this.params.spongeRadiusM;
    if (this.activeTool === 'pump') return this.params.pumpRadiusM;
    if (this.activeTool === 'floodwall') return Math.max(4, this.params.floodwallWidthM * 0.5);
    return 1.0; // standard reticle
  }

  public setHoverPos(pos: [number, number, number] | null): void {
    this.hoverPos = pos;
    if (
      this.activeTool === 'building' ||
      this.activeFloodwallPoints !== null ||
      this.profileDraftStart !== null
    ) {
      this.geometryDirty = true;
    }
  }

  public getProfileSegment(): ProfileSegment | null {
    return this.profileSegment;
  }

  public setProfileSegment(seg: ProfileSegment | null): void {
    this.profileSegment = seg;
    this.profileDraftStart = null;
    this.geometryDirty = true;
    this.onEditLayerChanged?.();
  }

  public getSummary(): WhatIfSummary {
    let floodwallCount = 0;
    let builtTowerCount = 0;
    let demolishedCount = 0;
    let spongeStrokeCount = 0;
    let pumpStationCount = 0;
    for (const op of this.operations) {
      if (op.kind === 'floodwall') floodwallCount++;
      else if (op.kind === 'build_tower') builtTowerCount++;
      else if (op.kind === 'demolish_bldg') demolishedCount++;
      else if (op.kind === 'sponge') spongeStrokeCount++;
      else if (op.kind === 'pump') pumpStationCount++;
    }
    return {
      totalOps: this.operations.length,
      floodwallCount,
      builtTowerCount,
      demolishedCount,
      spongeStrokeCount,
      pumpStationCount,
    };
  }

  public getOperations(): readonly WhatIfOperation[] {
    return this.operations;
  }

  // --- Helper: Sample CPU DEM bilinearly for draping 3D floodwalls & profile ribbons ---
  private sampleDem(x: number, z: number): number {
    const dem = this.assets.dataset.dem;
    const g = this.gridSize;
    const fx = Math.max(0, Math.min(g - 1.0001, (x + this.halfWorld) / this.cellSize - 0.5));
    const fz = Math.max(0, Math.min(g - 1.0001, (z + this.halfWorld) / this.cellSize - 0.5));
    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const x1 = Math.min(g - 1, x0 + 1);
    const z1 = Math.min(g - 1, z0 + 1);
    const tx = fx - x0;
    const tz = fz - z0;
    const h0 = dem[z0 * g + x0] * (1 - tx) + dem[z0 * g + x1] * tx;
    const h1 = dem[z1 * g + x0] * (1 - tx) + dem[z1 * g + x1] * tx;
    return h0 * (1 - tz) + h1 * tz;
  }

  private findBuildingAt(x: number, z: number): { bldgId: number; name: string } | null {
    const { bldgMask, bldgMeta } = this.assets.dataset;
    const g = this.gridSize;
    const ix = Math.max(0, Math.min(g - 1, Math.floor((x + this.halfWorld) / this.cellSize)));
    const iz = Math.max(0, Math.min(g - 1, Math.floor((z + this.halfWorld) / this.cellSize)));

    // Scale search radius physically (~4m) so clicking a facade resolves cleanly at both 1024^2 and 2048^2
    const maxRad = Math.max(2, Math.round(4.0 / Math.max(this.cellSize, 0.5)));
    for (let rad = 0; rad <= maxRad; rad++) {
      for (let dz = -rad; dz <= rad; dz++) {
        for (let dx = -rad; dx <= rad; dx++) {
          const cx = ix + dx;
          const cz = iz + dz;
          if (cx < 0 || cx >= g || cz < 0 || cz >= g) continue;
          const bId = Math.round(bldgMask[(cz * g + cx) * 2 + 1] ?? 0);
          if (bId >= 1 && bId < this.demolishedFlagsCpu.length && this.demolishedFlagsCpu[bId] === 0) {
            const meta = bldgMeta[bId - 1];
            return { bldgId: bId, name: meta?.name ?? `建筑 #${bId}` };
          }
        }
      }
    }
    return null;
  }

  // --- Low-level single GPU edit dispatch ---
  private dispatchEditGpu(
    opType: number,
    p0x: number,
    p0z: number,
    p1x: number,
    p1z: number,
    radius: number,
    value: number,
    targetBldgId = 0,
  ): void {
    if (this.destroyed) return;
    const u32 = this.editUniformU32;
    const f32 = this.editUniformF32;

    u32[0] = this.gridSize;
    u32[1] = opType;
    u32[2] = targetBldgId;
    u32[3] = 0;
    f32[4] = this.worldSize;
    f32[5] = this.cellSize;
    f32[6] = p0x;
    f32[7] = p0z;
    f32[8] = p1x;
    f32[9] = p1z;
    f32[10] = radius;
    f32[11] = value;
    f32[12] = 0;
    f32[13] = 0;
    f32[14] = 0;
    f32[15] = 0;

    this.device.queue.writeBuffer(this.editUniformBuffer, 0, this.editUniformRaw);

    const encoder = this.device.createCommandEncoder({ label: 'shibuya-whatif-edit-dispatch' });
    const pass = encoder.beginComputePass({ label: 'shibuya-whatif-edit-pass' });
    pass.setPipeline(this.editPipeline);
    pass.setBindGroup(0, this.editBindGroup);
    pass.dispatchWorkgroups(this.dispatchGroups, this.dispatchGroups, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.onEditLayerChanged?.();
  }

  // =========================================================================
  // Interactive Pointer Stroke & Click API (called from App.tsx / Canvas)
  // =========================================================================

  public beginPointerAction(worldX: number, worldZ: number): boolean {
    if (this.activeTool === 'none') return false;

    if (this.activeTool === 'floodwall') {
      this.activeFloodwallPoints = [[worldX, worldZ]];
      this.geometryDirty = true;
      return true;
    }

    if (this.activeTool === 'sponge') {
      this.activeSpongePoints = [[worldX, worldZ]];
      this.dispatchEditGpu(
        OP_SPONGE,
        worldX,
        worldZ,
        worldX,
        worldZ,
        this.params.spongeRadiusM,
        this.params.spongeInfilMmh,
      );
      return true;
    }

    if (this.activeTool === 'pump') {
      this.addPumpStation(worldX, worldZ, this.params.pumpRadiusM, this.params.pumpDrainMmh);
      return true;
    }

    if (this.activeTool === 'building') {
      if (this.params.buildingMode === 'build') {
        this.addNewTower(
          worldX,
          worldZ,
          this.params.buildingWidthM,
          this.params.buildingDepthM,
          this.params.buildingHeightM,
        );
      } else {
        this.demolishBuildingAt(worldX, worldZ);
      }
      return true;
    }

    if (this.activeTool === 'profile') {
      this.profileDraftStart = [worldX, worldZ];
      this.geometryDirty = true;
      return true;
    }

    return false;
  }

  public movePointerAction(worldX: number, worldZ: number): void {
    if (this.activeTool === 'floodwall' && this.activeFloodwallPoints) {
      const pts = this.activeFloodwallPoints;
      const last = pts[pts.length - 1];
      const dist = Math.hypot(worldX - last[0], worldZ - last[1]);
      if (dist >= 4.0) {
        pts.push([worldX, worldZ]);
        // Apply immediately to GPU editLayer for 0-latency hydraulic blocking while dragging!
        this.dispatchEditGpu(
          OP_FLOODWALL,
          last[0],
          last[1],
          worldX,
          worldZ,
          this.params.floodwallWidthM * 0.5,
          this.params.floodwallHeightM,
        );
        this.geometryDirty = true;
      }
      return;
    }

    if (this.activeTool === 'sponge' && this.activeSpongePoints) {
      const pts = this.activeSpongePoints;
      const last = pts[pts.length - 1];
      const dist = Math.hypot(worldX - last[0], worldZ - last[1]);
      if (dist >= Math.max(6.0, this.params.spongeRadiusM * 0.25)) {
        pts.push([worldX, worldZ]);
        this.dispatchEditGpu(
          OP_SPONGE,
          last[0],
          last[1],
          worldX,
          worldZ,
          this.params.spongeRadiusM,
          this.params.spongeInfilMmh,
        );
      }
      return;
    }

    if (this.activeTool === 'profile' && this.profileDraftStart) {
      const [sx, sz] = this.profileDraftStart;
      const len = Math.hypot(worldX - sx, worldZ - sz);
      if (len >= 5.0) {
        this.profileSegment = {
          startX: sx,
          startZ: sz,
          endX: worldX,
          endZ: worldZ,
          lengthM: len,
        };
        this.geometryDirty = true;
      }
    }
  }

  public endPointerAction(): boolean {
    let committed = false;

    if (this.activeFloodwallPoints) {
      const pts = this.activeFloodwallPoints;
      this.activeFloodwallPoints = null;
      if (pts.length >= 2) {
        const op: FloodwallOperation = {
          kind: 'floodwall',
          id: this.nextOpId++,
          points: pts,
          heightM: this.params.floodwallHeightM,
          widthM: this.params.floodwallWidthM,
        };
        this.operations.push(op);
        committed = true;
      } else if (pts.length === 1) {
        // Short click creates a compact 16m barrier segment
        const [x, z] = pts[0];
        const segPts: [number, number][] = [
          [x - 8, z],
          [x + 8, z],
        ];
        this.dispatchEditGpu(
          OP_FLOODWALL,
          segPts[0][0],
          segPts[0][1],
          segPts[1][0],
          segPts[1][1],
          this.params.floodwallWidthM * 0.5,
          this.params.floodwallHeightM,
        );
        this.operations.push({
          kind: 'floodwall',
          id: this.nextOpId++,
          points: segPts,
          heightM: this.params.floodwallHeightM,
          widthM: this.params.floodwallWidthM,
        });
        committed = true;
      }
      this.geometryDirty = true;
    }

    if (this.activeSpongePoints) {
      const pts = this.activeSpongePoints;
      this.activeSpongePoints = null;
      if (pts.length >= 1) {
        const op: SpongeStrokeOperation = {
          kind: 'sponge',
          id: this.nextOpId++,
          points: pts,
          radiusM: this.params.spongeRadiusM,
          deltaIMmh: this.params.spongeInfilMmh,
        };
        this.operations.push(op);
        committed = true;
      }
    }

    if (this.profileDraftStart) {
      this.profileDraftStart = null;
      this.geometryDirty = true;
    }

    return committed;
  }

  // =========================================================================
  // Direct Programmatic API (also useful for scripted acceptance tests & demos)
  // =========================================================================

  public addFloodwallPolyline(
    points: [number, number][],
    heightM = this.params.floodwallHeightM,
    widthM = this.params.floodwallWidthM,
  ): FloodwallOperation | null {
    if (points.length < 2) return null;
    for (let i = 0; i < points.length - 1; i++) {
      this.dispatchEditGpu(
        OP_FLOODWALL,
        points[i][0],
        points[i][1],
        points[i + 1][0],
        points[i + 1][1],
        widthM * 0.5,
        heightM,
      );
    }
    const op: FloodwallOperation = {
      kind: 'floodwall',
      id: this.nextOpId++,
      points: points.map((p) => [p[0], p[1]]),
      heightM,
      widthM,
    };
    this.operations.push(op);
    this.geometryDirty = true;
    return op;
  }

  public addNewTower(
    x: number,
    z: number,
    widthM = this.params.buildingWidthM,
    depthM = this.params.buildingDepthM,
    heightM = this.params.buildingHeightM,
  ): BuildTowerOperation {
    const baseElev = this.sampleDem(x, z);
    this.dispatchEditGpu(OP_BUILD_TOWER, x, z, widthM * 0.5, depthM * 0.5, 0, heightM);
    const op: BuildTowerOperation = {
      kind: 'build_tower',
      id: this.nextOpId++,
      x,
      z,
      baseElev,
      widthM,
      depthM,
      heightM,
    };
    this.operations.push(op);
    this.geometryDirty = true;
    return op;
  }

  public demolishBuildingAt(x: number, z: number): DemolishBuildingOperation | null {
    const hit = this.findBuildingAt(x, z);
    if (!hit) return null;
    this.demolishedFlagsCpu[hit.bldgId] = 1;
    this.device.queue.writeBuffer(
      this.assets.bldgDemolishedBuffer,
      hit.bldgId * 4,
      new Uint32Array([1]),
    );
    this.dispatchEditGpu(OP_DEMOLISH_BLDG, x, z, 0, 0, 0, -1.0, hit.bldgId);
    const op: DemolishBuildingOperation = {
      kind: 'demolish_bldg',
      id: this.nextOpId++,
      bldgId: hit.bldgId,
      name: hit.name,
      x,
      z,
    };
    this.operations.push(op);
    this.geometryDirty = true;
    return op;
  }

  public addSpongeZone(
    points: [number, number][],
    radiusM = this.params.spongeRadiusM,
    deltaIMmh = this.params.spongeInfilMmh,
  ): SpongeStrokeOperation | null {
    if (points.length === 0) return null;
    if (points.length === 1) {
      this.dispatchEditGpu(OP_SPONGE, points[0][0], points[0][1], points[0][0], points[0][1], radiusM, deltaIMmh);
    } else {
      for (let i = 0; i < points.length - 1; i++) {
        this.dispatchEditGpu(
          OP_SPONGE,
          points[i][0],
          points[i][1],
          points[i + 1][0],
          points[i + 1][1],
          radiusM,
          deltaIMmh,
        );
      }
    }
    const op: SpongeStrokeOperation = {
      kind: 'sponge',
      id: this.nextOpId++,
      points: points.map((p) => [p[0], p[1]]),
      radiusM,
      deltaIMmh,
    };
    this.operations.push(op);
    return op;
  }

  public addPumpStation(
    x: number,
    z: number,
    radiusM = this.params.pumpRadiusM,
    deltaDMmh = this.params.pumpDrainMmh,
  ): PumpStationOperation {
    const baseElev = this.sampleDem(x, z);
    this.dispatchEditGpu(OP_PUMP, x, z, 0, 0, radiusM, deltaDMmh);
    const op: PumpStationOperation = {
      kind: 'pump',
      id: this.nextOpId++,
      x,
      z,
      baseElev,
      radiusM,
      deltaDMmh,
    };
    this.operations.push(op);
    this.geometryDirty = true;
    return op;
  }

  /**
   * Undo the most recent spatial edit by clearing editLayer + bldgDemolished and replaying remaining history.
   */
  public undo(): WhatIfOperation | null {
    if (this.operations.length === 0) return null;
    const popped = this.operations.pop()!;
    this.rebuildGpuFromHistory();
    return popped;
  }

  /**
   * Clear all What-If modifications (restores untouched baseline Shibuya terrain/buildings).
   */
  public clearAll(): void {
    if (this.operations.length === 0 && !this.activeFloodwallPoints && !this.activeSpongePoints) {
      return;
    }
    this.operations = [];
    this.activeFloodwallPoints = null;
    this.activeSpongePoints = null;
    this.rebuildGpuFromHistory();
  }

  private rebuildGpuFromHistory(): void {
    if (this.destroyed) return;

    // 1. Clear editLayer & demolished flags
    const clearEnc = this.device.createCommandEncoder({ label: 'shibuya-whatif-clear' });
    clearEnc.clearBuffer(this.editLayerBuffer);
    this.device.queue.submit([clearEnc.finish()]);

    this.demolishedFlagsCpu.fill(0);
    for (const op of this.operations) {
      if (op.kind === 'demolish_bldg' && op.bldgId < this.demolishedFlagsCpu.length) {
        this.demolishedFlagsCpu[op.bldgId] = 1;
      }
    }
    this.device.queue.writeBuffer(
      this.assets.bldgDemolishedBuffer,
      0,
      this.demolishedFlagsCpu.buffer,
      this.demolishedFlagsCpu.byteOffset,
      this.demolishedFlagsCpu.byteLength,
    );

    // 2. Replay all remaining operations deterministically
    for (const op of this.operations) {
      if (op.kind === 'floodwall') {
        for (let i = 0; i < op.points.length - 1; i++) {
          this.dispatchEditGpu(
            OP_FLOODWALL,
            op.points[i][0],
            op.points[i][1],
            op.points[i + 1][0],
            op.points[i + 1][1],
            op.widthM * 0.5,
            op.heightM,
          );
        }
      } else if (op.kind === 'build_tower') {
        this.dispatchEditGpu(OP_BUILD_TOWER, op.x, op.z, op.widthM * 0.5, op.depthM * 0.5, 0, op.heightM);
      } else if (op.kind === 'demolish_bldg') {
        this.dispatchEditGpu(OP_DEMOLISH_BLDG, op.x, op.z, 0, 0, 0, -1.0, op.bldgId);
      } else if (op.kind === 'sponge') {
        if (op.points.length === 1) {
          this.dispatchEditGpu(
            OP_SPONGE,
            op.points[0][0],
            op.points[0][1],
            op.points[0][0],
            op.points[0][1],
            op.radiusM,
            op.deltaIMmh,
          );
        } else {
          for (let i = 0; i < op.points.length - 1; i++) {
            this.dispatchEditGpu(
              OP_SPONGE,
              op.points[i][0],
              op.points[i][1],
              op.points[i + 1][0],
              op.points[i + 1][1],
              op.radiusM,
              op.deltaIMmh,
            );
          }
        }
      } else if (op.kind === 'pump') {
        this.dispatchEditGpu(OP_PUMP, op.x, op.z, 0, 0, op.radiusM, op.deltaDMmh);
      }
    }

    this.geometryDirty = true;
    this.onEditLayerChanged?.();
  }

  // =========================================================================
  // 3D Overlay Mesh Construction & Render Pass Encoding
  // =========================================================================

  private uploadMesh(target: DynamicMeshGpu, mb: MeshBuilder, label: string): number {
    target.vb?.destroy();
    target.ib?.destroy();
    target.vb = null;
    target.ib = null;
    target.indexCount = 0;

    if (mb.indices.length === 0) return 0;

    const vData = new Float32Array(mb.verts);
    const iData = new Uint32Array(mb.indices);

    const vb = this.device.createBuffer({
      label: `${label}-vb`,
      size: vData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(vb, 0, vData);

    const ib = this.device.createBuffer({
      label: `${label}-ib`,
      size: iData.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(ib, 0, iData);

    target.vb = vb;
    target.ib = ib;
    target.indexCount = iData.length;
    return vData.byteLength + iData.byteLength;
  }

  private rebuildMeshesIfDirty(): void {
    if (!this.geometryDirty || this.destroyed) return;
    this.geometryDirty = false;

    const opaque = createMeshBuilder();
    const translucent = createMeshBuilder();

    // 1. Committed 3D infrastructure
    for (const op of this.operations) {
      if (op.kind === 'floodwall') {
        const hw = Math.max(1.8, op.widthM * 0.45);
        for (let i = 0; i < op.points.length - 1; i++) {
          const [ax, az] = op.points[i];
          const [bx, bz] = op.points[i + 1];
          const ay = this.sampleDem(ax, az);
          const by = this.sampleDem(bx, bz);
          pushPrismSegment(opaque, ax, ay, az, bx, by, bz, hw, op.heightM, [0.95, 0.72, 0.16], 0);
        }
      } else if (op.kind === 'build_tower') {
        // Main skyscraper shaft + sleek upper crown tier
        const lowerH = op.heightM * 0.82;
        const crownH = op.heightM * 0.18;
        pushBox(
          opaque,
          op.x,
          op.baseElev - 2.0,
          op.z,
          op.widthM,
          lowerH + 2.0,
          op.depthM,
          [0.14, 0.78, 0.76],
          1,
        );
        pushBox(
          opaque,
          op.x,
          op.baseElev + lowerH,
          op.z,
          op.widthM * 0.76,
          crownH,
          op.depthM * 0.76,
          [0.24, 0.90, 0.88],
          1,
        );
      } else if (op.kind === 'pump') {
        // Emergency pump station metallic base + tall cyan beacon spire
        pushBox(opaque, op.x, op.baseElev - 0.5, op.z, 10, 4.5, 10, [0.10, 0.62, 0.98], 2);
        pushBox(opaque, op.x, op.baseElev + 4.0, op.z, 3.2, 16.0, 3.2, [0.22, 0.95, 1.0], 2);
      }
    }

    // 2. Active floodwall polyline being dragged
    if (this.activeFloodwallPoints && this.activeFloodwallPoints.length >= 2) {
      const hw = Math.max(1.8, this.params.floodwallWidthM * 0.45);
      for (let i = 0; i < this.activeFloodwallPoints.length - 1; i++) {
        const [ax, az] = this.activeFloodwallPoints[i];
        const [bx, bz] = this.activeFloodwallPoints[i + 1];
        pushPrismSegment(
          opaque,
          ax,
          this.sampleDem(ax, az),
          az,
          bx,
          this.sampleDem(bx, bz),
          bz,
          hw,
          this.params.floodwallHeightM,
          [0.98, 0.75, 0.2],
          0,
        );
      }
    }

    // 3. Hover ghost preview for New Tower placement
    if (this.activeTool === 'building' && this.params.buildingMode === 'build' && this.hoverPos) {
      pushBox(
        translucent,
        this.hoverPos[0],
        this.hoverPos[1],
        this.hoverPos[2],
        this.params.buildingWidthM,
        this.params.buildingHeightM,
        this.params.buildingDepthM,
        [0.2, 0.96, 0.82],
        3,
      );
    }

    // 4. Hydrological Profile Line 3D laser transect curtain & A/B endpoint beacons
    if (this.profileSegment) {
      const seg = this.profileSegment;
      const steps = 40;
      for (let i = 0; i < steps; i++) {
        const t0 = i / steps;
        const t1 = (i + 1) / steps;
        const ax = seg.startX + (seg.endX - seg.startX) * t0;
        const az = seg.startZ + (seg.endZ - seg.startZ) * t0;
        const bx = seg.startX + (seg.endX - seg.startX) * t1;
        const bz = seg.startZ + (seg.endZ - seg.startZ) * t1;
        const ay = this.sampleDem(ax, az) + 0.15;
        const by = this.sampleDem(bx, bz) + 0.15;

        // Glowing ground line ribbon
        pushPrismSegment(opaque, ax, ay, az, bx, by, bz, 1.3, 1.4, [0.98, 0.28, 0.76], 2);

        // Semi-transparent vertical hydrological laser curtain (height 26m)
        pushQuad(
          translucent,
          [ax, ay, az],
          [bx, by, bz],
          [bx, by + 24.0, bz],
          [ax, ay + 24.0, az],
          [0, 1, 0],
          [0.98, 0.30, 0.80],
          3,
        );
      }

      // Endpoint A (Cyan) & Endpoint B (Magenta) beacons
      const yA = this.sampleDem(seg.startX, seg.startZ);
      const yB = this.sampleDem(seg.endX, seg.endZ);
      pushBox(opaque, seg.startX, yA, seg.startZ, 5.5, 32.0, 5.5, [0.16, 0.92, 1.0], 2);
      pushBox(opaque, seg.endX, yB, seg.endZ, 5.5, 32.0, 5.5, [1.0, 0.25, 0.68], 2);
    }

    this.opaqueMeshBytes = this.uploadMesh(this.opaqueMesh, opaque, 'shibuya-whatif-opaque');
    this.translucentMeshBytes = this.uploadMesh(
      this.translucentMesh,
      translucent,
      'shibuya-whatif-translucent',
    );
  }

  public getVramBytes(): number {
    return EDIT_UNIFORM_BYTES + this.opaqueMeshBytes + this.translucentMeshBytes;
  }

  /**
   * Expose synchronized opaque mesh buffers so CSM Shadow Pass also casts real-time shadows
   * from What-If floodwalls and newly constructed skyscrapers.
   */
  public getOpaqueShadowMesh(): { vb: GPUBuffer | null; ib: GPUBuffer | null; indexCount: number } {
    this.rebuildMeshesIfDirty();
    return this.opaqueMesh;
  }

  /**
   * Encode 3D opaque infrastructure (floodwalls, new skyscrapers, pump beacons) into the main HDR render pass.
   */
  public encodeOpaqueRender(pass: GPURenderPassEncoder, sampleCount: 1 | 4 = 4): void {
    this.rebuildMeshesIfDirty();
    if (!this.opaqueMesh.vb || !this.opaqueMesh.ib || this.opaqueMesh.indexCount === 0) return;

    pass.setPipeline(sampleCount === 4 ? this.opaquePipelineMsaa : this.opaquePipelineSingle);
    pass.setBindGroup(0, this.renderBindGroup);
    pass.setVertexBuffer(0, this.opaqueMesh.vb);
    pass.setIndexBuffer(this.opaqueMesh.ib, 'uint32');
    pass.drawIndexed(this.opaqueMesh.indexCount);
  }

  /**
   * Encode translucent previews (ghost skyscraper & hydrological profile curtain) after water pass.
   */
  public encodeTranslucentRender(pass: GPURenderPassEncoder, sampleCount: 1 | 4 = 4): void {
    if (!this.translucentMesh.vb || !this.translucentMesh.ib || this.translucentMesh.indexCount === 0) {
      return;
    }

    pass.setPipeline(sampleCount === 4 ? this.translucentPipelineMsaa : this.translucentPipelineSingle);
    pass.setBindGroup(0, this.renderBindGroup);
    pass.setVertexBuffer(0, this.translucentMesh.vb);
    pass.setIndexBuffer(this.translucentMesh.ib, 'uint32');
    pass.drawIndexed(this.translucentMesh.indexCount);
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.editUniformBuffer.destroy();
    this.opaqueMesh.vb?.destroy();
    this.opaqueMesh.ib?.destroy();
    this.translucentMesh.vb?.destroy();
    this.translucentMesh.ib?.destroy();
  }
}
