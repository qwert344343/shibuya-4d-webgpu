/**
 * Shibuya-4D WebGPU — Offline Binary Dataset Loader & GPU Uploader
 * See TECHNICAL_SPEC.md for binary formats and GPU buffer layouts.
 *
 * Loads public/data/shibuya/ in parallel, validates 0x53484231 buildings header,
 * uploads dem, bldg_mask, surface_params, ortho texture, buildings mesh,
 * and initializes bldgFloodFlags (length = buildingCount + 1) to zero.
 */

import {
  SHIBUYA_CONSTANTS,
  computeGridByteSizes,
  type BuildingMeta,
  type BuildingsBinaryHeader,
  type LoadedShibuyaDataset,
  type ShibuyaManifest,
  type ShibuyaPoi,
} from '../types/sim';
import type { PackedAsset } from './scenePack';
import SceneDecoder from './sceneDecoder.worker?worker&inline';

declare const __SCENE_PACKS__: Partial<Record<string, PackedAsset>>;

export interface LoadProgress {
  stage: string;
  fraction: number; // 0..1
}

export interface GpuShibuyaAssets {
  dataset: LoadedShibuyaDataset;
  /** gridSize^2 f32 (16,777,216 B @ 2048^2 Ultra) — STORAGE | COPY_DST */
  demBuffer: GPUBuffer;
  /** gridSize^2 vec2<f32> [roofElev, buildingId] (33,554,432 B @ 2048^2 Ultra) — STORAGE | COPY_DST */
  bldgMaskBuffer: GPUBuffer;
  /** gridSize^2 packed u32 rgba8 [R:n, G:I, B:D, A:landuse] (16,777,216 B @ 2048^2 Ultra) — STORAGE | COPY_DST */
  surfaceParamsBuffer: GPUBuffer;
  /** (buildingCount + 1) u32 flood depth flags in mm (written by StatsReducer, read by render_buildings) */
  bldgFloodFlagsBuffer: GPUBuffer;
  /** (buildingCount + 1) u32 demolish flags (0=intact, 1=demolished by WhatIfEditor) */
  bldgDemolishedBuffer: GPUBuffer;
  bldgFloodFlagsCount: number;
  /** 2048x2048 f32 PLATEAU official flood hazard depth in meters (16 MB) — STORAGE | COPY_DST */
  hazardTruthBuffer: GPUBuffer;
  hasHazardTruth: boolean;
  /** 32B/vertex [pos3, norm3, bldgId_f32, relHeight01] */
  buildingsVertexBuffer: GPUBuffer;
  /** u32 triangle indices */
  buildingsIndexBuffer: GPUBuffer;
  buildingsVertexCount: number;
  buildingsIndexCount: number;
  /** 4096x4096 (or 2048x2048) GSI orthophoto texture with full GPU mipmap chain */
  orthoTexture: GPUTexture;
  orthoTextureView: GPUTextureView;
  orthoSampler: GPUSampler;
  orthoWidth: number;
  orthoHeight: number;
  orthoMipLevels: number;
  hasOrthoTexture: boolean;
  /** Load & memory telemetry */
  loadTimeMs: number;
  uploadTimeMs: number;
  totalDiskBytes: number;
  totalVramBytes: number;
  destroy: () => void;
}

const BASE_PATH = `${import.meta.env.BASE_URL}data/shibuya`;

async function fetchPacked(name: string, pack: PackedAsset): Promise<ArrayBuffer> {
  const res = await fetch(`${BASE_PATH}/${pack.file}`);
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  const stream = res.body.pipeThrough(new DecompressionStream('gzip'));
  const filtered = await new Response(stream).arrayBuffer();
  const worker = new SceneDecoder();
  try {
    return await new Promise<ArrayBuffer>((resolve, reject) => {
      worker.onerror = event => reject(new Error(event.message));
      worker.onmessageerror = () => reject(new Error('Invalid scene decoder message'));
      worker.onmessage = ({ data }) => {
        if (data instanceof ArrayBuffer) resolve(data);
        else reject(new Error(String(data)));
      };
      worker.postMessage({ name, pack, filtered }, [filtered]);
    });
  } finally {
    worker.terminate();
  }
}

async function fetchArrayBuffer(name: string): Promise<ArrayBuffer> {
  const pack = __SCENE_PACKS__[name];
  if (pack && typeof DecompressionStream !== 'undefined' && crypto.subtle) {
    try {
      return await fetchPacked(name, pack);
    } catch (error) {
      console.warn(`Cannot unpack ${name}, trying original file`, error);
    }
  }
  const url = `${BASE_PATH}/${name}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  }
  return res.arrayBuffer();
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

async function fetchOptionalArrayBuffer(name: string): Promise<ArrayBuffer | null> {
  try {
    return await fetchArrayBuffer(name);
  } catch {
    return null;
  }
}

async function fetchOrthoBitmap(url: string): Promise<{ bitmap?: ImageBitmap; bytes: number }> {
  try {
    const res = await fetch(url);
    if (!res.ok) return { bytes: 0 };
    const blob = await res.blob();
    const bitmap = await createImageBitmap(blob, {
      colorSpaceConversion: 'none',
    });
    return { bitmap, bytes: blob.size };
  } catch {
    return { bytes: 0 };
  }
}

function parseBuildingsBinary(buf: ArrayBuffer): {
  header: BuildingsBinaryHeader;
  vertices: Float32Array;
  indices: Uint32Array;
} {
  if (buf.byteLength < SHIBUYA_CONSTANTS.BUILDINGS_HEADER_BYTES) {
    throw new Error(`buildings.bin truncated: ${buf.byteLength} bytes`);
  }

  const headerView = new Uint32Array(buf, 0, 4);
  const magic = headerView[0];
  const vertexCount = headerView[1];
  const indexCount = headerView[2];
  const reserved = headerView[3];

  if (magic !== SHIBUYA_CONSTANTS.BUILDINGS_MAGIC) {
    throw new Error(
      `Invalid buildings.bin magic: 0x${magic.toString(16)} (expected 0x${SHIBUYA_CONSTANTS.BUILDINGS_MAGIC.toString(16)})`,
    );
  }

  const vertexBytes = vertexCount * SHIBUYA_CONSTANTS.BUILDINGS_VERTEX_STRIDE;
  const indexBytes = indexCount * 4;
  const expectedTotal = SHIBUYA_CONSTANTS.BUILDINGS_HEADER_BYTES + vertexBytes + indexBytes;

  if (buf.byteLength !== expectedTotal) {
    throw new Error(
      `buildings.bin byteLength mismatch: got ${buf.byteLength}, expected ${expectedTotal} (V=${vertexCount}, I=${indexCount})`,
    );
  }

  const vertices = new Float32Array(
    buf,
    SHIBUYA_CONSTANTS.BUILDINGS_HEADER_BYTES,
    vertexCount * SHIBUYA_CONSTANTS.BUILDINGS_VERTEX_FLOATS,
  );
  const indices = new Uint32Array(
    buf,
    SHIBUYA_CONSTANTS.BUILDINGS_HEADER_BYTES + vertexBytes,
    indexCount,
  );

  return {
    header: { magic, vertexCount, indexCount, reserved },
    vertices,
    indices,
  };
}

function generateTextureMipmaps(
  device: GPUDevice,
  texture: GPUTexture,
  mipLevelCount: number,
): void {
  if (mipLevelCount <= 1) return;

  const module = device.createShaderModule({
    label: 'shibuya-mipmap-gen-shader',
    code: /* wgsl */ `
      struct VsOut {
        @builtin(position) pos: vec4<f32>,
        @location(0) uv: vec2<f32>,
      };

      @vertex
      fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
        var pos = array<vec2<f32>, 3>(
          vec2<f32>(-1.0, -1.0),
          vec2<f32>(3.0, -1.0),
          vec2<f32>(-1.0, 3.0),
        );
        var uv = array<vec2<f32>, 3>(
          vec2<f32>(0.0, 1.0),
          vec2<f32>(2.0, 1.0),
          vec2<f32>(0.0, -1.0),
        );
        var out: VsOut;
        out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
        out.uv = uv[vid];
        return out;
      }

      @group(0) @binding(0) var srcTex: texture_2d<f32>;
      @group(0) @binding(1) var srcSampler: sampler;

      @fragment
      fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
        return textureSample(srcTex, srcSampler, in.uv);
      }
    `,
  });

  const pipeline = device.createRenderPipeline({
    label: 'shibuya-mipmap-gen-pipeline',
    layout: 'auto',
    vertex: { module, entryPoint: 'vs_main' },
    fragment: {
      module,
      entryPoint: 'fs_main',
      targets: [{ format: texture.format }],
    },
    primitive: { topology: 'triangle-list' },
  });

  const sampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

  const encoder = device.createCommandEncoder({ label: 'shibuya-mipmap-gen-encoder' });
  for (let level = 1; level < mipLevelCount; level++) {
    const srcView = texture.createView({
      baseMipLevel: level - 1,
      mipLevelCount: 1,
    });
    const dstView = texture.createView({
      baseMipLevel: level,
      mipLevelCount: 1,
    });

    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: sampler },
      ],
    });

    const pass = encoder.beginRenderPass({
      label: `shibuya-mipmap-lvl-${level}`,
      colorAttachments: [
        {
          view: dstView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
  }
  device.queue.submit([encoder.finish()]);
}

function uploadBuffer(
  device: GPUDevice,
  label: string,
  data: ArrayBufferView,
  usage: GPUBufferUsageFlags,
): GPUBuffer {
  // WebGPU writeBuffer requires 4-byte aligned size
  const alignedSize = (data.byteLength + 3) & ~3;
  const buffer = device.createBuffer({
    label,
    size: Math.max(4, alignedSize),
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}

export async function loadAndUploadShibuyaAssets(
  device: GPUDevice,
  onProgress?: (p: LoadProgress) => void,
): Promise<GpuShibuyaAssets> {
  const t0 = performance.now();
  onProgress?.({ stage: '正在并行加载涩谷 2km×2km 离线二进制资产包...', fraction: 0.1 });

  let completed = 0;
  const totalTasks = 9;
  const track = <T,>(promise: Promise<T>, label: string): Promise<T> =>
    promise.then((result) => {
      completed += 1;
      onProgress?.({
        stage: `已加载 ${label} (${completed}/${totalTasks})`,
        fraction: 0.1 + (completed / totalTasks) * 0.65,
      });
      return result;
    });

  const [
    manifest,
    demBuf,
    bldgMaskBuf,
    surfaceBuf,
    buildingsBuf,
    bldgMeta,
    pois,
    orthoRes,
    hazardTruthBuf,
  ] = await Promise.all([
    track(fetchJson<ShibuyaManifest>(`${BASE_PATH}/manifest.json`), 'manifest.json'),
    track(fetchArrayBuffer('dem.f32'), 'dem.f32'),
    track(fetchArrayBuffer('bldg_mask.rg32f'), 'bldg_mask.rg32f'),
    track(fetchArrayBuffer('surface_params.rgba8'), 'surface_params.rgba8'),
    track(fetchArrayBuffer('buildings.bin'), 'buildings.bin'),
    track(fetchJson<BuildingMeta[]>(`${BASE_PATH}/bldg_meta.json`), 'bldg_meta.json'),
    track(fetchJson<ShibuyaPoi[]>(`${BASE_PATH}/pois.json`), 'pois.json'),
    track(fetchOrthoBitmap(`${BASE_PATH}/ortho.webp`), 'ortho.webp'),
    track(fetchOptionalArrayBuffer('hazard_truth.f32'), 'hazard_truth.f32'),
  ]);

  // Parameterized contract byte-length checks (Chapter 2.1 — supports 1024^2 and 2048^2)
  const expectedSizes = computeGridByteSizes(manifest.gridSize);
  if (demBuf.byteLength !== expectedSizes.demBytes) {
    throw new Error(
      `dem.f32 byte length mismatch for gridSize=${manifest.gridSize}: ${demBuf.byteLength} !== ${expectedSizes.demBytes}`,
    );
  }
  if (bldgMaskBuf.byteLength !== expectedSizes.bldgMaskBytes) {
    throw new Error(
      `bldg_mask.rg32f byte length mismatch for gridSize=${manifest.gridSize}: ${bldgMaskBuf.byteLength} !== ${expectedSizes.bldgMaskBytes}`,
    );
  }
  if (surfaceBuf.byteLength !== expectedSizes.surfaceParamsBytes) {
    throw new Error(
      `surface_params.rgba8 byte length mismatch for gridSize=${manifest.gridSize}: ${surfaceBuf.byteLength} !== ${expectedSizes.surfaceParamsBytes}`,
    );
  }

  const dem = new Float32Array(demBuf);
  const bldgMask = new Float32Array(bldgMaskBuf);
  const surfaceParams = new Uint8Array(surfaceBuf);
  const hasHazardTruth =
    hazardTruthBuf !== null && hazardTruthBuf.byteLength === expectedSizes.demBytes;
  const hazardTruth = hasHazardTruth
    ? new Float32Array(hazardTruthBuf!)
    : new Float32Array(expectedSizes.cellCount);
  const { header: buildingsHeader, vertices: buildingsVertices, indices: buildingsIndices } =
    parseBuildingsBinary(buildingsBuf);

  const loadTimeMs = performance.now() - t0;
  onProgress?.({ stage: '正在零拷贝上传至 WebGPU 显存...', fraction: 0.8 });

  const tUpload0 = performance.now();

  // 1. Storage buffers (shared zero-copy with SWE / Editor+Stats / LBM)
  const demBuffer = uploadBuffer(device, 'shibuya-dem-f32', dem, GPUBufferUsage.STORAGE);
  const bldgMaskBuffer = uploadBuffer(
    device,
    'shibuya-bldg-mask-rg32f',
    bldgMask,
    GPUBufferUsage.STORAGE,
  );
  // Uploaded as raw 4MB uint8 bytes, bound as array<u32> in WGSL (1 packed rgba8 u32 per cell)
  const surfaceParamsBuffer = uploadBuffer(
    device,
    'shibuya-surface-params-rgba8',
    surfaceParams,
    GPUBufferUsage.STORAGE,
  );
  // PLATEAU official hazard truth (16 MB @ 2048^2)
  const hazardTruthBuffer = uploadBuffer(
    device,
    'shibuya-hazard-truth-f32',
    hazardTruth,
    GPUBufferUsage.STORAGE,
  );

  // 2. bldgFloodFlags & bldgDemolished buffers: length = buildingCount + 1 (e.g. 7999 + 1 = 8000)
  const bldgFloodFlagsCount = Math.max(manifest.buildingCount, bldgMeta.length) + 1;
  const bldgFloodFlagsBytes = bldgFloodFlagsCount * 4;
  const zeroFlags = new Uint32Array(bldgFloodFlagsCount);
  const bldgFloodFlagsBuffer = device.createBuffer({
    label: 'shibuya-bldg-flood-flags',
    size: bldgFloodFlagsBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(bldgFloodFlagsBuffer, 0, zeroFlags);

  const bldgDemolishedBuffer = device.createBuffer({
    label: 'shibuya-bldg-demolished-flags',
    size: bldgFloodFlagsBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(bldgDemolishedBuffer, 0, zeroFlags);

  // 3. LoD2 Buildings vertex & index buffers
  const buildingsVertexBuffer = uploadBuffer(
    device,
    'shibuya-buildings-vb',
    buildingsVertices,
    GPUBufferUsage.VERTEX,
  );
  const buildingsIndexBuffer = uploadBuffer(
    device,
    'shibuya-buildings-ib',
    buildingsIndices,
    GPUBufferUsage.INDEX,
  );

  // 4. GSI Orthophoto 4096x4096 (or 2048x2048) texture with full GPU Mipmap chain
  let orthoTexture: GPUTexture;
  let orthoVramBytes = 4;
  let orthoWidth = 1;
  let orthoHeight = 1;
  let orthoMipLevels = 1;
  const hasOrthoTexture = Boolean(orthoRes.bitmap);

  if (orthoRes.bitmap) {
    const bmp = orthoRes.bitmap;
    orthoWidth = bmp.width;
    orthoHeight = bmp.height;
    orthoMipLevels = Math.floor(Math.log2(Math.max(bmp.width, bmp.height))) + 1;
    orthoTexture = device.createTexture({
      label: `shibuya-gsi-ortho-${bmp.width}x${bmp.height}`,
      size: [bmp.width, bmp.height, 1],
      mipLevelCount: orthoMipLevels,
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture(
      { source: bmp },
      { texture: orthoTexture, mipLevel: 0 },
      [bmp.width, bmp.height],
    );
    generateTextureMipmaps(device, orthoTexture, orthoMipLevels);
    // Exact full mip chain VRAM size (~1.333x base level, ~85.3 MB for 4096x4096)
    let mw = bmp.width;
    let mh = bmp.height;
    orthoVramBytes = 0;
    for (let lvl = 0; lvl < orthoMipLevels; lvl++) {
      orthoVramBytes += mw * mh * 4;
      mw = Math.max(1, mw >> 1);
      mh = Math.max(1, mh >> 1);
    }
    bmp.close();
  } else {
    orthoTexture = device.createTexture({
      label: 'shibuya-ortho-fallback-1x1',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: orthoTexture },
      new Uint8Array([15, 23, 42, 255]),
      { bytesPerRow: 4 },
      [1, 1],
    );
  }

  const orthoTextureView = orthoTexture.createView();
  const orthoSampler = device.createSampler({
    label: 'shibuya-ortho-sampler-aniso16',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    maxAnisotropy: 16,
  });

  const uploadTimeMs = performance.now() - tUpload0;

  const totalDiskBytes =
    demBuf.byteLength +
    bldgMaskBuf.byteLength +
    surfaceBuf.byteLength +
    buildingsBuf.byteLength +
    orthoRes.bytes +
    (hasHazardTruth && hazardTruthBuf ? hazardTruthBuf.byteLength : 0);

  const totalVramBytes =
    dem.byteLength +
    bldgMask.byteLength +
    surfaceParams.byteLength +
    hazardTruth.byteLength +
    bldgFloodFlagsBytes * 2 +
    buildingsVertices.byteLength +
    buildingsIndices.byteLength +
    orthoVramBytes;

  const dataset: LoadedShibuyaDataset = {
    manifest,
    dem,
    bldgMask,
    surfaceParams,
    buildingsHeader,
    buildingsVertices,
    buildingsIndices,
    bldgMeta,
    pois,
    hazardTruth: hasHazardTruth ? hazardTruth : undefined,
  };

  onProgress?.({ stage: 'WebGPU 显存就绪', fraction: 1.0 });

  return {
    dataset,
    demBuffer,
    bldgMaskBuffer,
    surfaceParamsBuffer,
    bldgFloodFlagsBuffer,
    bldgDemolishedBuffer,
    bldgFloodFlagsCount,
    hazardTruthBuffer,
    hasHazardTruth,
    buildingsVertexBuffer,
    buildingsIndexBuffer,
    buildingsVertexCount: buildingsHeader.vertexCount,
    buildingsIndexCount: buildingsHeader.indexCount,
    orthoTexture,
    orthoTextureView,
    orthoSampler,
    orthoWidth,
    orthoHeight,
    orthoMipLevels,
    hasOrthoTexture,
    loadTimeMs,
    uploadTimeMs,
    totalDiskBytes,
    totalVramBytes,
    destroy: () => {
      demBuffer.destroy();
      bldgMaskBuffer.destroy();
      surfaceParamsBuffer.destroy();
      bldgFloodFlagsBuffer.destroy();
      bldgDemolishedBuffer.destroy();
      hazardTruthBuffer.destroy();
      buildingsVertexBuffer.destroy();
      buildingsIndexBuffer.destroy();
      orthoTexture.destroy();
    },
  };
}
