import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { gzipSync, gunzipSync } from 'node:zlib';
import type { Plugin } from 'vite';
import {
  TERRAIN_ORDER, unpackScene, visitChannels, xorNormalPrediction, type PackedAsset,
} from '../src/engine/scenePack';

const directory = 'data/shibuya/';
const files = ['dem.f32', 'buildings.bin', 'bldg_mask.rg32f', 'surface_params.rgba8', 'hazard_truth.f32'];

function filterScene(name: string, source: Buffer) {
  if (name === 'surface_params.rgba8') return source;
  const words = new Uint32Array(Uint8Array.from(source).buffer);
  if (name === 'buildings.bin') xorNormalPrediction(words);
  if (name === 'dem.f32') {
    const width = Math.sqrt(words.length);
    if (!Number.isInteger(width)) throw new Error('Expected a square DEM');
    // Finite differences of the smooth interpolated terrain, in both axes.
    for (let pass = 0; pass < TERRAIN_ORDER; pass++) {
      for (let i = words.length - 1; i >= 1; i--) words[i] -= words[i - 1];
      for (let i = words.length - 1; i >= width; i--) words[i] -= words[i - width];
    }
  }

  const chunks: Uint8Array[] = [];
  visitChannels(name, words, (filter, start, n, stride) => {
    const values = new Uint32Array(n);
    if (filter === 'raw') {
      for (let i = 0; i < n; i++) values[i] = words[start + stride * i];
      chunks.push(new Uint8Array(values.buffer));
      return;
    }
    const flags = filter === 'delta' || filter === 'roof' ? new Uint8Array(n) : undefined;
    let count = 0;
    let prev = 0;
    for (let i = 0, p = start; i < n; i++, p += stride) {
      const value = words[p];
      if (flags) {
        if (value === (filter === 'roof' ? 0 : prev)) continue;
        flags[i] = 1;
      }
      const diff = value - prev;
      if (flags) prev = value;
      // ZigZag maps small positive and negative differences to small unsigned words.
      values[count++] = (diff << 1) ^ (diff >> 31);
    }
    if (flags) chunks.push(flags);
    const planes = new Uint8Array(4 * count);
    for (let byte = 0; byte < 4; byte++) {
      for (let j = 0; j < count; j++) planes[byte * count + j] = values[j] >>> (8 * byte);
    }
    chunks.push(planes);
  });
  return Buffer.concat(chunks);
}

export function packScene(): Plugin {
  const assets: Record<string, PackedAsset> = {};
  const packs = new Map<string, Buffer>();
  return {
    name: 'shibuya-scene-pack',
    config(_, { command }) {
      if (command === 'build') {
        for (const name of files) {
          const path = `public/${directory}${name}`;
          if (name === 'hazard_truth.f32' && !existsSync(path)) continue;
          const raw = readFileSync(path);
          const packed = gzipSync(filterScene(name, raw), { level: 9 });
          const restored = unpackScene(name, gunzipSync(packed), raw.length);
          if (!raw.equals(new Uint8Array(restored))) throw new Error(`Lossless check failed: ${name}`);
          const hash = createHash('sha256').update(packed).digest('hex').slice(0, 12);
          const file = `${name}.${hash}.pack`;
          assets[name] = { file, bytes: raw.length, sha256: createHash('sha256').update(raw).digest('hex') };
          packs.set(directory + file, packed);
        }
      }
      return { define: { __SCENE_PACKS__: JSON.stringify(assets) } };
    },
    buildStart() {
      for (const [fileName, source] of packs) this.emitFile({ type: 'asset', fileName, source });
    },
    transformIndexHtml() {
      if (!packs.size) return;
      // Let the largest requests overlap JS loading and WebGPU initialization.
      const urls = ['dem.f32', 'buildings.bin'].map(name => './' + directory + assets[name].file);
      return [{
        tag: 'script',
        injectTo: 'head',
        children: `if (navigator.gpu && window.DecompressionStream && crypto.subtle) {
          for (const href of ${JSON.stringify(urls)}) {
            const link = document.createElement('link');
            Object.assign(link, { rel: 'preload', as: 'fetch', crossOrigin: 'anonymous', href });
            document.head.append(link);
          }
        }`,
      }];
    },
  };
}
