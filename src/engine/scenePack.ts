// Lossless transforms for the production downloads. All deltas wrap modulo 2^32,
// including those on Float32 bit patterns. The GPU still gets the original bytes.
import { SHIBUYA_CONSTANTS as C } from '../types/sim';

export interface PackedAsset {
  file: string;
  bytes: number;
  sha256: string;
}

type Filter = 'raw' | 'terrain' | 'delta' | 'roof';
export const TERRAIN_ORDER = 4;

function meshIndexStart(words: Uint32Array) {
  const [magic, vertices, indices] = words;
  const start = C.BUILDINGS_HEADER_BYTES / 4 + vertices * C.BUILDINGS_VERTEX_FLOATS;
  if (magic !== C.BUILDINGS_MAGIC || start + indices !== words.length || indices % 3) {
    throw new Error('Invalid packed building mesh');
  }
  return start;
}

// The same traversal reads and writes the format. A channel is contiguous on
// the wire, but may be interleaved with other channels in the original file.
export function visitChannels(
  name: string,
  words: Uint32Array,
  visit: (filter: Filter, start: number, count: number, stride: number) => void,
) {
  switch (name) {
    case 'dem.f32':
      visit('terrain', 0, words.length, 1);
      break;
    case 'hazard_truth.f32':
      visit('delta', 0, words.length, 1);
      break;
    case 'bldg_mask.rg32f':
      visit('raw', 1, words.length / 2, 2);
      visit('roof', 0, words.length / 2, 2);
      break;
    case 'buildings.bin': {
      const header = C.BUILDINGS_HEADER_BYTES / 4;
      const stride = C.BUILDINGS_VERTEX_FLOATS;
      visit('raw', 0, header, 1);
      const [, vertices, indices] = words;
      const indexStart = meshIndexStart(words);
      for (let field = 0; field < stride; field++) {
        visit(field < 3 || field === 7 ? 'delta' : 'raw', header + field, vertices, stride);
      }
      visit('delta', indexStart, indices, 1);
      break;
    }
    default:
      throw new Error(`Unknown scene asset: ${name}`);
  }
}

// Predict each vertex normal from its first indexed face. XOR stores *every*
// differing bit, including welded vertices, flipped faces and signed zeros.
// Applying the same operation again restores the exported normal exactly.
export function xorNormalPrediction(words: Uint32Array) {
  const indexStart = meshIndexStart(words);
  const positions = new Float32Array(words.buffer, words.byteOffset, words.length);
  const seen = new Uint8Array(words[1]);
  const normal = new Float32Array(3);
  const bits = new Uint32Array(normal.buffer);
  const f = Math.fround;
  const vertex = (index: number) => C.BUILDINGS_HEADER_BYTES / 4 + index * C.BUILDINGS_VERTEX_FLOATS;
  for (let i = indexStart; i < words.length; i += 3) {
    if (words[i] >= seen.length || words[i + 1] >= seen.length || words[i + 2] >= seen.length) {
      throw new Error('Invalid building vertex index');
    }
    const a = vertex(words[i]);
    const b = vertex(words[i + 1]);
    const c = vertex(words[i + 2]);
    const x = f(positions[b] - positions[a]);
    const y = f(positions[b + 1] - positions[a + 1]);
    const z = f(positions[b + 2] - positions[a + 2]);
    const u = f(positions[c] - positions[a]);
    const v = f(positions[c + 1] - positions[a + 1]);
    const w = f(positions[c + 2] - positions[a + 2]);
    const nx = f(f(y * w) - f(z * v));
    const ny = f(f(z * u) - f(x * w));
    const nz = f(f(x * v) - f(y * u));
    // Match the Float32 cross product and accumulation used by the mesh exporter.
    const squaredLength = f(f(f(nx * nx) + f(ny * ny)) + f(nz * nz));
    const length = f(Math.sqrt(squaredLength)) || 1;
    normal[0] = nx / length;
    normal[1] = ny / length;
    normal[2] = nz / length;
    for (let k = i; k < i + 3; k++) {
      const index = words[k];
      if (seen[index]) continue;
      seen[index] = 1;
      const p = vertex(index) + 3;
      words[p] ^= bits[0];
      words[p + 1] ^= bits[1];
      words[p + 2] ^= bits[2];
    }
  }
}

export function unpackScene(name: string, input: Uint8Array<ArrayBuffer>, bytes: number): ArrayBuffer {
  if (name === 'surface_params.rgba8') {
    if (input.byteLength !== bytes) throw new Error('Invalid surface data length');
    if (input.buffer.byteLength === bytes) return input.buffer;
    return new Uint8Array(input).buffer;
  }
  const words = new Uint32Array(bytes / 4);
  const view = new DataView(input.buffer, input.byteOffset, input.byteLength);
  let cursor = 0;
  visitChannels(name, words, (filter, start, n, stride) => {
    if (filter === 'raw') {
      for (let i = 0; i < n; i++, cursor += 4) words[start + stride * i] = view.getUint32(cursor, true);
      return;
    }
    // A presence byte marks changed values (or occupied cells for roofs).
    const sparse = filter === 'delta' || filter === 'roof';
    const flags = cursor;
    let count = n;
    if (sparse) {
      if (cursor + n > input.length) throw new Error('Truncated scene flags');
      count = 0;
      for (let i = 0; i < n; i++) count += input[cursor++];
    }
    const base = cursor;
    cursor += 4 * count;
    if (cursor > input.length) throw new Error('Truncated scene channel');
    let prev = 0;
    let j = base;
    for (let i = 0, p = start; i < n; i++, p += stride) {
      if (sparse && !input[flags + i]) {
        words[p] = filter === 'roof' ? 0 : prev;
        continue;
      }
      const value = input[j] | (input[j + count] << 8) |
        (input[j + 2 * count] << 16) | (input[j + 3 * count] << 24);
      j++;
      const diff = (value >>> 1) ^ -(value & 1);
      prev = sparse ? (prev + diff) | 0 : diff;
      words[p] = prev;
    }
  });
  if (cursor !== input.length) throw new Error('Unexpected scene channel length');
  if (name === 'dem.f32') {
    const width = Math.sqrt(words.length);
    for (let pass = 0; pass < TERRAIN_ORDER; pass++) {
      for (let i = width; i < words.length; i++) words[i] += words[i - width];
      for (let i = 1; i < words.length; i++) words[i] += words[i - 1];
    }
  }
  if (name === 'buildings.bin') xorNormalPrediction(words);
  return words.buffer;
}
