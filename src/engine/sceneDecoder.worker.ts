import { unpackScene, type PackedAsset } from './scenePack';

interface DecodeRequest {
  name: string;
  pack: PackedAsset;
  filtered: ArrayBuffer;
}

// Both buffers are transferred, not cloned. Validate the final data before GPU upload.
self.onmessage = async ({ data }: MessageEvent<DecodeRequest>) => {
  try {
    const { name, pack, filtered } = data;
    const restored = unpackScene(name, new Uint8Array(filtered), pack.bytes);
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', restored));
    const hex = Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
    if (hex !== pack.sha256) throw new Error('Scene checksum mismatch');
    self.postMessage(restored, { transfer: [restored] });
  } catch (error) {
    self.postMessage(String(error));
  }
};
