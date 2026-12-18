/* vinci_model.js - weights loading + the three networks of Vinci (PRX text-to-image) on top of vinci_gpu.js.
 *   text encoder  T5-Gemma encoder (26 layers)      -> prompt embeddings
 *   transformer   PRX diffusion transformer (16)    -> velocity
 *   decoder       Flux VAE decoder                  -> pixels
 * The maths mirrors vinci_scratch.py (verified there against diffusers/transformers).
 */
(function (root) {
'use strict';
const G = (typeof require !== 'undefined' && typeof module !== 'undefined') ? require('./vinci_gpu.js') : root.VinciGpu;
const { F } = G;

// ================================================================ byte sources
class BufferSource {
  constructor(u8) { this.u8 = u8; this.size = u8.byteLength; }
  async read(off, len) { return this.u8.subarray(off, off + len); }
}

class FileSource {             // Node only
  constructor(path) { this.path = path; }
  async open() {
    const fs = require('fs');
    this.fd = await fs.promises.open(this.path, 'r');
    this.size = (await this.fd.stat()).size;
    return this;
  }
  async read(off, len) {
    const b = Buffer.allocUnsafe(len);
    let got = 0;
    while (got < len) { const r = await this.fd.read(b, got, len - got, off + got); if (!r.bytesRead) break; got += r.bytesRead; }
    return new Uint8Array(b.buffer, b.byteOffset, got);
  }
}

/** HTTP range source. Blocks of 8 MiB are kept in the browser Cache Storage, so a model is downloaded only once. */
class UrlSource {
  constructor(url, opts) {
    this.url = url; this.block = 8 << 20; this.inflight = new Map(); this.opts = opts || {};
    this.cacheName = this.opts.cacheName || 'vinci-blocks-v1'; this.bytes = 0; this.onBytes = this.opts.onBytes || null;
  }
  async open() {
    const r = await fetch(this.url, { headers: { Range: 'bytes=0-0' } });
    const cr = r.headers.get('Content-Range');
    if (!cr) throw new Error('The server does not support range requests (' + this.url + ')');
    this.size = parseInt(cr.split('/')[1], 10);
    await r.arrayBuffer();
    try { this.cache = typeof caches !== 'undefined' ? await caches.open(this.cacheName) : null; } catch (e) { this.cache = null; }
    return this;
  }
  keyFor(i) { return this.url + (this.url.includes('?') ? '&' : '?') + 'vblock=' + i; }
  async getBlock(i) {
    if (this.inflight.has(i)) return this.inflight.get(i);
    const p = (async () => {
      if (this.cache) {
        try { const hit = await this.cache.match(this.keyFor(i)); if (hit) return new Uint8Array(await hit.arrayBuffer()); } catch (e) { /* ignore */ }
      }
      const a = i * this.block, b = Math.min(this.size, a + this.block) - 1;
      let data = null;
      for (let attempt = 0; attempt < 5 && !data; attempt++) {
        try {
          const r = await fetch(this.url, { headers: { Range: `bytes=${a}-${b}` } });
          if (r.status !== 206 && r.status !== 200) throw new Error('HTTP ' + r.status);
          data = new Uint8Array(await r.arrayBuffer());
          if (data.length !== b - a + 1) throw new Error('short block');
        } catch (e) {
          data = null;
          if (attempt === 4) throw new Error('Download failed: ' + e.message);
          await new Promise((res) => setTimeout(res, 1000 * (attempt + 1)));
        }
      }
      if (this.cache) { try { await this.cache.put(this.keyFor(i), new Response(data)); } catch (e) { /* quota: just do not cache */ } }
      this.bytes += data.length; if (this.onBytes) this.onBytes(this.bytes);
      return data;
    })();
    this.inflight.set(i, p);
    p.finally(() => this.inflight.delete(i));
    return p;
  }
  async read(off, len) {
    const first = Math.floor(off / this.block), last = Math.floor((off + len - 1) / this.block);
    const out = new Uint8Array(len);
    for (let i = first; i <= last; i++) {
      const blk = await this.getBlock(i);
      const bs = i * this.block;
      const from = Math.max(off, bs), to = Math.min(off + len, bs + blk.length);
      out.set(blk.subarray(from - bs, to - bs), from - off);
    }
    return out;
  }
}

// ================================================================ zip (stored entries only)
class Zip {
  constructor(src) { this.src = src; this.entries = new Map(); }
  async open() {
    const src = this.src, size = src.size;
    const tailLen = Math.min(size, 70000);
    const tail = await src.read(size - tailLen, tailLen);
    const dv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
    let e = -1;
    for (let i = tail.length - 22; i >= 0; i--) if (dv.getUint32(i, true) === 0x06054b50) { e = i; break; }
    if (e < 0) throw new Error('Not a zip file');
    let count = dv.getUint16(e + 10, true), cdSize = dv.getUint32(e + 12, true), cdOff = dv.getUint32(e + 16, true);
    if (cdOff === 0xFFFFFFFF || count === 0xFFFF || cdSize === 0xFFFFFFFF) {            // zip64
      const l = e - 20;
      if (dv.getUint32(l, true) !== 0x07064b50) throw new Error('zip64 locator missing');
      const e64 = Number(dv.getBigUint64(l + 8, true));
      const h = await src.read(e64, 56); const hv = new DataView(h.buffer, h.byteOffset, h.byteLength);
      count = Number(hv.getBigUint64(32, true)); cdSize = Number(hv.getBigUint64(40, true)); cdOff = Number(hv.getBigUint64(48, true));
    }
    const cd = await src.read(cdOff, cdSize);
    const cv = new DataView(cd.buffer, cd.byteOffset, cd.byteLength);
    const td = new TextDecoder();
    let p = 0;
    for (let i = 0; i < count; i++) {
      if (cv.getUint32(p, true) !== 0x02014b50) throw new Error('bad central directory');
      const method = cv.getUint16(p + 10, true);
      let csize = cv.getUint32(p + 20, true), usize = cv.getUint32(p + 24, true);
      const nl = cv.getUint16(p + 28, true), el = cv.getUint16(p + 30, true), cl = cv.getUint16(p + 32, true);
      let lho = cv.getUint32(p + 42, true);
      const name = td.decode(cd.subarray(p + 46, p + 46 + nl));
      if (usize === 0xFFFFFFFF || csize === 0xFFFFFFFF || lho === 0xFFFFFFFF) {
        let q = p + 46 + nl; const end = q + el;
        while (q + 4 <= end) {
          const id = cv.getUint16(q, true), sz = cv.getUint16(q + 2, true);
          if (id === 1) {
            let r = q + 4;
            if (usize === 0xFFFFFFFF) { usize = Number(cv.getBigUint64(r, true)); r += 8; }
            if (csize === 0xFFFFFFFF) { csize = Number(cv.getBigUint64(r, true)); r += 8; }
            if (lho === 0xFFFFFFFF) { lho = Number(cv.getBigUint64(r, true)); r += 8; }
          }
          q += 4 + sz;
        }
      }
      if (method !== 0) throw new Error('compressed zip entries are not supported: ' + name);
      this.entries.set(name, { lho, size: usize, nl, el });
      p += 46 + nl + el + cl;
    }
    return this;
  }
  has(n) { return this.entries.has(n); }
  async read(name) {
    const en = this.entries.get(name);
    if (!en) throw new Error('missing in weights file: ' + name);
    const head = await this.src.read(en.lho, 30 + en.nl + 64);
    const hv = new DataView(head.buffer, head.byteOffset, head.byteLength);
    const start = en.lho + 30 + hv.getUint16(26, true) + hv.getUint16(28, true);
    return this.src.read(start, en.size);
  }
  async readRange(name, off, len) {
    const en = this.entries.get(name);
    const head = await this.src.read(en.lho, 30 + en.nl + 64);
    const hv = new DataView(head.buffer, head.byteOffset, head.byteLength);
    const start = en.lho + 30 + hv.getUint16(26, true) + hv.getUint16(28, true);
    return this.src.read(start + off, len);
  }
}

// ================================================================ small CPU helpers
function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  return out;
}
function align4(u8) {
  if ((u8.byteLength & 3) === 0 && (u8.byteOffset & 3) === 0) return new Uint32Array(u8.buffer, u8.byteOffset, u8.byteLength >> 2);
  const c = new Uint8Array((u8.byteLength + 3) & ~3); c.set(u8); return new Uint32Array(c.buffer);
}
function f32of(u8) {
  if ((u8.byteOffset & 3) === 0) return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength >> 2);
  const c = new Uint8Array(u8); return new Float32Array(c.buffer);
}
function u16of(u8) { const c = (u8.byteOffset & 1) ? new Uint8Array(u8) : u8; return new Uint16Array(c.buffer, c.byteOffset, c.byteLength >> 1); }

function randn(n, seed) {          // mulberry32 + Box-Muller
  let a = seed >>> 0;
  const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(rnd(), 1e-12), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v); if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

function sigmasFor(steps, shift, trainSteps) {
  shift = shift || 3.0; trainSteps = trainSteps || 1000;
  const sh = (s) => shift * s / (1 + (shift - 1) * s);
  const smax = sh(1.0), smin = sh(1 / trainSteps);
  const out = new Float32Array(steps + 1);
  for (let i = 0; i < steps; i++) {
    const ts = steps === 1 ? smax * trainSteps : smax * trainSteps + (smin * trainSteps - smax * trainSteps) * i / (steps - 1);
    out[i] = sh(ts / trainSteps);
  }
  out[steps] = 0;
  return out;
}

function timestepEmbedding(t, dim, factor, maxPeriod) {
  const half = dim / 2, out = new Float32Array(dim);
  for (let i = 0; i < half; i++) {
    const a = t * factor * Math.exp(-Math.log(maxPeriod) * i / half);
    out[i] = Math.cos(a); out[half + i] = Math.sin(a);
  }
  return out;
}

function ropeHalfTables(L, D, theta) {          // T5Gemma: angle = pos * theta^(-2i/D), i < D/2
  const h = D / 2, c = new Float32Array(L * h), s = new Float32Array(L * h);
  for (let l = 0; l < L; l++) for (let i = 0; i < h; i++) {
    const a = l * Math.pow(theta, -2 * i / D); c[l * h + i] = Math.cos(a); s[l * h + i] = Math.sin(a);
  }
  return [c, s];
}
function ropePairTables(gh, gw, axes, theta) {  // PRX: ids = (row, col); axis i uses dims axes[i]
  const L = gh * gw, h = (axes[0] + axes[1]) / 2, c = new Float32Array(L * h), s = new Float32Array(L * h);
  for (let r = 0; r < gh; r++) for (let q = 0; q < gw; q++) {
    const l = r * gw + q; let k = 0;
    [r, q].forEach((pos, ax) => {
      const d = axes[ax];
      for (let i = 0; i < d / 2; i++) { const a = pos * Math.pow(theta, -(2 * i) / d); c[l * h + k] = Math.cos(a); s[l * h + k] = Math.sin(a); k++; }
    });
  }
  return [c, s];
}

// ================================================================ the model
class Vinci {
  constructor(gpu, zip, manifest) {
    this.gpu = gpu; this.zip = zip; this.man = manifest; this.group = manifest.group || 64;
    this.pool = [];
    this.progress = () => {};
  }

  static async open(gpu, source, onProgress) {
    const zip = await new Zip(source).open();
    const man = JSON.parse(new TextDecoder().decode(await zip.read('manifest.json')));
    if (man.format !== 'vinci-1') throw new Error('Unknown weights format: ' + man.format);
    const v = new Vinci(gpu, zip, man);
    if (onProgress) v.progress = onProgress;
    return v;
  }

  // ---------------------------------------------------- buffers
  acquire(bytes) {
    bytes = Math.max(16, (bytes + 3) & ~3);
    let best = -1;
    for (let i = 0; i < this.pool.length; i++) { const b = this.pool[i]; if (b.size >= bytes && b.size <= bytes * 2 && (best < 0 || b.size < this.pool[best].size)) best = i; }
    if (best >= 0) return this.pool.splice(best, 1)[0];
    return this.gpu.buf(bytes);
  }
  release(b) { if (b) this.pool.push(b); }
  clearPool() { this.pool.forEach((b) => b.destroy()); this.pool = []; }

  // ---------------------------------------------------- weights
  async loadTensor(comp, name) {
    const full = comp + '/' + name, info = this.man.tensors[full];
    if (!info) throw new Error('tensor not in weights file: ' + full);
    const raw = await this.zip.read(full);
    const t = { t: info.t, shape: info.shape, bufs: [] };
    if (info.t === 'q8' || info.t === 'q4') {
      const s = await this.zip.read(full + '.s');
      t.W = this.gpu.upload(align4(raw)); t.S = this.gpu.upload(align4(s)); t.bufs.push(t.W, t.S);
    } else if (info.t === 'f16') {
      t.W = this.gpu.upload(f16ToF32(u16of(raw))); t.t = 'f32'; t.bufs.push(t.W);
    } else {
      t.W = this.gpu.upload(f32of(raw)); t.bufs.push(t.W);
    }
    return t;
  }

  /** load every tensor of a component into a Map, with limited parallelism */
  async loadComponent(comp, label) {
    const names = Object.keys(this.man.tensors).filter((k) => k.startsWith(comp + '/')).map((k) => k.slice(comp.length + 1));
    const w = {}; let done = 0, next = 0;
    const worker = async () => {
      while (next < names.length) {
        const n = names[next++];
        w[n] = await this.loadTensor(comp, n);
        done++; if (done % 8 === 0 || done === names.length) this.progress(label, done / names.length);
      }
    };
    await Promise.all([worker(), worker(), worker(), worker()]);
    return w;
  }
  freeWeights(w) { Object.values(w).forEach((t) => t.bufs.forEach((b) => b.destroy())); }

  mm(w, X, Y, M, o) {            // Y[M,N] = X[M,K] @ W^T (+bias)
    o = o || {};
    const t = w.wt;
    const N = o.N || t.shape[0], K = t.shape[1];
    this.gpu.matmul(t.t, X, t.W, t.S, o.bias === undefined ? w.bias && w.bias.W : o.bias, Y, M, N, K, { xoff: o.xoff, yoff: o.yoff, n0: o.n0, group: this.group });
  }
  lin(W, name, bias) {            // descriptor {wt, bias}
    const wt = W[name + '.weight'];
    if (!wt) throw new Error('missing weight ' + name);
    return { wt, bias: bias ? W[name + '.bias'] : null };
  }

  // ---------------------------------------------------- text encoder
  async embedRows(ids) {
    const info = this.man.tensors['te/embed_tokens.weight'], [V, D] = info.shape, G = this.group;
    const out = new Float32Array(ids.length * D);
    for (let i = 0; i < ids.length; i++) {
      const r = ids[i];
      const q = await this.zip.readRange('te/embed_tokens.weight', r * D / (info.t === 'q4' ? 2 : 1), D / (info.t === 'q4' ? 2 : 1));
      const s = f16ToF32(u16of(await this.zip.readRange('te/embed_tokens.weight.s', r * (D / G) * 2, (D / G) * 2)));
      for (let k = 0; k < D; k++) {
        let v;
        if (info.t === 'q8') v = (q[k] << 24 >> 24);
        else v = ((k & 1) ? q[k >> 1] >> 4 : q[k >> 1] & 15) - 8;
        out[i * D + k] = v * s[(k / G) | 0] * Math.sqrt(D);
      }
    }
    return out;
  }

  /** list of id arrays -> list of Float32Array [L, hidden] (final-normed encoder output); weights are loaded once */
  async encode(idsList) {
    this.progress('Loading text encoder', 0);
    const W = await this.loadComponent('te', 'Loading text encoder');
    const out = [];
    for (const ids of idsList) out.push(await this._encodeOne(W, ids));
    this.clearPool(); this.freeWeights(W);
    return out;
  }

  async _encodeOne(W, ids) {
    const c = this.man.te, gpu = this.gpu, L = ids.length, D = c.hidden, H = c.heads, KV = c.kv_heads, hd = c.head_dim;
    const emb = await this.embedRows(ids);
    const x = gpu.upload(emb);
    const [cs, sn] = ropeHalfTables(L, hd, c.theta);
    const C = gpu.upload(cs), S = gpu.upload(sn);
    const f = (n) => L * n * 4;
    const h = this.acquire(f(D)), q = this.acquire(f(H * hd)), k = this.acquire(f(KV * hd)), v = this.acquire(f(KV * hd)), ao = this.acquire(f(H * hd));
    const o = this.acquire(f(D)), n2 = this.acquire(f(D)), g = this.acquire(f(c.inter)), u = this.acquire(f(c.inter)), a = this.acquire(f(c.inter));
    for (let l = 0; l < c.layers; l++) {
      const p = `layers.${l}.`;
      gpu.norm(x, W[p + 'pre_self_attn_layernorm.weight'].W, null, h, L, D, 2, c.eps);
      this.mm(this.lin(W, p + 'self_attn.q_proj'), h, q, L);
      this.mm(this.lin(W, p + 'self_attn.k_proj'), h, k, L);
      this.mm(this.lin(W, p + 'self_attn.v_proj'), h, v, L);
      gpu.rope(q, C, S, L, H, hd, 1);
      gpu.rope(k, C, S, L, KV, hd, 1);
      gpu.attn(q, k, v, ao, L, L, H, KV, hd, Math.pow(c.query_pre_attn_scalar, -0.5), c.softcap);
      this.mm(this.lin(W, p + 'self_attn.o_proj'), ao, o, L);
      gpu.norm(o, W[p + 'post_self_attn_layernorm.weight'].W, null, n2, L, D, 2, c.eps);
      gpu.axpy(x, n2, null, L * D, D);
      gpu.norm(x, W[p + 'pre_feedforward_layernorm.weight'].W, null, h, L, D, 2, c.eps);
      this.mm(this.lin(W, p + 'mlp.gate_proj'), h, g, L);
      this.mm(this.lin(W, p + 'mlp.up_proj'), h, u, L);
      gpu.glu(g, u, a, L * c.inter, 0);
      this.mm(this.lin(W, p + 'mlp.down_proj'), a, o, L);
      gpu.norm(o, W[p + 'post_feedforward_layernorm.weight'].W, null, n2, L, D, 2, c.eps);
      gpu.axpy(x, n2, null, L * D, D);
      if (l % 4 === 3) { await gpu.flush(); this.progress('Encoding prompt', (l + 1) / c.layers); }
    }
    gpu.norm(x, W['norm.weight'].W, null, h, L, D, 2, c.eps);
    await gpu.flush();
    const out = new Float32Array(await gpu.read(h, L * D * 4));
    [x, C, S].forEach((b) => b.destroy());
    [h, q, k, v, ao, o, n2, g, u, a].forEach((b) => this.release(b));
    return out;
  }

  // ---------------------------------------------------- diffusion transformer
  async loadDit() { this.dit = await this.loadComponent('dit', 'Loading transformer'); }
  freeDit() { if (this.dit) { this.freeWeights(this.dit); this.dit = null; } this.clearPool(); }

  /** prepare a prompt branch: text projection + per-layer text K/V (they do not depend on the timestep or the image) */
  async prepareBranch(ctx, Lt) {
    const c = this.man.dit, gpu = this.gpu, W = this.dit, hid = c.hidden, hd = hid / c.heads;
    const cb = gpu.upload(ctx), tx = this.acquire(Lt * hid * 4);
    this.mm(this.lin(W, 'txt_in', true), cb, tx, Lt);
    const br = { Lt, tK: [], tV: [] };
    const raw = this.acquire(Lt * hid * 4);
    for (let l = 0; l < c.depth; l++) {
      const p = `blocks.${l}.attention.`;
      const K = gpu.buf(Lt * hid * 4), V = gpu.buf(Lt * hid * 4);
      this.mm(this.lin(W, p + 'txt_kv_proj'), tx, raw, Lt, { N: hid, n0: 0 });
      gpu.norm(raw, W[p + 'norm_added_k.weight'].W, null, K, Lt * c.heads, hd, 1, 1e-6);
      this.mm(this.lin(W, p + 'txt_kv_proj'), tx, V, Lt, { N: hid, n0: hid });
      br.tK.push(K); br.tV.push(V);
    }
    await gpu.flush();
    cb.destroy(); this.release(tx); this.release(raw);
    return br;
  }
  freeBranch(br) { br.tK.forEach((b) => b.destroy()); br.tV.forEach((b) => b.destroy()); }

  /** one velocity prediction. lat: Float32Array [C, H, W], t in [0,1]. Returns Float32Array [C, H, W]. */
  async velocity(lat, Hh, Ww, t, br) {
    const c = this.man.dit, gpu = this.gpu, W = this.dit, hid = c.hidden, nh = c.heads, hd = hid / nh, p = c.patch, Cc = c.channels;
    const gh = Hh / p, gw = Ww / p, L = gh * gw, Lt = br.Lt, pd = Cc * p * p;
    // patchify: [gh*gw, C*p*p]
    const seq = new Float32Array(L * pd);
    for (let y = 0; y < gh; y++) for (let xg = 0; xg < gw; xg++) for (let ch = 0; ch < Cc; ch++) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++)
      seq[(y * gw + xg) * pd + ch * p * p + a * p + b] = lat[(ch * Hh + y * p + a) * Ww + xg * p + b];
    const sb = gpu.upload(seq);
    const x = this.acquire(L * hid * 4), h = this.acquire(L * hid * 4), tq = this.acquire(L * hid * 4), q = this.acquire(L * hid * 4);
    const Kj = this.acquire((Lt + L) * hid * 4), Vj = this.acquire((Lt + L) * hid * 4), ao = this.acquire(L * hid * 4), o = this.acquire(L * hid * 4);
    const g = this.acquire(L * c.mlp * 4), u = this.acquire(L * c.mlp * 4), a = this.acquire(L * c.mlp * 4);
    const modb = this.acquire(6 * hid * 4), vec = this.acquire(hid * 4), vecS = this.acquire(hid * 4), tmp = this.acquire(hid * 4);
    const te = gpu.upload(timestepEmbedding(t, 256, c.time_factor, c.time_max_period));
    const [cs, sn] = ropePairTables(gh, gw, c.axes, c.theta);
    const C = gpu.upload(cs), S = gpu.upload(sn);
    this.mm(this.lin(W, 'img_in', true), sb, x, L);
    this.mm(this.lin(W, 'time_in.in_layer', true), te, tmp, 1);
    gpu.glu(tmp, null, vecS, hid, 2);
    this.mm(this.lin(W, 'time_in.out_layer', true), vecS, vec, 1);
    gpu.glu(vec, null, vecS, hid, 2);
    for (let l = 0; l < c.depth; l++) {
      const bp = `blocks.${l}.`, ap = bp + 'attention.';
      this.mm(this.lin(W, bp + 'modulation.lin', true), vecS, modb, 1);
      // shift1 0, scale1 1, gate1 2, shift2 3, scale2 4, gate2 5 (units of hid)
      gpu.norm(x, null, modb, h, L, hid, 3, 1e-6, { so: hid, ho: 0 });
      const qkv = this.lin(W, ap + 'img_qkv_proj');
      this.mm(qkv, h, tq, L, { N: hid, n0: 0 });
      gpu.norm(tq, W[ap + 'norm_q.weight'].W, null, q, L * nh, hd, 1, 1e-6);
      this.mm(qkv, h, tq, L, { N: hid, n0: hid });
      gpu.norm(tq, W[ap + 'norm_k.weight'].W, null, Kj, L * nh, hd, 1, 1e-6, { yoff: Lt * hid });
      this.mm(qkv, h, Vj, L, { N: hid, n0: 2 * hid, yoff: Lt * hid });
      gpu.copy(br.tK[l], Kj, Lt * hid, 0, 0);
      gpu.copy(br.tV[l], Vj, Lt * hid, 0, 0);
      gpu.rope(q, C, S, L, nh, hd, 0, 0, 0);
      gpu.rope(Kj, C, S, L, nh, hd, 0, Lt * hid, 0);
      gpu.attn(q, Kj, Vj, ao, L, Lt + L, nh, nh, hd, Math.pow(hd, -0.5), 0);
      this.mm(this.lin(W, ap + 'to_out.0'), ao, o, L);
      gpu.axpy(x, o, modb, L * hid, hid, { goff: 2 * hid });
      gpu.norm(x, null, modb, h, L, hid, 3, 1e-6, { so: 4 * hid, ho: 3 * hid });
      this.mm(this.lin(W, bp + 'gate_proj'), h, g, L);
      this.mm(this.lin(W, bp + 'up_proj'), h, u, L);
      gpu.glu(g, u, a, L * c.mlp, 0);
      this.mm(this.lin(W, bp + 'down_proj'), a, o, L);
      gpu.axpy(x, o, modb, L * hid, hid, { goff: 5 * hid });
      if (l % 2 === 1) await gpu.flush();
    }
    this.mm(this.lin(W, 'final_layer.adaLN_modulation.1', true), vecS, modb, 1);
    gpu.norm(x, null, modb, h, L, hid, 3, 1e-6, { so: hid, ho: 0 });
    const outb = this.acquire(L * pd * 4);
    this.mm(this.lin(W, 'final_layer.linear', true), h, outb, L);
    await gpu.flush();
    const res = new Float32Array(await gpu.read(outb, L * pd * 4));
    [sb, te, C, S].forEach((b) => b.destroy());
    [x, h, tq, q, Kj, Vj, ao, o, g, u, a, modb, vec, vecS, tmp, outb].forEach((b) => this.release(b));
    const out = new Float32Array(Cc * Hh * Ww);
    for (let y = 0; y < gh; y++) for (let xg = 0; xg < gw; xg++) for (let ch = 0; ch < Cc; ch++) for (let a2 = 0; a2 < p; a2++) for (let b = 0; b < p; b++)
      out[(ch * Hh + y * p + a2) * Ww + xg * p + b] = res[(y * gw + xg) * pd + ch * p * p + a2 * p + b];
    return out;
  }

  // ---------------------------------------------------- VAE decoder
  async loadVae() { this.vae = await this.loadComponent('vae', 'Loading decoder'); }
  freeVae() { if (this.vae) { this.freeWeights(this.vae); this.vae = null; } this.clearPool(); }

  async decode(z, h, w) {
    const gpu = this.gpu, c = this.man.vae, W = this.vae, Gp = c.groups;
    const T = (n) => W[n].W;
    const sizeOf = (C, H, Wd) => C * H * Wd * 4;
    const conv = (x, C, O, H, Wd, name, ks) => {
      const y = this.acquire(sizeOf(O, H, Wd));
      gpu.conv(x, T(name + '.weight'), T(name + '.bias'), y, C, O, H, Wd, ks);
      return y;
    };
    const gn = (x, C, H, Wd, name, act) => {
      const y = this.acquire(sizeOf(C, H, Wd));
      gpu.groupnorm(x, T(name + '.weight'), T(name + '.bias'), y, C, H * Wd, Gp, act, 1e-6);
      return y;
    };
    const resnet = async (x, Ci, Co, H, Wd, p) => {
      const a = gn(x, Ci, H, Wd, p + 'norm1', true);
      const b = conv(a, Ci, Co, H, Wd, p + 'conv1', 3); this.release(a);
      const d = gn(b, Co, H, Wd, p + 'norm2', true); this.release(b);
      const e = conv(d, Co, Co, H, Wd, p + 'conv2', 3); this.release(d);
      if (W[p + 'conv_shortcut.weight']) {
        const s = conv(x, Ci, Co, H, Wd, p + 'conv_shortcut', 1);
        gpu.axpy(e, s, null, Co * H * Wd, 1); this.release(s);
      } else gpu.axpy(e, x, null, Co * H * Wd, 1);
      this.release(x);
      await gpu.flush();
      return e;
    };
    const zb = gpu.upload(z);
    let H = h, Wd = w, C = c.latent;
    let x = conv(zb, C, c.block_out[c.block_out.length - 1], H, Wd, 'decoder.conv_in', 3); this.release(zb);
    C = c.block_out[c.block_out.length - 1];
    x = await resnet(x, C, C, H, Wd, 'decoder.mid_block.resnets.0.');
    {   // mid attention (single head over all pixels)
      const p = 'decoder.mid_block.attentions.0.', HW = H * Wd;
      const xn = gn(x, C, H, Wd, p + 'group_norm', false);
      const t = this.acquire(sizeOf(C, H, Wd)); gpu.transpose(xn, t, C, HW); this.release(xn);
      const q = this.acquire(sizeOf(C, H, Wd)), k = this.acquire(sizeOf(C, H, Wd)), v = this.acquire(sizeOf(C, H, Wd)), ao = this.acquire(sizeOf(C, H, Wd));
      this.mm(this.lin(W, p + 'to_q', true), t, q, HW); this.mm(this.lin(W, p + 'to_k', true), t, k, HW); this.mm(this.lin(W, p + 'to_v', true), t, v, HW);
      gpu.attn(q, k, v, ao, HW, HW, 1, 1, C, Math.pow(C, -0.5), 0);
      this.mm(this.lin(W, p + 'to_out.0', true), ao, q, HW);
      gpu.transpose(q, t, HW, C);
      gpu.axpy(x, t, null, C * HW, 1);
      [t, q, k, v, ao].forEach((b) => this.release(b));
      await gpu.flush();
    }
    x = await resnet(x, C, C, H, Wd, 'decoder.mid_block.resnets.1.');
    const rev = c.block_out.slice().reverse();
    for (let i = 0; i < rev.length; i++) {
      for (let j = 0; j < c.layers + 1; j++) { x = await resnet(x, C, rev[i], H, Wd, `decoder.up_blocks.${i}.resnets.${j}.`); C = rev[i]; }
      if (i !== rev.length - 1) {
        const u = this.acquire(sizeOf(C, 2 * H, 2 * Wd)); gpu.up2(x, u, C, H, Wd); this.release(x);
        H *= 2; Wd *= 2;
        x = conv(u, C, C, H, Wd, `decoder.up_blocks.${i}.upsamplers.0.conv`, 3); this.release(u);
        await gpu.flush();
      }
      this.progress('Decoding image', (i + 1) / rev.length);
    }
    const a = gn(x, C, H, Wd, 'decoder.conv_norm_out', true); this.release(x);
    const out = conv(a, C, 3, H, Wd, 'decoder.conv_out', 3); this.release(a);
    await gpu.flush();
    const img = new Float32Array(await gpu.read(out, 3 * H * Wd * 4));
    this.release(out);
    return { img, H, W: Wd };
  }
}

const api = { Vinci, Zip, BufferSource, FileSource, UrlSource, randn, sigmasFor, f16ToF32 };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.VinciModel = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
