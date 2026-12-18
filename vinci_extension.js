(function (require, module, exports) {
/* vinci_gpu.js - WebGPU compute layer for Vinci (PRX text-to-image).
 * Works in browsers and in Node (npm "webgpu" package). No dependencies.
 * Everything is float32 in the kernels; weights are dequantized on the fly (q8 / q4 + float16 group scales).
 */
(function (root) {
'use strict';

const WG1 = 32768;   // 1-D dispatches are folded into x * y with x <= 32768

// ---------------------------------------------------------------- WGSL sources
const PRE = `
fn pu(i: u32) -> u32 { return P[i >> 2u][i & 3u]; }
fn pf(i: u32) -> f32 { return bitcast<f32>(pu(i)); }
`;

function decl(binds) {
  let s = '@group(0) @binding(0) var<uniform> P: array<vec4<u32>, 4>;\n';
  binds.forEach((b, i) => {
    const ty = b.startsWith('u') ? 'u32' : 'f32';
    const rw = b.split(':')[0].endsWith('rw') ? 'read_write' : 'read';
    s += `@group(0) @binding(${i + 1}) var<storage, ${rw}> ${b.split(':')[1]}: array<${ty}>;\n`;
  });
  return s + PRE;
}

// bind spec: 'f:name' f32 read, 'frw:name' f32 read_write, 'u:name' u32 read
function matmulWGSL(type) {
  const binds = type === 'f32' ? ['f:X', 'f:W', 'u:S', 'f:Bi', 'frw:Y'] : ['f:X', 'u:W', 'u:S', 'f:Bi', 'frw:Y'];
  let deq;
  if (type === 'q8') {
    deq = `
      let idx = row * K + k;
      let wd = W[idx >> 2u];
      let b = (wd >> ((idx & 3u) * 8u)) & 255u;
      let q = f32(bitcast<i32>(b << 24u) >> 24u);
      let si = row * (K / G) + k / G;
      let two = unpack2x16float(S[si >> 1u]);
      return q * select(two.x, two.y, (si & 1u) == 1u);`;
  } else if (type === 'q4') {
    deq = `
      let bi = (row * K + k) >> 1u;
      let wd = W[bi >> 2u];
      let byte = (wd >> ((bi & 3u) * 8u)) & 255u;
      let nib = select(byte & 15u, byte >> 4u, (k & 1u) == 1u);
      let si = row * (K / G) + k / G;
      let two = unpack2x16float(S[si >> 1u]);
      return (f32(nib) - 8.0) * select(two.x, two.y, (si & 1u) == 1u);`;
  } else {
    deq = `return W[row * K + k];`;
  }
  return decl(binds) + `
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
fn deq(row: u32, k: u32, K: u32, G: u32) -> f32 { ${deq} }
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let M = pu(0u); let N = pu(1u); let K = pu(2u); let xoff = pu(3u); let yoff = pu(4u);
  let nrow0 = pu(5u); let hasBias = pu(6u); let G = pu(7u);
  let tx = li.x; let ty = li.y; let tid = ty * 16u + tx;
  let m0 = wg.y * 64u; let nt = wg.x * 64u;
  var acc: array<f32, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    for (var i = 0u; i < 4u; i++) {
      let idx = tid + i * 256u;
      let r = idx / 16u; let kk = idx % 16u;
      var a = 0.0;
      if (m0 + r < M && k0 + kk < K) { a = X[xoff + (m0 + r) * K + k0 + kk]; }
      As[kk * 64u + r] = a;
      var b = 0.0;
      if (nt + r < N && k0 + kk < K) { b = deq(nrow0 + nt + r, k0 + kk, K, G); }
      Bs[kk * 64u + r] = b;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var bv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = As[kk * 64u + ty * 4u + i]; bv[i] = Bs[kk * 64u + tx * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] += av[i] * bv[j]; } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let m = m0 + ty * 4u + i; let n = nt + tx * 4u + j;
      if (m < M && n < N) {
        var v = acc[i * 4u + j];
        if (hasBias == 1u) { v += Bi[n]; }
        Y[yoff + m * N + n] = v;
      }
    }
  }
}`;
}

const NORM_WGSL = decl(['f:X', 'f:W', 'f:V', 'frw:Y']) + `
var<workgroup> red: array<f32, 256>;
fn reduce(lid: u32, v: f32) -> f32 {
  red[lid] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) { if (lid < s) { red[lid] += red[lid + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let R = pu(0u); let D = pu(1u); let mode = pu(2u); let eps = pf(3u);
  let xoff = pu(4u); let yoff = pu(5u); let so = pu(6u); let ho = pu(7u);
  let row = wg.x + wg.y * ${WG1}u;
  if (row >= R) { return; }
  let lid = li.x; let base = xoff + row * D; let ob = yoff + row * D;
  var s = 0.0;
  if (mode == 0u || mode == 3u) {
    for (var i = lid; i < D; i += 256u) { s += X[base + i]; }
    let mean = reduce(lid, s) / f32(D);
    var q = 0.0;
    for (var i = lid; i < D; i += 256u) { let d = X[base + i] - mean; q += d * d; }
    let inv = inverseSqrt(reduce(lid, q) / f32(D) + eps);
    for (var i = lid; i < D; i += 256u) {
      var y = (X[base + i] - mean) * inv;
      if (mode == 3u) { y = (1.0 + V[so + i]) * y + V[ho + i]; }
      Y[ob + i] = y;
    }
  } else {
    for (var i = lid; i < D; i += 256u) { let v = X[base + i]; s += v * v; }
    let inv = inverseSqrt(reduce(lid, s) / f32(D) + eps);
    for (var i = lid; i < D; i += 256u) {
      var w = W[i]; if (mode == 2u) { w = 1.0 + w; }
      Y[ob + i] = X[base + i] * inv * w;
    }
  }
}`;

const AXPY_WGSL = decl(['frw:A', 'f:B', 'f:V']) + `
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let n = pu(0u); let D = pu(1u); let gmode = pu(2u); let goff = pu(3u); let aoff = pu(4u); let boff = pu(5u);
  let i = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (i >= n) { return; }
  var g = 1.0;
  if (gmode == 1u) { g = V[goff + i % D]; }
  A[aoff + i] += g * B[boff + i];
}`;

const GLU_WGSL = decl(['f:A', 'f:B', 'frw:O']) + `
fn tanh_s(z: f32) -> f32 { return tanh(clamp(z, -15.0, 15.0)); }   // some drivers return NaN for tanh of large values
fn gelu_t(x: f32) -> f32 { return 0.5 * x * (1.0 + tanh_s(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let n = pu(0u); let mode = pu(1u);
  let i = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (i >= n) { return; }
  let a = A[i];
  if (mode == 0u) { O[i] = gelu_t(a) * B[i]; }
  else if (mode == 1u) { O[i] = a / (1.0 + exp(-a)) * B[i]; }
  else { O[i] = a / (1.0 + exp(-a)); }
}`;

const COPY_WGSL = decl(['f:A', 'frw:O']) + `
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let n = pu(0u); let aoff = pu(1u); let ooff = pu(2u);
  let i = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (i >= n) { return; }
  O[ooff + i] = A[aoff + i];
}`;

const ROPE_WGSL = decl(['frw:X', 'f:C', 'f:S']) + `
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let L = pu(0u); let H = pu(1u); let D = pu(2u); let mode = pu(3u); let xoff = pu(4u); let toff = pu(5u);
  let h2 = D / 2u;
  let t = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (t >= L * H * h2) { return; }
  let i = t % h2; let hh = (t / h2) % H; let l = t / (h2 * H);
  let c = C[(toff + l) * h2 + i]; let s = S[(toff + l) * h2 + i];
  let base = xoff + (l * H + hh) * D;
  if (mode == 0u) {            // adjacent pairs
    let a = X[base + 2u * i]; let b = X[base + 2u * i + 1u];
    X[base + 2u * i] = c * a - s * b;
    X[base + 2u * i + 1u] = s * a + c * b;
  } else {                      // rotate_half
    let a = X[base + i]; let b = X[base + i + h2];
    X[base + i] = a * c - b * s;
    X[base + i + h2] = b * c + a * s;
  }
}`;

const ATTN_WGSL = decl(['f:Q', 'f:K', 'f:V', 'frw:O']) + `
var<workgroup> qs: array<f32, 512>;
var<workgroup> sc: array<f32, 128>;
var<workgroup> rd: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let Lq = pu(0u); let Lk = pu(1u); let H = pu(2u); let KV = pu(3u); let D = pu(4u);
  let scale = pf(5u); let cap = pf(6u);
  let qoff = pu(7u); let koff = pu(8u); let voff = pu(9u); let ooff = pu(10u);
  let g = wg.x + wg.y * ${WG1}u;
  if (g >= Lq * H) { return; }
  let lid = li.x;
  let qi = g / H; let h = g % H; let kvh = h / (H / KV);
  let qb = qoff + (qi * H + h) * D;
  for (var d = lid; d < D; d += 128u) { qs[d] = Q[qb + d]; }
  workgroupBarrier();
  var m = -1.0e30; var l = 0.0;
  var acc: array<f32, 4>;
  for (var j = 0u; j < 4u; j++) { acc[j] = 0.0; }
  for (var kb = 0u; kb < Lk; kb += 128u) {
    let key = kb + lid;
    var s = -1.0e30;
    if (key < Lk) {
      let kbase = koff + (key * KV + kvh) * D;
      var dot = 0.0;
      for (var d = 0u; d < D; d++) { dot += qs[d] * K[kbase + d]; }
      s = dot * scale;
      if (cap > 0.0) { s = tanh(clamp(s / cap, -15.0, 15.0)) * cap; }
    }
    rd[lid] = s; workgroupBarrier();
    for (var st = 64u; st > 0u; st = st >> 1u) { if (lid < st) { rd[lid] = max(rd[lid], rd[lid + st]); } workgroupBarrier(); }
    let bm = rd[0]; workgroupBarrier();
    let mn = max(m, bm);
    let alpha = exp(m - mn);
    var p = 0.0;
    if (key < Lk) { p = exp(s - mn); }
    sc[lid] = p; rd[lid] = p; workgroupBarrier();
    for (var st = 64u; st > 0u; st = st >> 1u) { if (lid < st) { rd[lid] += rd[lid + st]; } workgroupBarrier(); }
    let bs = rd[0]; workgroupBarrier();
    l = l * alpha + bs;
    let cnt = min(128u, Lk - kb);
    for (var j = 0u; j < 4u; j++) {
      let d = lid + j * 128u;
      var a = acc[j] * alpha;
      if (d < D) {
        for (var jj = 0u; jj < cnt; jj++) { a += sc[jj] * V[voff + ((kb + jj) * KV + kvh) * D + d]; }
      }
      acc[j] = a;
    }
    workgroupBarrier();
    m = mn;
  }
  for (var j = 0u; j < 4u; j++) {
    let d = lid + j * 128u;
    if (d < D) { O[ooff + (qi * H + h) * D + d] = acc[j] / l; }
  }
}`;

const CONV_WGSL = decl(['f:X', 'f:W', 'f:Bi', 'frw:Y']) + `
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let C = pu(0u); let O = pu(1u); let H = pu(2u); let Wd = pu(3u); let ks = pu(4u);
  let o = wg.y;
  let p = wg.x * 64u + li.x;
  if (p >= H * Wd || o >= O) { return; }
  let py = i32(p / Wd); let px = i32(p % Wd);
  let pad = i32(ks / 2u);
  var acc = Bi[o];
  for (var c = 0u; c < C; c++) {
    for (var ky = 0u; ky < ks; ky++) {
      let yy = py + i32(ky) - pad;
      if (yy < 0 || yy >= i32(H)) { continue; }
      for (var kx = 0u; kx < ks; kx++) {
        let xx = px + i32(kx) - pad;
        if (xx < 0 || xx >= i32(Wd)) { continue; }
        acc += X[(c * H + u32(yy)) * Wd + u32(xx)] * W[((o * C + c) * ks + ky) * ks + kx];
      }
    }
  }
  Y[o * H * Wd + p] = acc;
}`;

const GN_WGSL = decl(['f:X', 'f:W', 'f:Bi', 'frw:Y']) + `
var<workgroup> red: array<f32, 256>;
fn reduce(lid: u32, v: f32) -> f32 {
  red[lid] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) { if (lid < s) { red[lid] += red[lid + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let C = pu(0u); let HW = pu(1u); let G = pu(2u); let act = pu(3u); let eps = pf(4u);
  let g = wg.x; let lid = li.x;
  let cpg = C / G; let n = cpg * HW; let base = g * cpg * HW;
  var s = 0.0;
  for (var i = lid; i < n; i += 256u) { s += X[base + i]; }
  let mean = reduce(lid, s) / f32(n);
  var q = 0.0;
  for (var i = lid; i < n; i += 256u) { let d = X[base + i] - mean; q += d * d; }
  let inv = inverseSqrt(reduce(lid, q) / f32(n) + eps);
  for (var i = lid; i < n; i += 256u) {
    let c = g * cpg + i / HW;
    var y = (X[base + i] - mean) * inv * W[c] + Bi[c];
    if (act == 1u) { y = y / (1.0 + exp(-y)); }
    Y[base + i] = y;
  }
}`;

const UP_WGSL = decl(['f:X', 'frw:Y']) + `
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let C = pu(0u); let H = pu(1u); let W = pu(2u);
  let i = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (i >= C * H * 4u * W) { return; }
  let ox = i % (2u * W); let oy = (i / (2u * W)) % (2u * H); let c = i / (4u * H * W);
  Y[i] = X[(c * H + oy / 2u) * W + ox / 2u];
}`;

const TR_WGSL = decl(['f:X', 'frw:Y']) + `
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  let R = pu(0u); let Cc = pu(1u);
  let i = (wg.x + wg.y * ${WG1}u) * 256u + li.x;
  if (i >= R * Cc) { return; }
  let r = i / Cc; let c = i % Cc;
  Y[c * R + r] = X[i];
}`;

// name -> {src, binds}
const KERNELS = {
  norm: { src: NORM_WGSL, n: 4 }, axpy: { src: AXPY_WGSL, n: 3, rw: [0] }, glu: { src: GLU_WGSL, n: 3 },
  copy: { src: COPY_WGSL, n: 2 }, rope: { src: ROPE_WGSL, n: 3, rw: [0] }, attn: { src: ATTN_WGSL, n: 4 },
  conv: { src: CONV_WGSL, n: 4 }, gn: { src: GN_WGSL, n: 4 }, up: { src: UP_WGSL, n: 2 }, tr: { src: TR_WGSL, n: 2 },
};
// which bindings are writable per kernel (index into storage bindings, 0-based)
const WRITABLE = {
  norm: [3], axpy: [0], glu: [2], copy: [1], rope: [0], attn: [3], conv: [3], gn: [3], up: [1], tr: [1],
  mm: [4],
};

// ---------------------------------------------------------------- GPU wrapper
class Gpu {
  static async create(gpuNs, opts) {
    const nav = gpuNs || (typeof navigator !== 'undefined' ? navigator.gpu : null);
    if (!nav) throw new Error('WebGPU is not available in this browser.');
    const adapter = await nav.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found.');
    const L = adapter.limits;
    const want = {
      maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxComputeInvocationsPerWorkgroup: Math.min(256, L.maxComputeInvocationsPerWorkgroup),
      maxStorageBuffersPerShaderStage: Math.min(8, L.maxStorageBuffersPerShaderStage),
    };
    const device = await adapter.requestDevice({ requiredLimits: want });
    device.lost.then((i) => { if (opts && opts.onLost) opts.onLost(i); else console.error('WebGPU device lost:', i.message); });
    return new Gpu(device, adapter);
  }

  constructor(device, adapter) {
    this.dev = device; this.adapter = adapter; this.pipes = {}; this.layouts = {};
    this.limits = device.limits;
    this.dummy = this.buf(16);
    this.reset();
  }

  info() { return { maxBuffer: this.limits.maxBufferSize, maxBinding: this.limits.maxStorageBufferBindingSize }; }

  buf(bytes, usage) {
    const size = Math.max(16, (bytes + 3) & ~3);
    if (size > this.limits.maxBufferSize) throw new Error(`Buffer of ${(size / 1e6).toFixed(0)} MB exceeds this GPU's limit (${(this.limits.maxBufferSize / 1e6).toFixed(0)} MB). Try a smaller image size.`);
    return this.dev.createBuffer({ size, usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) });
  }

  upload(data) {            // TypedArray (any) -> GPU buffer
    const u8 = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const b = this.buf(u8.byteLength);
    const padded = u8.byteLength & 3 ? new Uint8Array((u8.byteLength + 3) & ~3) : null;
    if (padded) { padded.set(u8); this.dev.queue.writeBuffer(b, 0, padded); } else this.dev.queue.writeBuffer(b, 0, u8);
    return b;
  }

  async read(buffer, bytes, offset) {
    const st = this.dev.createBuffer({ size: (bytes + 3) & ~3, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.dev.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, offset || 0, st, 0, (bytes + 3) & ~3);
    this.dev.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const out = st.getMappedRange().slice(0, bytes);
    st.unmap(); st.destroy();
    return out;
  }

  pipeline(name, src, nbind, writable) {
    if (this.pipes[name]) return this.pipes[name];
    const entries = [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } }];
    for (let i = 0; i < nbind; i++) entries.push({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: writable.includes(i) ? 'storage' : 'read-only-storage' } });
    const bgl = this.dev.createBindGroupLayout({ entries });
    const module = this.dev.createShaderModule({ code: src });
    const pipe = this.dev.createComputePipeline({ layout: this.dev.createPipelineLayout({ bindGroupLayouts: [bgl] }), compute: { module, entryPoint: 'main' } });
    return (this.pipes[name] = { pipe, bgl });
  }

  kernel(name) { const k = KERNELS[name]; return this.pipeline(name, k.src, k.n, WRITABLE[name]); }
  matmulKernel(type) { return this.pipeline('mm_' + type, matmulWGSL(type), 5, WRITABLE.mm); }

  // ---- batched dispatch recording
  reset() { this.ops = []; }

  matmul(type, X, W, S, Bias, Y, M, N, K, o) {
    o = o || {};
    this._push(this.matmulKernel(type), [M, N, K, o.xoff || 0, o.yoff || 0, o.n0 || 0, Bias ? 1 : 0, o.group || 64],
      [X, W, S || this.dummy, Bias || this.dummy, Y], Math.ceil(N / 64), Math.ceil(M / 64));
  }

  async flush(label) {
    const ops = this.ops; this.ops = [];
    if (!ops.length) return;
    const dev = this.dev;
    const CH = 2000;
    for (let a = 0; a < ops.length; a += CH) {
      const part = ops.slice(a, a + CH);
      const pbuf = dev.createBuffer({ size: part.length * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const all = new Uint32Array(part.length * 64);
      part.forEach((op, i) => all.set(op.u, i * 64));
      dev.queue.writeBuffer(pbuf, 0, all);
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      part.forEach((op, i) => {
        const entries = [{ binding: 0, resource: { buffer: pbuf, offset: 0, size: 64 } }];
        op.bindings.forEach((b, j) => entries.push({ binding: j + 1, resource: { buffer: b } }));
        pass.setPipeline(op.p.pipe);
        pass.setBindGroup(0, dev.createBindGroup({ layout: op.p.bgl, entries }), [i * 256]);
        pass.dispatchWorkgroups(op.gx, op.gy);
      });
      pass.end();
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
      pbuf.destroy();
    }
  }
}

// helpers to build params with explicit float slots: use F(x) to mark floats
class F { constructor(v) { this.v = v; } }
Gpu.prototype._push = function (p, params, bindings, gx, gy) {
  const u = new Uint32Array(16); const f = new Float32Array(u.buffer);
  params.forEach((v, i) => { if (v instanceof F) f[i] = v.v; else u[i] = v >>> 0; });
  this.ops.push({ p, u, bindings, gx, gy });
};
Gpu.prototype.dispatch1D = function (name, params, bindings, n, per) {
  const groups = Math.ceil(n / per);
  this._push(this.kernel(name), params, bindings, Math.min(groups, WG1), Math.ceil(groups / WG1));
};

// ---- convenience ops (all record into the batch)
Gpu.prototype.norm = function (X, W, V, Y, R, D, mode, eps, o) {
  o = o || {};
  const groups = R;
  this._push(this.kernel('norm'), [R, D, mode, new F(eps), o.xoff || 0, o.yoff || 0, o.so || 0, o.ho || 0],
    [X, W || this.dummy, V || this.dummy, Y], Math.min(groups, WG1), Math.ceil(groups / WG1));
};
Gpu.prototype.axpy = function (A, B, V, n, D, o) {
  o = o || {};
  this.dispatch1D('axpy', [n, D, V ? 1 : 0, o.goff || 0, o.aoff || 0, o.boff || 0], [A, B, V || this.dummy], n, 256);
};
Gpu.prototype.glu = function (A, B, O, n, mode) { this.dispatch1D('glu', [n, mode], [A, B || this.dummy, O], n, 256); };
Gpu.prototype.copy = function (A, O, n, aoff, ooff) { this.dispatch1D('copy', [n, aoff || 0, ooff || 0], [A, O], n, 256); };
Gpu.prototype.rope = function (X, C, S, L, H, D, mode, xoff, toff) {
  this.dispatch1D('rope', [L, H, D, mode, xoff || 0, toff || 0], [X, C, S], L * H * (D / 2), 256);
};
Gpu.prototype.attn = function (Q, K, V, O, Lq, Lk, H, KV, D, scale, cap, o) {
  o = o || {};
  if (D > 512) throw new Error('attention head size above 512 is not supported');
  const g = Lq * H;
  this._push(this.kernel('attn'), [Lq, Lk, H, KV, D, new F(scale), new F(cap || 0), o.qoff || 0, o.koff || 0, o.voff || 0, o.ooff || 0],
    [Q, K, V, O], Math.min(g, WG1), Math.ceil(g / WG1));
};
Gpu.prototype.conv = function (X, W, Bi, Y, C, O, H, Wd, ks) {
  this._push(this.kernel('conv'), [C, O, H, Wd, ks], [X, W, Bi, Y], Math.ceil(H * Wd / 64), O);
};
Gpu.prototype.groupnorm = function (X, W, Bi, Y, C, HW, G, act, eps) {
  this._push(this.kernel('gn'), [C, HW, G, act ? 1 : 0, new F(eps)], [X, W, Bi, Y], G, 1);
};
Gpu.prototype.up2 = function (X, Y, C, H, W) { this.dispatch1D('up', [C, H, W], [X, Y], C * H * W * 4, 256); };
Gpu.prototype.transpose = function (X, Y, R, Cc) { this.dispatch1D('tr', [R, Cc], [X, Y], R * Cc, 256); };

const api = { Gpu, F, WG1 };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.VinciGpu = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);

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

/* vinci_text.js - prompt cleaning (PRX pipeline's clean_text) and the Gemma BPE tokenizer, read from tokenizer.json. */
(function (root) {
'use strict';

// Python's \b, \w and \d are Unicode aware; JavaScript's are not, so they are spelled out.
const WC = '\\p{L}\\p{N}_';
const B = `(?:(?<=[${WC}])(?![${WC}])|(?<![${WC}])(?=[${WC}]))`;
const re = (s, f) => new RegExp(s, 'u' + (f || 'g'));

function unquotePlus(s) {
  try { return decodeURIComponent(s.replace(/\+/g, ' ').replace(/%(?![0-9a-fA-F]{2})/g, '%25')); } catch (e) { return s.replace(/\+/g, ' '); }
}
function htmlUnescape(s) {
  const named = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0' };
  return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (m, e) => {
    if (e[0] === '#') { const c = e[1] === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10); return c > 0 && c < 0x110000 ? String.fromCodePoint(c) : m; }
    return named[e] !== undefined ? named[e] : m;
  });
}
function fixText(s) {            // light stand-in for ftfy.fix_text: NFC, ligatures, full-width ASCII, control characters
  s = s.normalize('NFC');
  s = s.replace(/[\ufb00-\ufb06]/g, (c) => ({ '\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi', '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st' })[c]);
  s = s.replace(/[\uff01-\uff5e]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0));
  return s.replace(/[\u0000-\u0008\u000b\u000e-\u001f\u007f-\u009f\u200b\ufeff]/g, '');
}

const BAD_PUNCT = re('[#®•©™&@·º½¾¿¡§~\\)\\(\\]\\[\\}\\{\\|\\\\\\/\\*]{1,}');

function cleanText(text) {
  let t = String(text);
  t = unquotePlus(t).trim().toLowerCase();
  t = t.replace(/<person>/g, 'person');
  t = t.replace(re(`${B}((?:https?|www):(?:\\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\\-]+[.](?:com|co|ru|net|org|edu|gov|it)[${WC}/-]*${B}\\/?(?!@))`), '');
  t = t.replace(re(`@[${WC}]+${B}`), '');
  for (const [lo, hi] of [[0x31c0, 0x31ef], [0x31f0, 0x31ff], [0x3200, 0x32ff], [0x3300, 0x33ff], [0x3400, 0x4dbf], [0x4dc0, 0x4dff], [0x4e00, 0x9fff]]) {
    t = t.replace(re(`[\\u{${lo.toString(16)}}-\\u{${hi.toString(16)}}]+`), '');
  }
  t = t.replace(re('[\\u002D\\u058A\\u05BE\\u1400\\u1806\\u2010-\\u2015\\u2E17\\u2E1A\\u2E3A\\u2E3B\\u2E40\\u301C\\u3030\\u30A0\\uFE31\\uFE32\\uFE58\\uFE63\\uFF0D]+'), '-');
  t = t.replace(re('[`´«»\\u201c\\u201d¨]'), '"');
  t = t.replace(re("['\\u2018\\u2019]"), "'");
  t = t.replace(/&quot;?/g, '').replace(/&amp/g, '');
  t = t.replace(re('\\p{Nd}{1,3}\\.\\p{Nd}{1,3}\\.\\p{Nd}{1,3}\\.\\p{Nd}{1,3}'), ' ');
  t = t.replace(re('\\p{Nd}:\\p{Nd}\\p{Nd}\\s+$'), '');
  t = t.replace(/\\n/g, ' ');
  t = t.replace(re(`#\\p{Nd}{1,3}${B}`), '');
  t = t.replace(re(`#\\p{Nd}{5,}${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}{6,}${B}`), '');
  t = t.replace(re('[^\\s]+\\.(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)'), '');
  t = t.replace(/["']{2,}/g, '"');
  t = t.replace(/\.{2,}/g, ' ');
  t = t.replace(BAD_PUNCT, ' ');
  t = t.replace(re('\\s+\\.\\s+'), ' ');
  if ((t.match(/[-_]/g) || []).length > 3) t = t.replace(/[-_]/g, ' ');
  t = fixText(t);
  t = htmlUnescape(htmlUnescape(t)).trim();
  t = t.replace(re(`${B}[a-zA-Z]{1,3}\\p{Nd}{3,15}${B}`), '');
  t = t.replace(re(`${B}[a-zA-Z]+\\p{Nd}+[a-zA-Z]+${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}+[a-zA-Z]+\\p{Nd}+${B}`), '');
  t = t.replace(re('(worldwide\\s+)?(free\\s+)?shipping'), '');
  t = t.replace(re('(free\\s)?download(\\sfree)?'), '');
  t = t.replace(re(`${B}click${B}\\s(?:for|on)\\s[${WC}]+`), '');
  t = t.replace(re(`${B}(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)(\\simage[s]?)?`), '');
  t = t.replace(re(`${B}page\\s+\\p{Nd}+${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}*[a-zA-Z]+\\p{Nd}+[a-zA-Z]+\\p{Nd}+[a-zA-Z\\p{Nd}]*${B}`), ' ');
  t = t.replace(re(`${B}\\p{Nd}+\\.?\\p{Nd}*[x\\u0445\\u00d7]\\p{Nd}+\\.?\\p{Nd}*${B}`), '');
  t = t.replace(re(`${B}\\s+:\\s+`), ': ');
  t = t.replace(re(`(\\P{Nd}[,\\./])${B}`), '$1 ');
  t = t.replace(re('\\s+'), ' ');
  t = t.replace(re('^["\']([\\s\\S]+)["\']$'), '$1');
  t = t.replace(/^['_,\-:;]/, '');
  t = t.replace(/['_,\-:+]$/, '');
  t = t.replace(/^\.\S+$/, '');
  return t.trim();
}

// ---------------------------------------------------------------- tokenizer
class Tokenizer {
  constructor(json) {
    const m = json.model;
    if (m.type !== 'BPE') throw new Error('only BPE tokenizers are supported');
    this.vocab = new Map(Object.entries(m.vocab));
    this.rank = new Map();
    m.merges.forEach((x, i) => { this.rank.set(Array.isArray(x) ? x[0] + ' ' + x[1] : x, i); });
    this.byteFallback = !!m.byte_fallback; this.unk = m.unk_token; this.fuseUnk = !!m.fuse_unk;
    this.norm = json.normalizer; this.pre = json.pre_tokenizer;
    this.added = (json.added_tokens || []).filter((a) => !a.normalized).map((a) => a.content);
    this.addedIds = new Map((json.added_tokens || []).map((a) => [a.content, a.id]));
    const long = this.added.filter((a) => a.trim().length > 0).sort((a, b) => b.length - a.length);
    const ws = this.added.filter((a) => a.trim().length === 0).sort((a, b) => b.length - a.length);
    const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    this.addedRe = this.added.length ? new RegExp([...long, ...ws].map(esc).join('|'), 'g') : null;
    this.post = json.post_processor;
    this.bos = this.vocab.get('<bos>');
    this.cache = new Map();
  }

  normalize(s) {
    const apply = (n, s) => {
      if (!n) return s;
      if (n.type === 'Sequence') return n.normalizers.reduce((a, x) => apply(x, a), s);
      if (n.type === 'Replace') return s.split(n.pattern.String).join(n.content);
      if (n.type === 'Prepend') return n.prepend + s;
      if (n.type === 'NFC') return s.normalize('NFC');
      if (n.type === 'NFKC') return s.normalize('NFKC');
      return s;
    };
    return apply(this.norm, s);
  }

  bpe(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let syms = [];
    const enc = new TextEncoder();
    for (const ch of word) {
      if (this.vocab.has(ch)) syms.push(ch);
      else if (this.byteFallback) {
        for (const b of enc.encode(ch)) {
          const tok = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
          syms.push(this.vocab.has(tok) ? tok : this.unk);
        }
      } else syms.push(this.unk);
    }
    for (;;) {
      let best = -1, bi = -1;
      for (let i = 0; i + 1 < syms.length; i++) {
        const r = this.rank.get(syms[i] + ' ' + syms[i + 1]);
        if (r !== undefined && (best < 0 || r < best)) { best = r; bi = i; }
      }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    const ids = [];
    for (const s of syms) {
      const id = this.vocab.get(s);
      if (id === undefined) { if (!(this.fuseUnk && ids.length && ids[ids.length - 1] === this.vocab.get(this.unk))) ids.push(this.vocab.get(this.unk)); }
      else ids.push(id);
    }
    if (word.length < 64) this.cache.set(word, ids);
    return ids;
  }

  /** text -> ids exactly like the HF tokenizer (without <bos>) */
  encode(text) {
    const ids = [];
    const chunks = [];
    if (this.addedRe) {
      let last = 0, m; this.addedRe.lastIndex = 0;
      while ((m = this.addedRe.exec(text))) { if (m.index > last) chunks.push([text.slice(last, m.index), false]); chunks.push([m[0], true]); last = m.index + m[0].length; }
      if (last < text.length) chunks.push([text.slice(last), false]);
    } else chunks.push([text, false]);
    for (const [c, isAdded] of chunks) {
      if (isAdded) ids.push(this.addedIds.get(c));
      else if (c) ids.push(...this.bpe(this.normalize(c)));
    }
    return ids;
  }

  /** what PRXPipeline feeds the text encoder: <bos> + cleaned prompt, at most 256 tokens */
  promptIds(prompt) { return [this.bos].concat(this.encode(cleanText(prompt))).slice(0, 256); }
}

const api = { cleanText, Tokenizer };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.VinciText = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);

/* vinci.js - the full text-to-image pipeline: prompt -> tokens -> text encoder -> 28 flow-matching steps -> VAE -> pixels. */
(function (root) {
'use strict';
const isNode = typeof require !== 'undefined' && typeof module !== 'undefined';
const GpuMod = isNode ? require('./vinci_gpu.js') : root.VinciGpu;
const MM = isNode ? require('./vinci_model.js') : root.VinciModel;
const TT = isNode ? require('./vinci_text.js') : root.VinciText;

class VinciPipeline {
  /** opts: {gpu, source (a byte source) | url, onProgress(stage, fraction)} */
  static async open(opts) {
    const gpu = opts.gpu || await GpuMod.Gpu.create(opts.gpuNamespace);
    let src = opts.source;
    if (!src) src = await new MM.UrlSource(opts.url, { onBytes: opts.onBytes }).open();
    const model = await MM.Vinci.open(gpu, src, opts.onProgress);
    const p = new VinciPipeline(gpu, model);
    p.progress = opts.onProgress || (() => {});
    return p;
  }
  constructor(gpu, model) { this.gpu = gpu; this.model = model; this.tok = null; this.progress = () => {}; }

  async tokenizer() {
    if (!this.tok) this.tok = new TT.Tokenizer(JSON.parse(new TextDecoder().decode(await this.model.zip.read('tokenizer.json'))));
    return this.tok;
  }

  /** Returns {rgb: Float32Array [3,H,W] in about [-1,1], width, height}. Give prompt text, or ids/negIds for tests. */
  async generate(o) {
    const m = this.model, man = m.man;
    const steps = o.steps || man.default.steps, cfg = o.cfg === undefined ? man.default.cfg : o.cfg;
    const width = o.width || o.size || 512, height = o.height || o.size || 512;
    const f = man.vae.scale, Cc = man.dit.channels;
    if (width % (f * 2) || height % (f * 2)) throw new Error(`width and height must be multiples of ${f * 2}`);
    const h = height / f, w = width / f;
    const useCfg = cfg > 1;
    let ids = o.ids, nids = o.negIds;
    if (!ids) {
      const tok = await this.tokenizer();
      ids = tok.promptIds(o.prompt || ''); nids = tok.promptIds(o.negative || '');
    }
    const prog = (s, x) => { this.progress(s, x); if (o.onProgress) o.onProgress(s, x); };
    m.progress = prog;
    const ctx = await m.encode(useCfg ? [ids, nids] : [ids]);
    await m.loadDit();
    const brs = [await m.prepareBranch(ctx[0], ids.length)];
    if (useCfg) brs.push(await m.prepareBranch(ctx[1], nids.length));
    let x = o.init ? Float32Array.from(o.init) : MM.randn(Cc * h * w, o.seed === undefined ? 1 : o.seed);
    const sg = MM.sigmasFor(steps, man.scheduler.shift, man.scheduler.train_steps);
    for (let i = 0; i < steps; i++) {
      if (o.cancel && o.cancel()) { brs.forEach((b) => m.freeBranch(b)); m.freeDit(); throw new Error('cancelled'); }
      const vc = await m.velocity(x, h, w, sg[i], brs[0]);
      let v = vc;
      if (useCfg) {
        const vu = await m.velocity(x, h, w, sg[i], brs[1]);
        v = new Float32Array(vc.length);
        for (let k = 0; k < v.length; k++) v[k] = vu[k] + cfg * (vc[k] - vu[k]);
      }
      const dt = sg[i + 1] - sg[i];
      for (let k = 0; k < x.length; k++) x[k] += dt * v[k];
      prog('Sampling', (i + 1) / steps);
    }
    brs.forEach((b) => m.freeBranch(b)); m.freeDit();
    const z = new Float32Array(x.length);
    for (let k = 0; k < z.length; k++) z[k] = x[k] / man.vae.scaling + man.vae.shift;
    await m.loadVae();
    const dec = await m.decode(z, h, w);
    m.freeVae();
    return { rgb: dec.img, width: dec.W, height: dec.H };
  }

  static toRGBA(rgb, width, height) {
    const out = new Uint8ClampedArray(width * height * 4), n = width * height;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.max(0, Math.min(255, Math.round((rgb[c * n + i] + 1) * 127.5)));
      out[i * 4 + 3] = 255;
    }
    return out;
  }
}

const api = { VinciPipeline };
if (isNode) module.exports = api; else root.Vinci = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);

/* Vinci - local text-to-image for TurboWarp (WebGPU). Unsandboxed extension.
 * tools/build.py bundles engine/*.js in front of this file. */
(function (Scratch) {
  'use strict';
  if (!Scratch.extensions.unsandboxed) throw new Error('Vinci must be loaded unsandboxed');
  const vm = Scratch.vm, runtime = vm.runtime;
  const DEFAULT_URL = 'https://huggingface.co/bentolamb/qwenkit/resolve/main/weights_vinci.zip';

  let url = DEFAULT_URL, pipe = null, gpu = null;
  let status = 'not loaded', stage = '', pct = 0, busy = false, cancelFlag = false, downloaded = 0;
  let last = null;           // {rgb, width, height}
  let canvas = null;         // offscreen canvas holding the last image
  let overlay = null;

  const setStatus = (s) => { status = s; };
  const onProgress = (s, x) => { stage = s; pct = Math.round(100 * Math.max(0, Math.min(1, x || 0))); setStatus(`${s} ${pct}%`); };

  function webgpuInfo() {
    if (typeof navigator === 'undefined' || !navigator.gpu) return 'WebGPU not available';
    return 'WebGPU available';
  }

  async function ensure() {
    if (pipe) return pipe;
    gpu = await Vinci_Gpu().Gpu.create(null, { onLost: (i) => { setStatus('GPU lost: ' + i.message); pipe = null; } });
    const src = await new (Vinci_Model().UrlSource)(url, { onBytes: (b) => { downloaded = b; } }).open();
    pipe = await Vinci_Pipe().VinciPipeline.open({ gpu, source: src, onProgress });
    return pipe;
  }
  const Vinci_Gpu = () => globalThis.VinciGpu, Vinci_Model = () => globalThis.VinciModel, Vinci_Pipe = () => globalThis.Vinci;

  function drawOverlay() {
    const stageCanvas = runtime.renderer && runtime.renderer.canvas;
    if (!stageCanvas || !canvas) return;
    if (!overlay) {
      overlay = document.createElement('canvas');
      overlay.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;object-fit:contain;pointer-events:none;background:#fff;z-index:5';
    }
    overlay.width = canvas.width; overlay.height = canvas.height;
    overlay.getContext('2d').drawImage(canvas, 0, 0);
    const parent = stageCanvas.parentElement;
    if (parent && overlay.parentElement !== parent) { if (getComputedStyle(parent).position === 'static') parent.style.position = 'relative'; parent.appendChild(overlay); }
  }

  class VinciExtension {
    getInfo() {
      return {
        id: 'vinci', name: 'Vinci', color1: '#8250df', color2: '#6639ba',
        blocks: [
          { opcode: 'load', blockType: Scratch.BlockType.COMMAND, text: 'load Vinci weights from [URL]', arguments: { URL: { type: Scratch.ArgumentType.STRING, defaultValue: DEFAULT_URL } } },
          { opcode: 'generate', blockType: Scratch.BlockType.COMMAND, text: 'generate image [PROMPT] avoid [NEG] size [SIZE] steps [STEPS] guidance [CFG] seed [SEED]',
            arguments: {
              PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: 'a red fox in the snow, photo' },
              NEG: { type: Scratch.ArgumentType.STRING, defaultValue: '' },
              SIZE: { type: Scratch.ArgumentType.NUMBER, defaultValue: 512 },
              STEPS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 20 },
              CFG: { type: Scratch.ArgumentType.NUMBER, defaultValue: 4 },
              SEED: { type: Scratch.ArgumentType.NUMBER, defaultValue: 1 } } },
          { opcode: 'cancel', blockType: Scratch.BlockType.COMMAND, text: 'cancel generation' },
          '---',
          { opcode: 'show', blockType: Scratch.BlockType.COMMAND, text: 'show image over the stage' },
          { opcode: 'hide', blockType: Scratch.BlockType.COMMAND, text: 'hide image' },
          { opcode: 'toCostume', blockType: Scratch.BlockType.COMMAND, text: 'set this sprite\'s costume to the image' },
          { opcode: 'save', blockType: Scratch.BlockType.COMMAND, text: 'download image as PNG' },
          '---',
          { opcode: 'getStatus', blockType: Scratch.BlockType.REPORTER, text: 'vinci status' },
          { opcode: 'getStage', blockType: Scratch.BlockType.REPORTER, text: 'vinci stage' },
          { opcode: 'getProgress', blockType: Scratch.BlockType.REPORTER, text: 'vinci progress %' },
          { opcode: 'getMB', blockType: Scratch.BlockType.REPORTER, text: 'MB downloaded' },
          { opcode: 'getWidth', blockType: Scratch.BlockType.REPORTER, text: 'image width' },
          { opcode: 'getGpu', blockType: Scratch.BlockType.REPORTER, text: 'webgpu' },
          { opcode: 'isBusy', blockType: Scratch.BlockType.BOOLEAN, text: 'vinci busy?' },
          { opcode: 'hasImage', blockType: Scratch.BlockType.BOOLEAN, text: 'image ready?' },
        ],
      };
    }
    async load(a) {
      if (busy) return;
      busy = true;
      try { url = String(a.URL || DEFAULT_URL); pipe = null; setStatus('opening weights'); await ensure(); setStatus('ready'); stage = ''; pct = 0; }
      catch (e) { setStatus('error: ' + (e && e.message || e)); console.error(e); }
      busy = false;
    }
    async generate(a) {
      if (busy) return;
      busy = true; cancelFlag = false;
      try {
        const p = await ensure();
        let size = Math.round(Number(a.SIZE) / 32) * 32;
        size = Math.max(256, Math.min(1536, size || 512));
        const r = await p.generate({ prompt: String(a.PROMPT), negative: String(a.NEG), size, steps: Math.max(1, Math.round(Number(a.STEPS) || 20)),
          cfg: Number(a.CFG), seed: Math.round(Number(a.SEED) || 0), cancel: () => cancelFlag });
        last = r;
        canvas = canvas || document.createElement('canvas');
        canvas.width = r.width; canvas.height = r.height;
        const rgba = Vinci_Pipe().VinciPipeline.toRGBA(r.rgb, r.width, r.height);
        canvas.getContext('2d').putImageData(new ImageData(rgba, r.width, r.height), 0, 0);
        drawOverlay();
        setStatus('done'); stage = ''; pct = 100;
      } catch (e) {
        setStatus(e && e.message === 'cancelled' ? 'cancelled' : 'error: ' + (e && e.message || e)); console.error(e);
      }
      busy = false;
    }
    cancel() { cancelFlag = true; }
    show() { if (canvas) drawOverlay(); }
    hide() { if (overlay && overlay.parentElement) overlay.parentElement.removeChild(overlay); }
    async save() {
      if (!canvas) return;
      const blob = await new Promise((res) => canvas.toBlob(res, 'image/png'));
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'vinci.png'; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    }
    async toCostume(a, util) {
      if (!canvas) return;
      try {
        const blob = await new Promise((res) => canvas.toBlob(res, 'image/png'));
        const bytes = new Uint8Array(await blob.arrayBuffer());
        const st = runtime.storage;
        const asset = st.createAsset(st.AssetType.ImageBitmap, st.DataFormat.PNG, bytes, null, true);
        await vm.addCostume(asset.assetId + '.png', { name: 'Vinci image', dataFormat: 'png', asset, md5: asset.assetId + '.png', assetId: asset.assetId,
          rotationCenterX: canvas.width / 2, rotationCenterY: canvas.height / 2, bitmapResolution: 1 }, util.target.id);
        util.target.setCostume(util.target.getCostumes().length - 1);
      } catch (e) { setStatus('costume error: ' + (e && e.message || e)); }
    }
    getStatus() { return status; }
    getStage() { return stage; }
    getProgress() { return pct; }
    getMB() { return Math.round(downloaded / 1e6); }
    getWidth() { return last ? last.width : 0; }
    getGpu() { return webgpuInfo(); }
    isBusy() { return busy; }
    hasImage() { return !!last; }
  }
  Scratch.extensions.register(new VinciExtension());
})(Scratch);

})(undefined, undefined, undefined);
