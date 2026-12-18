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
