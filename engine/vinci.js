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
