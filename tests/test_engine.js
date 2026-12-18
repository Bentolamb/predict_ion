// Runs the Vinci WebGPU engine on the tiny random model and compares with the numpy reference (golden/golden.json).
//   python vinci_scratch.py golden          (once)
//   npm i webgpu   (Dawn bindings; needs a Vulkan/Metal/D3D12 GPU or a software Vulkan such as SwiftShader/lavapipe)
//   node tests/test_engine.js
const path = require('path');
const { create, globals } = require('webgpu');
Object.assign(globalThis, globals);
const { Gpu } = require('../engine/vinci_gpu.js');
const M = require('../engine/vinci_model.js');

const rel = (a, b) => { let n = 0, d = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - b[i]) ** 2; d += b[i] ** 2; } return Math.sqrt(n / (d + 1e-12)); };
const maxd = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
let fails = 0;
const check = (name, a, b, tol) => { const r = rel(a, b); const ok = r < tol; if (!ok) fails++; console.log(`${ok ? 'PASS' : 'FAIL'} ${name}: rel err ${r.toExponential(2)} (max abs ${maxd(a, b).toExponential(2)})`); };

async function run(weight) {
  console.log('=== ' + weight);
  const gold = require(`../golden/golden_${weight}.json`);
  const src = await new M.FileSource(path.join(__dirname, `../golden/weights_${weight === 'mid' ? 'mid_int8' : 'tiny_' + weight}.zip`)).open();
  const v = await M.Vinci.open(gpu, src);
  const dit = v.man.dit, vae = v.man.vae;

  let t0 = Date.now();
  const [ctx] = await v.encode([gold.ids]);
  check('text encoder', ctx, gold.te, 2e-3);

  await v.loadDit();
  const br = await v.prepareBranch(Float32Array.from(gold.te), gold.ids.length);
  const vel = await v.velocity(Float32Array.from(gold.lat), 8, 8, gold.t, br);
  check('transformer', vel, gold.dit, 2e-3);

  v.freeBranch(br);
  await v.loadVae();
  const lat = Float32Array.from(gold.lat);
  const dec = await v.decode(lat, 8, 8);
  check('vae decoder', dec.img, gold.vae, 2e-3);
  v.freeVae();
  if (gold.final) {
  // full pipeline: 3 Euler steps from the same initial noise, no CFG, compared with the numpy sampler
  const { VinciPipeline } = require('../engine/vinci.js');
  const pipe = new VinciPipeline(gpu, v);
  const res = await pipe.generate({ ids: gold.ids, steps: 3, cfg: 1, size: 64, init: gold.init });
  check('full pipeline (3 steps)', res.rgb, gold.final, 5e-3);
  }
  console.log('ms', Date.now() - t0);
}

let gpu; const dawn = create([]);
(async () => {
  gpu = await Gpu.create(dawn);
  console.log('adapter limits', gpu.info());
  if (!process.argv.includes('--mid-only')) { await run('int8'); await run('int4'); }
  if (process.argv.includes('--mid') || process.argv.includes('--mid-only')) await run('mid');
  process.exit(fails ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(2); });
