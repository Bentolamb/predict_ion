// Drives the bundled extension (vinci_extension.js) like TurboWarp would, on the tiny model served over HTTP with Range requests.
//   python tools/build.py   (bundle)     python vinci_scratch.py golden     node tests/test_extension.js
const fs = require('fs'), http = require('http'), path = require('path');
const { create, globals } = require('webgpu');
Object.assign(globalThis, globals);
const dawn = create([]);
Object.defineProperty(globalThis, 'navigator', { value: { gpu: dawn }, configurable: true });

const zipPath = path.join(__dirname, '../golden/weights_tiny_int8.zip');
const data = fs.readFileSync(zipPath);
const server = http.createServer((req, res) => {
  const m = /bytes=(\d+)-(\d+)?/.exec(req.headers.range || '');
  if (!m) { res.writeHead(200, { 'Content-Length': data.length }); return res.end(data); }
  const a = +m[1], b = Math.min(m[2] ? +m[2] : data.length - 1, data.length - 1);
  res.writeHead(206, { 'Content-Range': `bytes ${a}-${b}/${data.length}`, 'Content-Length': b - a + 1 });
  res.end(data.subarray(a, b + 1));
});

// minimal browser stand-ins
class ImageData { constructor(d, w, h) { this.data = d; this.width = w; this.height = h; } }
globalThis.ImageData = ImageData;
globalThis.document = { createElement: () => { const c = { width: 0, height: 0, style: {}, getContext: () => ({ putImageData: (id) => { c.img = id; }, drawImage: () => {} }), toBlob: (cb) => cb(new Blob([new Uint8Array(4)])) }; return c; } };

(async () => {
  await new Promise((r) => server.listen(0, r));
  const url = `http://127.0.0.1:${server.address().port}/weights.zip`;
  let ext;
  const Scratch = { extensions: { unsandboxed: true, register: (e) => { ext = e; } }, vm: { runtime: {} }, BlockType: { COMMAND: 'c', REPORTER: 'r', BOOLEAN: 'b' }, ArgumentType: { STRING: 's', NUMBER: 'n' } };
  new Function('Scratch', fs.readFileSync(path.join(__dirname, '../vinci_extension.js'), 'utf8'))(Scratch);
  console.log('webgpu:', ext.getGpu());
  await ext.load({ URL: url });
  console.log('status after load:', ext.getStatus());
  let polls = 0; const t = setInterval(() => { polls++; }, 50);
  await ext.generate({ PROMPT: 'a red fox in the snow', NEG: 'blurry', SIZE: 256, STEPS: 3, CFG: 3, SEED: 7 });
  clearInterval(t);
  console.log('status after generate:', ext.getStatus(), '| progress', ext.getProgress(), '| width', ext.getWidth(), '| image ready', ext.hasImage());
  const img = document.createElement('canvas');
  let ok = ext.getStatus() === 'done' && ext.getWidth() === 256 && ext.hasImage();
  console.log(ok ? 'PASS extension end-to-end' : 'FAIL extension end-to-end');
  server.close(); process.exit(ok ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });
