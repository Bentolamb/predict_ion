// Downloads weights.zip from Hugging Face and fills the weight lists (replaces the image decoder).
(function () {
  'use strict';
  const BASE = window.QWEN_BASE || 'https://huggingface.co/bentolamb/qwenkit/resolve/main/';
  const API = window.QWEN_API || 'https://huggingface.co/api/models/bentolamb/qwenkit/tree/main';
  const D = 1024, LAYERS = 28, KEEP = 32794, SPLIT = 32642;
  // [list, size per layer in layer_NN.i16, layers per list] in file order
  const PARTS = [['w_q', 2097152, 7], ['w_k', 1048576, 14], ['w_v', 1048576, 14],
    ['w_o', 2097152, 7], ['w_gate_up', 6291456, 5], ['w_down', 3145728, 7]];

  // Looks like a File to zipEntries, but fetches only the bytes asked for (and caches them).
  async function remoteFile() {
    const tree = await (await ok(fetch(API, {cache: 'no-store'}))).json();
    const info = tree.find(f => f.path === 'weights.zip');
    if (!info) throw new Error('weights.zip not found');
    const version = (info.lfs && info.lfs.oid) || info.oid || info.size;
    const cache = await (window.caches ? caches.open('qwenkit').catch(() => null) : null);
    const range = async (start, end) => {
      const key = BASE + 'weights.zip?v=' + version + '&r=' + start + '-' + end;
      const hit = cache && await cache.match(key);
      if (hit) return hit.arrayBuffer();
      const r = await ok(fetch(BASE + 'weights.zip', {headers: {Range: 'bytes=' + start + '-' + (end - 1)}}));
      if (r.status !== 206) throw new Error('server ignored the range request');
      const buf = await r.arrayBuffer();
      if (cache) await cache.put(key, new Response(buf)).catch(() => {});
      return buf;
    };
    return {
      name: 'weights.zip', size: info.size,
      slice: (start, end) => ({
        arrayBuffer: () => range(start, end),
        stream: () => new ReadableStream({
          async start(c) { c.enqueue(new Uint8Array(await range(start, end))); c.close(); }
        })
      })
    };
  }

  // One number per line, parsed straight from the bytes: the file is too big to split into strings.
  function floats(buffer, count) {
    const bytes = new Uint8Array(buffer), text = new TextDecoder(), out = new Float32Array(count);
    let n = 0, start = 0;
    for (let i = 0; i <= bytes.length; i++) {
      if (i < bytes.length && bytes[i] !== 10) continue;
      if (i > start) out[n++] = Number(text.decode(bytes.subarray(start, i)));
      start = i + 1;
    }
    if (n !== count) throw new Error('prefix_kv.txt: expected ' + count + ' numbers, got ' + n);
    return out;
  }

  async function ok(p) {
    const r = await p;
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r;
  }

  //@@ZIP_BEGIN
  // ---------------------------------------------------------------- .zip support
  // A selected .zip is read entry by entry (central directory + DecompressionStream), so only one unpacked file
  // is in memory at a time. Entries look like Files to the loader: name (no folder), size, arrayBuffer(), text().
  async function zipEntries(file) {
    const u8 = async (start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer());
    const tailLen = Math.min(file.size, 65557);
    const tail = await u8(file.size - tailLen, file.size);
    const dv = new DataView(tail.buffer);
    let e = -1;
    for (let i = tail.length - 22; i >= 0; i--) {
      if (dv.getUint32(i, true) === 0x06054b50) {
        e = i;
        break;
      }
    }
    if (e < 0) throw new Error(file.name + ' is not a zip file');
    let count = dv.getUint16(e + 10, true);
    let cdSize = dv.getUint32(e + 12, true);
    let cdOff = dv.getUint32(e + 16, true);
    if (count === 0xffff || cdSize === 0xffffffff || cdOff === 0xffffffff) {
      const l = e - 20;
      if (l < 0 || dv.getUint32(l, true) !== 0x07064b50) throw new Error(file.name + ': broken zip64 record');
      const z64 = Number(dv.getBigUint64(l + 8, true));
      const r = new DataView((await u8(z64, z64 + 56)).buffer);
      if (r.getUint32(0, true) !== 0x06064b50) throw new Error(file.name + ': broken zip64 record');
      count = Number(r.getBigUint64(32, true));
      cdSize = Number(r.getBigUint64(40, true));
      cdOff = Number(r.getBigUint64(48, true));
    }
    const cd = await u8(cdOff, cdOff + cdSize);
    const c = new DataView(cd.buffer);
    const dec = new TextDecoder();
    const out = [];
    let p = 0;
    for (let n = 0; n < count; n++) {
      if (c.getUint32(p, true) !== 0x02014b50) throw new Error(file.name + ': broken central directory');
      const method = c.getUint16(p + 10, true);
      let comp = c.getUint32(p + 20, true);
      let size = c.getUint32(p + 24, true);
      const nameLen = c.getUint16(p + 28, true);
      const extraLen = c.getUint16(p + 30, true);
      const commentLen = c.getUint16(p + 32, true);
      let local = c.getUint32(p + 42, true);
      const full = dec.decode(cd.subarray(p + 46, p + 46 + nameLen));
      let x = p + 46 + nameLen;
      const xEnd = x + extraLen;
      while (x + 4 <= xEnd) {
        const id = c.getUint16(x, true);
        const len = c.getUint16(x + 2, true);
        if (id === 1) {
          let q = x + 4;
          if (size === 0xffffffff) { size = Number(c.getBigUint64(q, true)); q += 8; }
          if (comp === 0xffffffff) { comp = Number(c.getBigUint64(q, true)); q += 8; }
          if (local === 0xffffffff) { local = Number(c.getBigUint64(q, true)); }
        }
        x += 4 + len;
      }
      p = xEnd + commentLen;
      const base = full.split('/').pop();
      if (!base || full.endsWith('/') || full.startsWith('__MACOSX/') || base.startsWith('._')) continue;
      if (method !== 0 && method !== 8) throw new Error(full + ': unsupported compression (use normal zip / deflate)');
      out.push({zip: file, name: base, size, comp, method, local});
    }
    return out.map(en => {
      const data = async () => {
        const h = new DataView((await u8(en.local, en.local + 30)).buffer);
        if (h.getUint32(0, true) !== 0x04034b50) throw new Error(en.name + ': broken zip entry');
        const start = en.local + 30 + h.getUint16(26, true) + h.getUint16(28, true);
        const blob = en.zip.slice(start, start + en.comp);
        if (en.method === 0) return blob.arrayBuffer();
        return new Response(blob.stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer();
      };
      return {
        name: en.name, size: en.size, arrayBuffer: data,
        text: async () => new TextDecoder().decode(await data())
      };
    });
  }

  window.startQwenLoader = function (vm) {
    const find = (name, type) => {
      for (const t of vm.runtime.targets) {
        for (const v of Object.values(t.variables)) if (v.type === type && v.name === name) return v;
      }
      throw new Error('missing in project: ' + name);
    };
    const setVar = (name, value) => { find(name, '').value = value; };
    const setList = (name, value) => {
      const l = find(name, 'list');
      l.value = value;
      l._monitorUpToDate = false;
    };

    async function load() {
      const status = (text, pct) => {
        setVar('load_status', 'Loading the model: ' + text);
        if (pct !== undefined) setVar('load_pct', Math.floor(pct));
      };
      status('reading weights.zip...', 0);
      const by = {};
      for (const e of await zipEntries(await remoteFile())) by[e.name] = e;
      const get = name => {
        if (!by[name]) throw new Error(name + ' is not in weights.zip');
        return by[name];
      };
      const numbers = async (name, count) => {
        const out = (await get(name).text()).split('\n').filter(s => s.trim() !== '').map(Number);
        if (count && out.length !== count) throw new Error(name + ': expected ' + count + ' numbers, got ' + out.length);
        return out;
      };
      const layerName = i => 'layer_' + String(i).padStart(2, '0') + '.i16';
      const names = Array.from({length: LAYERS}, (_, i) => layerName(i)).concat('embed.i16');
      const total = names.reduce((a, n) => a + get(n).comp, 0);
      let done = 0;
      const bytes = async name => {
        status(name, 98 * done / total);
        const buf = await get(name).arrayBuffer();
        done += get(name).comp;
        return new Int16Array(buf);
      };

      const chunks = PARTS.map(([, size, per]) =>
        Array.from({length: Math.ceil(LAYERS / per)}, (_, c) => new Int16Array(size * Math.min(per, LAYERS - c * per))));
      for (let i = 0; i < LAYERS; i++) {
        const layer = await bytes(layerName(i));
        if (layer.length !== 15728640) throw new Error(layerName(i) + ': wrong size');
        let at = 0;
        PARTS.forEach(([, size, per], p) => {
          chunks[p][Math.floor(i / per)].set(layer.subarray(at, at + size), (i % per) * size);
          at += size;
        });
      }

      // The project keeps 32,794 of the 151,669 rows: token ids 0-32767 plus 26 special tokens.
      const rowOf = await numbers('row_of.txt', 151669);
      const allScales = await numbers('escales.txt', 151669);
      const all = await bytes('embed.i16');
      if (all.length !== 151669 * D) throw new Error('embed.i16: wrong size');
      const embed = new Int16Array(SPLIT * D), embed2 = new Int16Array((KEEP - SPLIT) * D), escales = [];
      for (let r = 0; r < KEEP; r++) {
        const row = rowOf[r < 32768 ? r : 151643 + r - 32768];
        const source = all.subarray(row * D, (row + 1) * D);
        if (r < SPLIT) embed.set(source, r * D);
        else embed2.set(source, (r - SPLIT) * D);
        escales.push(allScales[row]);
      }

      status('scales...', 99);
      const scales = await numbers('scales.txt', LAYERS * 12288);
      const norms = await numbers('norms.txt', LAYERS * 2304);
      const finalNorm = await numbers('final_norm.txt', D);

      status('prompt and stop lists...', 99);
      const idLists = {};
      for (const n of ['eos_ids', 'force_ids', 'turn_ids', 'suffix_ids', 'suffix_think_ids',
        'suffix_nothink_ids', 'prefix_ids']) idLists[n] = await numbers(n + '.txt');
      // 28 layers x (K + V) x 1024 numbers per prompt token
      const prefixKv = floats(await get('prefix_kv.txt').arrayBuffer(), idLists.prefix_ids.length * LAYERS * 2 * D);

      for (const [name, value] of Object.entries(idLists)) setList(name, value);
      setList('prefix_kv', prefixKv);
      PARTS.forEach(([name], p) => chunks[p].forEach((a, c) => setList(c ? name + '_' + (c + 1) : name, a)));
      setList('embed', embed);
      setList('embed_2', embed2);
      setList('escales', escales);
      setList('scales', scales);
      setList('final_norm', finalNorm);
      setList('norms', norms);
      setVar('js_loaded', 1);
    }

    let running = false;
    vm.runtime.on('PROJECT_START', () => {
      if (running || find('js_loaded', '').value === 1) return;
      running = true;
      load().catch(e => {
        console.error(e);
        running = false;
        setVar('load_status', 'error: ' + e.message);
        setVar('load_banner', '');
        setVar('kit_ready', -1);
        vm.runtime.startHats('event_whenbroadcastreceived', {BROADCAST_OPTION: 'kit unavailable'});
      });
    });
  };
})();
