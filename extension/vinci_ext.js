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
