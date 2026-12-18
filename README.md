# Vinci (test build)

Local text-to-image in TurboWarp, running on WebGPU. Model: **Photoroom PRX 1024 beta** (`Photoroom/prx-1024-t2i-beta`, Apache-2.0):
a 1.2B diffusion transformer + T5-Gemma text encoder (2.6B) + Flux VAE.

## Use
1. `pip install numpy tokenizers`
2. `python vinci_scratch.py download` then `python vinci_scratch.py export` (add `--weight int4` for a smaller file)
3. Upload `weights_vinci.zip` to the Hugging Face repo `bentolamb/qwenkit` as `weights_vinci.zip`
4. Open `Vinci.sb3` in TurboWarp (Chrome/Edge, WebGPU needed), click the green flag, type a prompt.

Weights are range-fetched from Hugging Face and cached in the browser (Cache Storage), so they download once.
The text encoder, transformer and decoder are loaded one after the other and freed, so peak GPU memory is about the transformer
(1.3 GB int8 / 0.7 GB int4) plus activations. Image size 512 is the default; 1024 needs a GPU that allows large buffers.

## Files
- `vinci_scratch.py` weights tool (download / export int8|int4 / check / generate / tiny / golden / mid); numpy reference model
- `engine/` WebGPU engine (`vinci_gpu.js` kernels, `vinci_model.js` networks + zip/HTTP loader, `vinci_text.js` prompt cleaning + tokenizer, `vinci.js` pipeline)
- `extension/vinci_ext.js` the TurboWarp extension; `tools/build.py` bundles everything into `vinci_extension.js` and builds `Vinci.sb3`
- `tests/` Node tests (`npm i webgpu`; on a machine without GPU use a software Vulkan)

## Verified so far
- numpy reference == diffusers / transformers classes on random weights (text encoder, transformer, VAE, scheduler sigmas, prompt cleaning)
- WebGPU engine == numpy reference at ~1e-6 (tiny model, int8 and int4) and ~3e-6 (real layer sizes, 1 layer each)
- extension runs end to end on the tiny model (HTTP range loading, tokenizer, sampling, image)

## Not verified
- the real 1.2B weights (not reachable from the build sandbox), real GPU speed and memory, the quality of int8/int4 output
- the Gemma tokenizer against the real `tokenizer.json` (checked against a same-structure toy tokenizer)
- inside the real TurboWarp UI (overlay, "set costume" block)
