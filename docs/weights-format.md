# Weights format

Each model is one zip on Hugging Face (`bentolamb/qwenkit`):

- `weights_kit.zip`: Kit, Qwen3-1.7B (d_model 2048, FFN 6144, 28 layers)
- `weights_patch.zip`: Patch, Qwen3-0.6B (d_model 1024, FFN 3072, 28 layers). The old name `weights.zip` is still accepted for Patch.

Kit falls back to Patch automatically if `weights_kit.zip` is missing. Switch models by typing `/model kit` or `/model patch` in the chat. Only one model is held in memory at a time.

Inside the zip: the usual text files (`norms.txt`, `scales.txt`, `rope_*.txt`, `row_of.txt`, `vocab_*.txt`, `prefix_*`, `suffix_*`, ...) plus `layer_NN.<ext>` and the embedding file, as before.

## Layer weight types

| ext | bits | notes |
|-----|------|-------|
| `.i8`  | 8  | one signed byte per weight |
| `.i16` | 16 | |
| `.i32` | 32 | |
| `.i5`  | 5  | packed, 62.5% of the size of `.i8`; values -16..15 |

All use one scale per output row (`scales.txt`), as before.

## `.i5` layout

Per row, blocks of 32 values (every width used by Qwen3 is a multiple of 32):

- 16 bytes of nibbles: byte j = (low 4 bits of value j) | (low 4 bits of value 16+j) << 4
- 4 bytes, little-endian uint32: bit k = the 5th (high) bit of value k

Values are stored as v+16 (0..31). 20 bytes per 32 values. `tools/pack_i5.py` packs and unpacks this layout with numpy (`pack_i5(q)` takes an int array of shape (rows, cols); packing the whole layer as one flat row gives identical bytes). Embeddings stay `.i8`/`.i16`.
