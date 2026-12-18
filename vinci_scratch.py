#!/usr/bin/env python3
"""
vinci_scratch.py  -  Vinci (text -> image) weights tool, the counterpart of qwen3_scratch.py.

Model: Photoroom PRX 1024 beta (Photoroom/prx-1024-t2i-beta, Apache-2.0), about 1.3B parameters of diffusion
transformer + a T5-Gemma text encoder (2.6B, only the encoder) + the Flux VAE.

    python vinci_scratch.py download                 get the model files from Hugging Face (resumable, ~5.8 GB)
    python vinci_scratch.py export                   quantize -> weights_vinci/ + weights_vinci.zip
    python vinci_scratch.py export --weight int4     smaller (about 2.6 GB instead of 4.3 GB)
    python vinci_scratch.py check                    export, reload and compare with the float model (needs the download)
    python vinci_scratch.py generate "a red fox"     reference image with numpy (SLOW, CPU; for checking, not for use)
    python vinci_scratch.py tiny                     random tiny model: self test of everything below, no download
    python vinci_scratch.py golden                   tiny model + test vectors (golden/) for the browser engine's tests

Only numpy is needed (`pip install numpy`). `generate` also uses `tokenizers`, and `tiny`/`golden` need nothing else.
Upload weights_vinci.zip to the Hugging Face repo bentolamb/qwenkit as weights_vinci.zip.

Weight file (weights_vinci.zip, stored without compression so the browser can range-fetch single tensors):
    manifest.json      configs, schedule, tensor table
    tokenizer.json     the Gemma tokenizer
    <name>             raw tensor bytes (see below)        <name>.s   float16 scales, when the tensor is quantized
Tensor types in the manifest ("t"):
    q8   int8,  shape [N, K], one float16 scale per 64 values along K      w = q * s
    q4   uint8 nibbles, two per byte (low nibble = even index), [N, K/2],   w = (nibble - 8) * s
    f16  float16 little endian      f32  float32 little endian
Linear weights follow torch's [out, in] layout, so row n is output unit n.  Convolution weights are [O, I, 3, 3].
"""
import html
import io
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np

REPO = "Photoroom/prx-1024-t2i-beta"
MODEL_DIR = "prx-1024-t2i-beta"
OUT_NAME = "weights_vinci"
HF_TOKEN = ""            # optional: paste a Hugging Face token here (the model is public, normally not needed)
FILES = [
    "model_index.json", "LICENSE", "NOTICE",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
    "text_encoder/config.json", "text_encoder/model.safetensors",     # the single bf16 file (5.2 GB); the shards are fp32
    "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
]
GROUP = 64
MINQ = 65536             # smaller matrices stay float (tiny test lowers this)
MAX_TEXT = 256           # tokenizer model_max_length

# ======================================================================
# download
# ======================================================================
def get_token():
    if HF_TOKEN.strip():
        return HF_TOKEN.strip()
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for p in ("~/.cache/huggingface/token", "~/.huggingface/token"):
        p = os.path.expanduser(p)
        if os.path.exists(p):
            return open(p).read().strip()
    return ""


def fetch(name, dest, token):
    """Resumable download: an interrupted transfer continues from the .part file."""
    url = f"https://huggingface.co/{REPO}/resolve/main/{urllib.parse.quote(name)}"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    fails = 0
    while True:
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:
                break
            sys.exit(f"\nHugging Face refused {name} ({e.code}).")
        except OSError as e:
            fails += 1
            if fails > 30:
                sys.exit(f"\nCould not reach Hugging Face ({e}). Run `download` again.")
            print(f"    connection problem ({e}); retrying in 5 s")
            time.sleep(5)
            continue
        if have and r.status != 206:
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        got, last = have, time.time()
        try:
            with open(tmp, "ab" if have else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if total and time.time() - last > 5:
                        print(f"    {got / 1e6:.0f}/{total / 1e6:.0f} MB")
                        last = time.time()
        except OSError as e:
            print(f"    interrupted at {got / 1e6:.0f} MB ({e}); resuming")
        if total and got < total:
            fails += 1
            if fails > 30:
                sys.exit(f"\nDownload of {name} stopped early. Run `download` again.")
            time.sleep(3)
            continue
        break
    os.replace(tmp, dest)


def safetensors_ok(path):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        return size == 8 + n + end
    except Exception:
        return False


def download():
    token = get_token()
    for name in FILES:
        dest = os.path.join(MODEL_DIR, name)
        if os.path.exists(dest) and name.endswith(".safetensors") and not safetensors_ok(dest):
            print(f"  {name} is incomplete -> downloading it again")
            os.remove(dest)
        if not os.path.exists(dest):
            print(f"  {name}")
            fetch(name, dest, token)
    print(f"Done -> {MODEL_DIR}/")


# ======================================================================
# safetensors (no torch)
# ======================================================================
class Safetensors:
    """name -> float32 array, converted only when asked for."""

    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}
        self.raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)

    def keys(self):
        return self.header.keys()

    def __contains__(self, k):
        return k in self.header

    def shape(self, k):
        return self.header[k]["shape"]

    def __getitem__(self, k):
        info = self.header[k]
        a, b = info["data_offsets"]
        buf = np.array(self.raw[a:b])
        dt = info["dtype"]
        if dt == "BF16":
            arr = (buf.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            arr = buf.view("<f2").astype(np.float32)
        elif dt == "F32":
            arr = buf.view("<f4")
        else:
            raise ValueError(f"unsupported dtype {dt} for {k}")
        return arr.reshape(info["shape"]).astype(np.float32)


def write_safetensors(path, tensors):
    header, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, dtype="<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


# ======================================================================
# numpy reference model (the math the browser engine has to reproduce)
# ======================================================================
def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def layernorm(x, eps=1e-6):                     # no affine
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps)


def rms(x, w=None, eps=1e-6, plus_one=False):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    if w is not None:
        y = y * ((1.0 + w) if plus_one else w)
    return y


def lin(x, W, b=None):
    y = x @ W.T
    return y if b is None else y + b


def rope_half(x, pos, theta):
    """T5Gemma / Llama style rotate_half. x [L, H, D]"""
    D = x.shape[-1]
    inv = 1.0 / theta ** (np.arange(0, D, 2) / D)
    ang = pos[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]
    h = D // 2
    rot = np.concatenate([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


# ---------------- text encoder (T5GemmaEncoder) ----------------
def te_forward(T, cfg, ids):
    """ids [L] (real tokens only, no padding) -> [L, hidden]  (= last_hidden_state, final norm applied)"""
    D, H, KV, hd = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    L = len(ids)
    x = T["embed_tokens.weight"][ids] * math.sqrt(D)
    pos = np.arange(L, dtype=np.float64)
    scale = cfg["query_pre_attn_scalar"] ** -0.5
    cap = cfg["softcap"]
    for l in range(cfg["layers"]):
        g = lambda k: T[f"layers.{l}.{k}"]
        h = rms(x, g("pre_self_attn_layernorm.weight"), cfg["eps"], True)
        q = lin(h, g("self_attn.q_proj.weight")).reshape(L, H, hd)
        k = lin(h, g("self_attn.k_proj.weight")).reshape(L, KV, hd)
        v = lin(h, g("self_attn.v_proj.weight")).reshape(L, KV, hd)
        q, k = rope_half(q, pos, cfg["theta"]), rope_half(k, pos, cfg["theta"])
        rep = H // KV
        out = np.zeros((L, H, hd), np.float32)
        for hh in range(H):
            s = (q[:, hh] @ k[:, hh // rep].T) * scale
            s = np.tanh(s / cap) * cap
            out[:, hh] = softmax(s) @ v[:, hh // rep]
        a = lin(out.reshape(L, H * hd), g("self_attn.o_proj.weight"))
        x = x + rms(a, g("post_self_attn_layernorm.weight"), cfg["eps"], True)
        h = rms(x, g("pre_feedforward_layernorm.weight"), cfg["eps"], True)
        m = lin(gelu_tanh(lin(h, g("mlp.gate_proj.weight"))) * lin(h, g("mlp.up_proj.weight")), g("mlp.down_proj.weight"))
        x = x + rms(m, g("post_feedforward_layernorm.weight"), cfg["eps"], True)
    return rms(x, T["norm.weight"], cfg["eps"], True).astype(np.float32)


# ---------------- diffusion transformer (PRXTransformer2DModel) ----------------
def timestep_embedding(t, dim, factor, max_period):
    half = dim // 2
    freqs = np.exp(-math.log(max_period) * np.arange(half) / half)
    a = t * factor * freqs
    return np.concatenate([np.cos(a), np.sin(a)]).astype(np.float32)          # cos first


def prx_rope(gh, gw, axes, theta):
    """per-token rotation: list of (cos, sin) with shape [L, axes_sum/2]; ids are (row, col)"""
    ys, xs = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    ids = [ys.reshape(-1), xs.reshape(-1)]
    cs, sn = [], []
    for i, d in enumerate(axes):
        om = 1.0 / theta ** (np.arange(0, d, 2) / d)
        a = ids[i][:, None] * om[None, :]
        cs.append(np.cos(a))
        sn.append(np.sin(a))
    return np.concatenate(cs, -1), np.concatenate(sn, -1)


def apply_rope_pairs(x, cos, sin):
    """x [L, H, D]; adjacent pairs (x[2i], x[2i+1]) rotated: (c*a - s*b, s*a + c*b)"""
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = c * a - s * b
    out[..., 1::2] = s * a + c * b
    return out


def dit_forward(T, cfg, lat, t, txt, txt_len=None):
    """lat [C, H, W] latent, t in [0,1], txt [L, context_in_dim] -> velocity [C, H, W]"""
    C, Hh, Ww = lat.shape
    p, hid, nh = cfg["patch"], cfg["hidden"], cfg["heads"]
    hd = hid // nh
    gh, gw = Hh // p, Ww // p
    seq = lat.reshape(C, gh, p, gw, p).transpose(1, 3, 0, 2, 4).reshape(gh * gw, C * p * p)
    img = lin(seq, T["img_in.weight"], T["img_in.bias"])
    tx = lin(txt, T["txt_in.weight"], T["txt_in.bias"])
    te = timestep_embedding(t, 256, cfg["time_factor"], cfg["time_max_period"])
    vec = lin(silu(lin(te, T["time_in.in_layer.weight"], T["time_in.in_layer.bias"])),
              T["time_in.out_layer.weight"], T["time_in.out_layer.bias"])
    cos, sin = prx_rope(gh, gw, cfg["axes"], cfg["theta"])
    Lt = len(tx)
    for l in range(cfg["depth"]):
        g = lambda k: T[f"blocks.{l}.{k}"]
        m = lin(silu(vec), g("modulation.lin.weight"), g("modulation.lin.bias"))
        sh1, sc1, ga1, sh2, sc2, ga2 = np.split(m, 6)
        h = (1 + sc1) * layernorm(img) + sh1
        qkv = lin(h, g("attention.img_qkv_proj.weight")).reshape(-1, 3, nh, hd)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = rms(q, g("attention.norm_q.weight")), rms(k, g("attention.norm_k.weight"))
        q, k = apply_rope_pairs(q, cos, sin), apply_rope_pairs(k, cos, sin)
        tkv = lin(tx, g("attention.txt_kv_proj.weight")).reshape(Lt, 2, nh, hd)
        tk, tv = rms(tkv[:, 0], g("attention.norm_added_k.weight")), tkv[:, 1]
        K, V = np.concatenate([tk, k]), np.concatenate([tv, v])
        out = np.empty_like(q)
        for hh in range(nh):
            s = (q[:, hh] @ K[:, hh].T) * hd ** -0.5
            out[:, hh] = softmax(s) @ V[:, hh]
        img = img + ga1 * lin(out.reshape(-1, hid), g("attention.to_out.0.weight"))
        h = (1 + sc2) * layernorm(img) + sh2
        img = img + ga2 * lin(gelu_tanh(lin(h, g("gate_proj.weight"))) * lin(h, g("up_proj.weight")), g("down_proj.weight"))
    fm = lin(silu(vec), T["final_layer.adaLN_modulation.1.weight"], T["final_layer.adaLN_modulation.1.bias"])
    shf, scf = np.split(fm, 2)
    o = lin((1 + scf) * layernorm(img) + shf, T["final_layer.linear.weight"], T["final_layer.linear.bias"])
    return o.reshape(gh, gw, C, p, p).transpose(2, 0, 3, 1, 4).reshape(C, Hh, Ww).astype(np.float32)


# ---------------- VAE decoder (AutoencoderKL, Flux) ----------------
def conv3(x, W, b):
    """x [C,H,W], W [O,I,3,3], pad 1"""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))          # [C,H,W,3,3]
    return np.tensordot(W, win, axes=([1, 2, 3], [0, 3, 4])) + b[:, None, None]


def conv1(x, W, b):
    return np.tensordot(W[:, :, 0, 0], x, axes=([1], [0])) + b[:, None, None]


def groupnorm(x, w, b, groups, eps=1e-6):
    C, H, W = x.shape
    g = x.reshape(groups, -1)
    g = (g - g.mean(1, keepdims=True)) / np.sqrt(g.var(1, keepdims=True) + eps)
    return g.reshape(C, H, W) * w[:, None, None] + b[:, None, None]


def resnet(T, p, x, groups):
    h = conv3(silu(groupnorm(x, T[p + "norm1.weight"], T[p + "norm1.bias"], groups)), T[p + "conv1.weight"], T[p + "conv1.bias"])
    h = conv3(silu(groupnorm(h, T[p + "norm2.weight"], T[p + "norm2.bias"], groups)), T[p + "conv2.weight"], T[p + "conv2.bias"])
    if p + "conv_shortcut.weight" in T:
        x = conv1(x, T[p + "conv_shortcut.weight"], T[p + "conv_shortcut.bias"])
    return x + h


def vae_decode(T, cfg, z):
    """z [C,h,w] (already unscaled) -> RGB [3, 8h, 8w] in about [-1, 1]"""
    G = cfg["groups"]
    blocks = cfg["block_out"]
    x = conv3(z, T["decoder.conv_in.weight"], T["decoder.conv_in.bias"])
    x = resnet(T, "decoder.mid_block.resnets.0.", x, G)
    C, H, W = x.shape
    p = "decoder.mid_block.attentions.0."
    h = groupnorm(x, T[p + "group_norm.weight"], T[p + "group_norm.bias"], G).reshape(C, H * W).T
    q, k, v = (lin(h, T[p + n + ".weight"], T[p + n + ".bias"]) for n in ("to_q", "to_k", "to_v"))
    a = softmax((q @ k.T) * C ** -0.5) @ v
    a = lin(a, T[p + "to_out.0.weight"], T[p + "to_out.0.bias"])
    x = x + a.T.reshape(C, H, W)
    x = resnet(T, "decoder.mid_block.resnets.1.", x, G)
    for i in range(len(blocks)):
        for j in range(cfg["layers"] + 1):
            x = resnet(T, f"decoder.up_blocks.{i}.resnets.{j}.", x, G)
        if i != len(blocks) - 1:
            x = x.repeat(2, axis=1).repeat(2, axis=2)
            x = conv3(x, T[f"decoder.up_blocks.{i}.upsamplers.0.conv.weight"], T[f"decoder.up_blocks.{i}.upsamplers.0.conv.bias"])
    x = silu(groupnorm(x, T["decoder.conv_norm_out.weight"], T["decoder.conv_norm_out.bias"], G))
    return conv3(x, T["decoder.conv_out.weight"], T["decoder.conv_out.bias"]).astype(np.float32)


# ---------------- sampler ----------------
def sigmas_for(steps, shift=3.0, train_steps=1000):
    """FlowMatchEulerDiscreteScheduler.set_timesteps with a static shift. Returns steps+1 sigmas (last = 0)."""
    s = np.linspace(1, train_steps, train_steps, dtype=np.float32)[::-1] / train_steps
    s = shift * s / (1 + (shift - 1) * s)
    smax, smin = float(s[0]), float(s[-1])
    ts = np.linspace(smax * train_steps, smin * train_steps, steps, dtype=np.float32)
    sg = ts / train_steps
    sg = shift * sg / (1 + (shift - 1) * sg)
    return np.concatenate([sg, [0.0]]).astype(np.float32)


def randn(shape, seed):
    return np.random.RandomState(seed).standard_normal(shape).astype(np.float32)


def clean_text(text):
    """DeepFloyd-style prompt cleaning used by PRXPipeline.clean_text (ftfy step replaced by unescape only)."""
    t = urllib.parse.unquote_plus(str(text)).strip().lower()
    t = re.sub("<person>", "person", t)
    t = re.sub(r"\b((?:https?|www):(?:\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\-]+[.](?:com|co|ru|net|org|edu|gov|it)[\w/-]*\b\/?(?!@))", "", t)
    t = re.sub(r"@[\w\d]+\b", "", t)
    for lo, hi in ((0x31c0, 0x31ef), (0x31f0, 0x31ff), (0x3200, 0x32ff), (0x3300, 0x33ff), (0x3400, 0x4dbf), (0x4dc0, 0x4dff), (0x4e00, 0x9fff)):
        t = re.sub("[" + chr(lo) + "-" + chr(hi) + "]+", "", t)
    t = re.sub("[\u002D\u058A\u05BE\u1400\u1806\u2010-\u2015\u2E17\u2E1A\u2E3A\u2E3B\u2E40\u301C\u3030\u30A0\uFE31\uFE32\uFE58\uFE63\uFF0D]+", "-", t)
    t = re.sub("[`´«»\u201c\u201d¨]", '"', t)
    t = re.sub("['\u2018\u2019]", "'", t)
    t = re.sub(r"&quot;?", "", t)
    t = re.sub(r"&amp", "", t)
    t = re.sub(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", " ", t)
    t = re.sub(r"\d:\d\d\s+$", "", t)
    t = re.sub(r"\\n", " ", t)
    t = re.sub(r"#\d{1,3}\b", "", t)
    t = re.sub(r"#\d{5,}\b", "", t)
    t = re.sub(r"\b\d{6,}\b", "", t)
    t = re.sub(r"[\S]+\.(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)", "", t)
    t = re.sub(r"[\"\']{2,}", '"', t)
    t = re.sub(r"[\.]{2,}", " ", t)
    t = re.sub("[" + "#®•©™&@·º½¾¿¡§~" + r"\)\(\]\[\}\{\|\\\/\*" + "]{1,}", " ", t)
    t = re.sub(r"\s+\.\s+", " ", t)
    if len(re.findall(r"(?:\-|\_)", t)) > 3:
        t = re.sub(r"(?:\-|\_)", " ", t)
    t = html.unescape(html.unescape(t)).strip()
    t = re.sub(r"\b[a-zA-Z]{1,3}\d{3,15}\b", "", t)
    t = re.sub(r"\b[a-zA-Z]+\d+[a-zA-Z]+\b", "", t)
    t = re.sub(r"\b\d+[a-zA-Z]+\d+\b", "", t)
    t = re.sub(r"(worldwide\s+)?(free\s+)?shipping", "", t)
    t = re.sub(r"(free\s)?download(\sfree)?", "", t)
    t = re.sub(r"\bclick\b\s(?:for|on)\s\w+", "", t)
    t = re.sub(r"\b(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)(\simage[s]?)?", "", t)
    t = re.sub(r"\bpage\s+\d+\b", "", t)
    t = re.sub(r"\b\d*[a-zA-Z]+\d+[a-zA-Z]+\d+[a-zA-Z\d]*\b", " ", t)
    t = re.sub(r"\b\d+\.?\d*[x\u0445\u00d7]\d+\.?\d*\b", "", t)
    t = re.sub(r"\b\s+\:\s+", ": ", t)
    t = re.sub(r"(\D[,\./])\b", r"\1 ", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^[\"\']([\w\W]+)[\"\']$", r"\1", t)
    t = re.sub(r"^[\'\_,\-\:;]", "", t)
    t = re.sub(r"[\'\_,\-\:\-\+]$", "", t)
    t = re.sub(r"^\.\S+$", "", t)
    return t.strip()


def tok_ids(tok, prompt):
    """Token ids as PRXPipeline feeds them: <bos> + tokens of the cleaned prompt (tokenizer.json adds nothing itself;
    transformers' GemmaTokenizer prepends <bos>). Truncated to 256."""
    return ([tok.token_to_id("<bos>")] + tok.encode(clean_text(prompt)).ids)[:MAX_TEXT]


class Model:
    """Float model loaded either from the downloaded folder or from a tiny/exported dict of tensors."""

    def __init__(self, te, dit, vae, cfg, tok=None):
        self.te, self.dit, self.vae, self.cfg, self.tok = te, dit, vae, cfg, tok

    def encode(self, prompt):
        ids = tok_ids(self.tok, prompt) if self.tok else [2]
        ids = ids[:MAX_TEXT]
        return te_forward(self.te, self.cfg["te"], np.array(ids))

    def generate(self, prompt, steps=28, cfg_scale=4.0, size=512, seed=1, negative="", log=print):
        c = self.cfg
        f = c["vae"]["scale"]
        lat_h = lat_w = size // f
        ctx = self.encode(prompt)
        unc = self.encode(negative) if cfg_scale > 1 else None
        x = randn((c["dit"]["channels"], lat_h, lat_w), seed)
        sg = sigmas_for(steps, c["scheduler"]["shift"])
        for i in range(steps):
            t = float(sg[i])
            v = dit_forward(self.dit, c["dit"], x, t, ctx)
            if unc is not None:
                vu = dit_forward(self.dit, c["dit"], x, t, unc)
                v = vu + cfg_scale * (v - vu)
            x = x + (sg[i + 1] - sg[i]) * v
            log(f"  step {i + 1}/{steps}")
        z = x / c["vae"]["scaling"] + c["vae"]["shift"]
        return vae_decode(self.vae, c["vae"], z)


def to_png(chw, path):
    import zlib
    img = np.clip((chw.transpose(1, 2, 0) + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                           chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ======================================================================
# real model configuration (from the checkpoint's config.json files)
# ======================================================================
def load_cfg(d):
    j = lambda p: json.load(open(os.path.join(d, p)))
    te, dt, va, sc = j("text_encoder/config.json"), j("transformer/config.json"), j("vae/config.json"), j("scheduler/scheduler_config.json")
    return {
        "te": {"hidden": te["hidden_size"], "layers": te["num_hidden_layers"], "heads": te["num_attention_heads"],
               "kv_heads": te["num_key_value_heads"], "head_dim": te["head_dim"], "inter": te["intermediate_size"],
               "eps": te["rms_norm_eps"], "theta": te["rope_parameters"]["rope_theta"],
               "query_pre_attn_scalar": te["query_pre_attn_scalar"], "softcap": te["attn_logit_softcapping"],
               "vocab": te["vocab_size"], "window": te.get("sliding_window", 4096)},
        "dit": {"hidden": dt["hidden_size"], "heads": dt["num_heads"], "depth": dt["depth"], "axes": dt["axes_dim"],
                "theta": dt["theta"], "patch": dt["patch_size"], "channels": dt["in_channels"], "ctx": dt["context_in_dim"],
                "mlp": int(dt["hidden_size"] * dt["mlp_ratio"]), "time_factor": dt["time_factor"], "time_max_period": dt["time_max_period"]},
        "vae": {"block_out": va["block_out_channels"], "layers": va["layers_per_block"], "groups": va["norm_num_groups"],
                "latent": va["latent_channels"], "scaling": va["scaling_factor"], "shift": va["shift_factor"],
                "scale": 2 ** (len(va["block_out_channels"]) - 1)},
        "scheduler": {"shift": sc["shift"], "train_steps": sc["num_train_timesteps"]},
        "default": {"steps": 28, "cfg": 4.0, "size": 1024},
    }


def load_float(d):
    cfg = load_cfg(d)
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer", "tokenizer.json"))
    except Exception as e:
        print("note: `tokenizers` not available; prompts are not tokenized properly:", e)
    return Model(Safetensors(os.path.join(d, "text_encoder", "model.safetensors")),
                 Safetensors(os.path.join(d, "transformer", "diffusion_pytorch_model.safetensors")),
                 Safetensors(os.path.join(d, "vae", "diffusion_pytorch_model.safetensors")), cfg, tok)


# ======================================================================
# quantization / export
# ======================================================================
def quantize(W, bits):
    """W [N,K] float32 -> (packed bytes, float16 scales [N, K/G])"""
    N, K = W.shape
    assert K % GROUP == 0, (N, K)
    Wg = W.reshape(N, K // GROUP, GROUP)
    amax = np.abs(Wg).max(-1)
    qmax = 127 if bits == 8 else 7
    s = (amax / qmax).astype(np.float16)
    sf = np.where(s == 0, 1, s.astype(np.float32))
    q = np.rint(Wg / sf[..., None])
    if bits == 8:
        return np.clip(q, -127, 127).astype(np.int8).reshape(N, K), s
    u = (np.clip(q, -8, 7) + 8).astype(np.uint8).reshape(N, K)
    return (u[:, 0::2] | (u[:, 1::2] << 4)), s


def dequantize(buf, s, t, shape):
    N, K = shape
    sf = s.astype(np.float32).reshape(N, K // GROUP, 1)
    if t == "q8":
        q = buf.reshape(N, K // GROUP, GROUP).astype(np.float32)
    else:
        b = buf.reshape(N, K // 2)
        u = np.empty((N, K), np.uint8)
        u[:, 0::2], u[:, 1::2] = b & 15, b >> 4
        q = u.astype(np.float32).reshape(N, K // GROUP, GROUP) - 8
    return (q * sf).reshape(N, K)


def plan(name, shape, weight):
    """-> 'q8' | 'q4' | 'f16' | 'f32' for a tensor."""
    if len(shape) == 2 and shape[1] % GROUP == 0 and shape[0] * shape[1] >= MINQ:
        big_mid = any(x in name for x in ("modulation", "embed_tokens", "adaLN", "txt_in", "img_in", "final_layer", "time_in"))
        return "q4" if weight == "int4" and not big_mid else "q8"
    if len(shape) == 4:
        return "f16"
    return "f32"


def export_tensors(sources, weight, out_dir, zip_path, cfg, tok_path, log=print):
    os.makedirs(out_dir, exist_ok=True)
    table = {}
    z = zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True)
    def put(name, data):
        z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_STORED)
    for comp, src in sources.items():
        for k in sorted(src.keys()):
            W = src[k]
            t = plan(k, W.shape, weight)
            full = f"{comp}/{k}"
            if t in ("q8", "q4"):
                buf, s = quantize(W, 8 if t == "q8" else 4)
                put(full, buf.tobytes())
                put(full + ".s", s.astype("<f2").tobytes())
            elif t == "f16":
                put(full, W.astype("<f2").tobytes())
            else:
                put(full, W.astype("<f4").tobytes())
            table[full] = {"t": t, "shape": list(W.shape)}
        log(f"  {comp}: {sum(1 for x in table if x.startswith(comp + '/'))} tensors")
    man = dict(cfg)
    man.update({"format": "vinci-1", "model": REPO, "weight": weight, "group": GROUP, "tensors": table})
    put("manifest.json", json.dumps(man, separators=(",", ":")).encode())
    put("tokenizer.json", open(tok_path, "rb").read())
    z.close()
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    return man


class Exported(dict):
    """Reads an exported zip back as float32 tensors (what the browser engine does on the GPU)."""

    def __init__(self, zip_path, comp):
        super().__init__()
        self.z = zipfile.ZipFile(zip_path)
        self.man = json.loads(self.z.read("manifest.json"))
        self.comp = comp
        self.names = {k[len(comp) + 1:] for k in self.man["tensors"] if k.startswith(comp + "/")}

    def keys(self):
        return self.names

    def __contains__(self, k):
        return k in self.names

    def __getitem__(self, k):
        full = f"{self.comp}/{k}"
        info = self.man["tensors"][full]
        raw = self.z.read(full)
        t, shape = info["t"], info["shape"]
        if t in ("q8", "q4"):
            s = np.frombuffer(self.z.read(full + ".s"), "<f2")
            return dequantize(np.frombuffer(raw, np.int8 if t == "q8" else np.uint8), s, t, shape)
        return np.frombuffer(raw, "<f2" if t == "f16" else "<f4").astype(np.float32).reshape(shape)


def export(weight, name):
    d = MODEL_DIR
    if not os.path.exists(os.path.join(d, "text_encoder", "model.safetensors")):
        sys.exit(f"Model files not found in '{d}'. Download them first:\n  python vinci_scratch.py download")
    cfg = load_cfg(d)
    srcs = {"te": Safetensors(os.path.join(d, "text_encoder", "model.safetensors")),
            "dit": Safetensors(os.path.join(d, "transformer", "diffusion_pytorch_model.safetensors")),
            "vae": Safetensors(os.path.join(d, "vae", "diffusion_pytorch_model.safetensors"))}
    for need, comp in (("embed_tokens.weight", "te"), ("blocks.0.attention.img_qkv_proj.weight", "dit"), ("decoder.conv_in.weight", "vae")):
        if need not in srcs[comp]:
            sys.exit(f"Unexpected tensor names in the {comp} weights (missing {need}); is this the right model?")
    print(f"Exporting {weight} -> {name}.zip")
    man = export_tensors(srcs, weight, name, name + ".zip", cfg, os.path.join(d, "tokenizer", "tokenizer.json"))
    print(f"Done: {name}.zip  {os.path.getsize(name + '.zip') / 1e9:.2f} GB")
    print("Upload it to the Hugging Face repo bentolamb/qwenkit as weights_vinci.zip")


# ======================================================================
# tiny random model (self test, no download)
# ======================================================================
TINY = {
    "te": {"hidden": 32, "layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 16, "inter": 64, "eps": 1e-6, "theta": 10000.0,
           "query_pre_attn_scalar": 16, "softcap": 50.0, "vocab": 600, "window": 4096},
    "dit": {"hidden": 64, "heads": 4, "depth": 2, "axes": [8, 8], "theta": 10000, "patch": 2, "channels": 4, "ctx": 32,
            "mlp": 224, "time_factor": 1000.0, "time_max_period": 10000},
    "vae": {"block_out": [32, 32, 64, 64], "layers": 1, "groups": 8, "latent": 4, "scaling": 0.3611, "shift": 0.1159, "scale": 8},
    "scheduler": {"shift": 3.0, "train_steps": 1000},
    "default": {"steps": 4, "cfg": 3.0, "size": 64},
}


def tiny_weights(seed=7, c=None):
    r = np.random.RandomState(seed)
    n = lambda *s, sc=0.05: (r.standard_normal(s) * sc).astype(np.float32)
    c = c or TINY
    te, dit, vae = {}, {}, {}
    t = c["te"]
    D, H, KV, hd = t["hidden"], t["heads"], t["kv_heads"], t["head_dim"]
    te["embed_tokens.weight"] = n(t["vocab"], D, sc=0.5)
    te["norm.weight"] = n(D)
    for l in range(t["layers"]):
        p = f"layers.{l}."
        te[p + "self_attn.q_proj.weight"] = n(H * hd, D); te[p + "self_attn.k_proj.weight"] = n(KV * hd, D)
        te[p + "self_attn.v_proj.weight"] = n(KV * hd, D); te[p + "self_attn.o_proj.weight"] = n(D, H * hd)
        te[p + "mlp.gate_proj.weight"] = n(t["inter"], D); te[p + "mlp.up_proj.weight"] = n(t["inter"], D)
        te[p + "mlp.down_proj.weight"] = n(D, t["inter"])
        for nm in ("pre_self_attn", "post_self_attn", "pre_feedforward", "post_feedforward"):
            te[p + nm + "_layernorm.weight"] = n(D)
    d = c["dit"]
    hid, hdim = d["hidden"], d["hidden"] // d["heads"]
    pd = d["channels"] * d["patch"] ** 2
    dit["img_in.weight"], dit["img_in.bias"] = n(hid, pd), n(hid)
    dit["txt_in.weight"], dit["txt_in.bias"] = n(hid, d["ctx"]), n(hid)
    dit["time_in.in_layer.weight"], dit["time_in.in_layer.bias"] = n(hid, 256), n(hid)
    dit["time_in.out_layer.weight"], dit["time_in.out_layer.bias"] = n(hid, hid), n(hid)
    for l in range(d["depth"]):
        p = f"blocks.{l}."
        dit[p + "attention.img_qkv_proj.weight"] = n(3 * hid, hid); dit[p + "attention.txt_kv_proj.weight"] = n(2 * hid, hid)
        dit[p + "attention.to_out.0.weight"] = n(hid, hid)
        for nm in ("norm_q", "norm_k", "norm_added_k"):
            dit[p + "attention." + nm + ".weight"] = (1 + n(hdim)).astype(np.float32)
        dit[p + "gate_proj.weight"], dit[p + "up_proj.weight"], dit[p + "down_proj.weight"] = n(d["mlp"], hid), n(d["mlp"], hid), n(hid, d["mlp"])
        dit[p + "modulation.lin.weight"], dit[p + "modulation.lin.bias"] = n(6 * hid, hid, sc=0.1), n(6 * hid, sc=0.1)
    dit["final_layer.linear.weight"], dit["final_layer.linear.bias"] = n(pd, hid), n(pd)
    dit["final_layer.adaLN_modulation.1.weight"], dit["final_layer.adaLN_modulation.1.bias"] = n(2 * hid, hid), n(2 * hid)
    v = c["vae"]
    G = v["groups"]
    def res(p, i, o):
        for nm, ch in (("norm1", i), ("norm2", o)):
            vae[p + nm + ".weight"], vae[p + nm + ".bias"] = (1 + n(ch)).astype(np.float32), n(ch)
        vae[p + "conv1.weight"], vae[p + "conv1.bias"] = n(o, i, 3, 3, sc=0.1), n(o)
        vae[p + "conv2.weight"], vae[p + "conv2.bias"] = n(o, o, 3, 3, sc=0.1), n(o)
        if i != o:
            vae[p + "conv_shortcut.weight"], vae[p + "conv_shortcut.bias"] = n(o, i, 1, 1, sc=0.2), n(o)
    top = v["block_out"][-1]
    vae["decoder.conv_in.weight"], vae["decoder.conv_in.bias"] = n(top, v["latent"], 3, 3, sc=0.1), n(top)
    res("decoder.mid_block.resnets.0.", top, top)
    res("decoder.mid_block.resnets.1.", top, top)
    p = "decoder.mid_block.attentions.0."
    vae[p + "group_norm.weight"], vae[p + "group_norm.bias"] = (1 + n(top)).astype(np.float32), n(top)
    for nm in ("to_q", "to_k", "to_v", "to_out.0"):
        vae[p + nm + ".weight"], vae[p + nm + ".bias"] = n(top, top, sc=0.1), n(top)
    rev = v["block_out"][::-1]
    prev = rev[0]
    for i, o in enumerate(rev):
        for j in range(v["layers"] + 1):
            res(f"decoder.up_blocks.{i}.resnets.{j}.", prev if j == 0 else o, o)
        prev = o
        if i != len(rev) - 1:
            vae[f"decoder.up_blocks.{i}.upsamplers.0.conv.weight"] = n(o, o, 3, 3, sc=0.1)
            vae[f"decoder.up_blocks.{i}.upsamplers.0.conv.bias"] = n(o)
    vae["decoder.conv_norm_out.weight"], vae["decoder.conv_norm_out.bias"] = (1 + n(rev[-1])).astype(np.float32), n(rev[-1])
    vae["decoder.conv_out.weight"], vae["decoder.conv_out.bias"] = n(3, rev[-1], 3, 3, sc=0.1), n(3)
    return te, dit, vae


class Dict(dict):
    def keys(self):
        return super().keys()


MID = {   # real layer sizes, one layer each, small vocabulary: exercises the big-dimension paths of the kernels
    "te": {"hidden": 2304, "layers": 1, "heads": 8, "kv_heads": 4, "head_dim": 256, "inter": 9216, "eps": 1e-6, "theta": 10000.0,
           "query_pre_attn_scalar": 256, "softcap": 50.0, "vocab": 1000, "window": 4096},
    "dit": {"hidden": 1792, "heads": 28, "depth": 1, "axes": [32, 32], "theta": 10000, "patch": 2, "channels": 16, "ctx": 2304,
            "mlp": 6272, "time_factor": 1000.0, "time_max_period": 10000},
    "vae": {"block_out": [128, 256, 512, 512], "layers": 2, "groups": 32, "latent": 16, "scaling": 0.3611, "shift": 0.1159, "scale": 8},
    "scheduler": {"shift": 3.0, "train_steps": 1000},
    "default": {"steps": 4, "cfg": 3.0, "size": 128},
}


def mid():
    """Random model with the real layer sizes; writes golden/weights_mid_int8.zip + golden_mid.json for tests/test_engine.js."""
    te, dit, vae = (Dict(x) for x in tiny_weights(11, MID))
    os.makedirs("tiny_out", exist_ok=True)
    os.makedirs("golden", exist_ok=True)
    tok_path = os.path.join("tiny_out", "tokenizer.json")
    open(tok_path, "w").write("{}")
    zp = os.path.join("golden", "weights_mid_int8.zip")
    export_tensors({"te": te, "dit": dit, "vae": vae}, "int8", "tiny_out", zp, MID, tok_path, log=lambda *_: None)
    e = {c: Exported(zp, c) for c in ("te", "dit", "vae")}
    ids = np.array([2, 17, 55, 120, 7, 99, 300])
    ctx = te_forward(e["te"], MID["te"], ids)
    lat = randn((16, 8, 8), 3)
    v = dit_forward(e["dit"], MID["dit"], lat, 0.7, ctx)
    img = vae_decode(e["vae"], MID["vae"], lat)
    z = lambda a: [round(float(x), 6) for x in np.asarray(a).ravel()]
    json.dump({"ids": ids.tolist(), "te": z(ctx), "lat": z(lat), "t": 0.7, "dit": z(v), "vae": z(img), "shape": [16, 8, 8]},
              open(os.path.join("golden", "golden_mid.json"), "w"))
    print("te std %.3f  dit std %.3f  vae std %.3f" % (ctx.std(), v.std(), img.std()))
    print("golden_mid written")


def make_tiny_tokenizer(path):
    """A small Gemma-style BPE tokenizer (space -> U+2581 normalizer, byte fallback, no pre-tokenizer) for the self test."""
    try:
        from tokenizers import Tokenizer, models, normalizers, trainers, AddedToken
    except ImportError:
        open(path, "w").write("{}")
        return
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    corpus = ["a photo of a red fox in the snow", "portrait of a woman with a blue hat, sunset over the mountains",
              "a cat sitting on a wooden table, 4k, highly detailed", "the quick brown fox jumps over the lazy dog",
              "cyberpunk city at night, neon lights, rain"] * 40
    tr = trainers.BpeTrainer(vocab_size=300, special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"], show_progress=False)
    tok.train_from_iterator([c.replace(" ", "\u2581") for c in corpus], tr)
    tok.save(path)
    j = json.load(open(path))
    v = j["model"]["vocab"]
    n = max(v.values()) + 1
    for b in range(256):
        k = "<0x%02X>" % b
        if k not in v:
            v[k] = n
            n += 1
    assert n <= TINY["te"]["vocab"], n
    json.dump(j, open(path, "w"))


def tiny(golden=False):
    te, dit, vae = (Dict(x) for x in tiny_weights())
    m = Model(te, dit, vae, TINY)
    ids = np.array([2, 17, 55, 120, 7, 99])
    ctx = te_forward(te, TINY["te"], ids)
    print("text encoder:", ctx.shape, "finite", bool(np.isfinite(ctx).all()), f"std {ctx.std():.3f}")
    lat = randn((4, 8, 8), 3)
    v = dit_forward(dit, TINY["dit"], lat, 0.7, ctx[:, :TINY["dit"]["ctx"]])
    print("dit:", v.shape, "finite", bool(np.isfinite(v).all()), f"std {v.std():.3f}")
    img = vae_decode(vae, TINY["vae"], lat)
    print("vae:", img.shape, "finite", bool(np.isfinite(img).all()))
    sg = sigmas_for(28)
    print("sigmas(28):", np.round(sg[:3], 4), "...", np.round(sg[-3:], 4))
    assert abs(sg[0] - 1.0) < 1e-6 and sg[-1] == 0
    # quantization round trip: int8 and int4 exports must stay close to the float model
    global GROUP, MINQ
    GROUP, MINQ = 16, 0
    os.makedirs("tiny_out", exist_ok=True)
    tok_path = os.path.join("tiny_out", "tokenizer.json")
    make_tiny_tokenizer(tok_path)
    for weight in ("int8", "int4"):
        zp = os.path.join("tiny_out", f"weights_tiny_{weight}.zip")
        export_tensors({"te": te, "dit": dit, "vae": vae}, weight, "tiny_out", zp, TINY, tok_path, log=lambda *_: None)
        e_te, e_dit, e_vae = Exported(zp, "te"), Exported(zp, "dit"), Exported(zp, "vae")
        c2 = te_forward(e_te, TINY["te"], ids)
        v2 = dit_forward(e_dit, TINY["dit"], lat, 0.7, c2)
        i2 = vae_decode(e_vae, TINY["vae"], lat)
        rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-9))
        print(f"{weight}: zip {os.path.getsize(zp) / 1e3:.0f} KB  text err {rel(ctx, c2):.4f}  dit err {rel(v, v2):.4f}  vae err {rel(img, i2):.4f}")
        assert rel(ctx, c2) < (0.02 if weight == "int8" else 0.35), "text encoder quantization too lossy"
    full = m.generate("", steps=3, cfg_scale=3.0, size=64, seed=2, log=lambda *_: None)
    print("generate:", full.shape, "range", round(float(full.min()), 2), round(float(full.max()), 2))
    to_png(full, os.path.join("tiny_out", "tiny.png"))
    if golden:
        write_golden(te, dit, vae, ids, lat)
    print("tiny test OK")


def write_golden(te, dit, vae, ids, lat):
    """Test vectors for the browser engine, for the int8 and the int4 export of the tiny model."""
    import shutil
    os.makedirs("golden", exist_ok=True)
    z = lambda a: [round(float(x), 6) for x in np.asarray(a).ravel()]
    for weight in ("int8", "int4"):
        zp = os.path.join("tiny_out", f"weights_tiny_{weight}.zip")
        e = {c: Exported(zp, c) for c in ("te", "dit", "vae")}
        ctx = te_forward(e["te"], TINY["te"], ids)
        t = 0.7
        v = dit_forward(e["dit"], TINY["dit"], lat, t, ctx)
        img = vae_decode(e["vae"], TINY["vae"], lat)
        m = Model(e["te"], e["dit"], e["vae"], TINY)
        m.encode = lambda p, ctx=ctx: ctx
        final = m.generate("x", steps=3, cfg_scale=1.0, size=64, seed=5, log=lambda *_: None)
        json.dump({"ids": ids.tolist(), "te": z(ctx), "lat": z(lat), "t": t, "dit": z(v), "vae": z(img),
                   "sigmas": z(sigmas_for(3)), "seed": 5, "init": z(randn((4, 8, 8), 5)), "final": z(final)},
                  open(os.path.join("golden", f"golden_{weight}.json"), "w"))
        shutil.copy(zp, os.path.join("golden", f"weights_tiny_{weight}.zip"))
    print("golden/ written (weights_tiny_int8/int4.zip + golden_*.json)")


# ======================================================================
def check():
    m = load_float(MODEL_DIR)
    print("Exporting int8 for the comparison ...")
    zp = "check_int8.zip"
    srcs = {"te": m.te, "dit": m.dit, "vae": m.vae}
    export_tensors(srcs, "int8", "check_out", zp, m.cfg, os.path.join(MODEL_DIR, "tokenizer", "tokenizer.json"))
    e = {c: Exported(zp, c) for c in srcs}
    ids = np.array(tok_ids(m.tok, "a red fox in the snow"))
    a = te_forward(m.te, m.cfg["te"], ids)
    b = te_forward(e["te"], m.cfg["te"], ids)
    print(f"text encoder relative error {np.linalg.norm(a - b) / np.linalg.norm(a):.4f}")
    lat = randn((m.cfg["dit"]["channels"], 16, 16), 1)
    va = dit_forward(m.dit, m.cfg["dit"], lat, 0.5, a)
    vb = dit_forward(e["dit"], m.cfg["dit"], lat, 0.5, a)
    print(f"transformer relative error {np.linalg.norm(va - vb) / np.linalg.norm(va):.4f}")
    os.remove(zp)


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd, rest = a[0], a[1:]
    opts, pos, i = {}, [], 0
    while i < len(rest):
        if rest[i].startswith("--"):
            if i + 1 >= len(rest):
                sys.exit(f"{rest[i]} needs a value, e.g. {rest[i]} 4")
            opts[rest[i][2:]] = rest[i + 1]
            i += 2
        else:
            pos.append(rest[i])
            i += 1
    if cmd == "download":
        download()
    elif cmd == "export":
        w = opts.get("weight", "int8")
        if w not in ("int8", "int4"):
            sys.exit("--weight must be int8 or int4")
        export(w, opts.get("name", OUT_NAME))
    elif cmd == "check":
        check()
    elif cmd == "tiny":
        tiny()
    elif cmd == "mid":
        mid()
    elif cmd == "golden":
        tiny(golden=True)
    elif cmd == "generate":
        if not pos:
            sys.exit('usage: python vinci_scratch.py generate "a prompt" [--steps 28 --cfg 4 --size 512 --seed 1 --negative "..."]')
        m = load_float(MODEL_DIR)
        img = m.generate(pos[0], int(opts.get("steps", 28)), float(opts.get("cfg", 4.0)), int(opts.get("size", 512)),
                         int(opts.get("seed", 1)), opts.get("negative", ""))
        to_png(img, opts.get("out", "vinci.png"))
        print("saved", opts.get("out", "vinci.png"))
    else:
        sys.exit(f"unknown command {cmd!r}; run without arguments for help")


if __name__ == "__main__":
    main()
