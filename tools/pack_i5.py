"""Pack signed 5-bit weights (-16..15) into Predict_ion's .i5 layout.

Layout, per row, in blocks of 32 values (cols must be a multiple of 32):
  16 bytes of nibbles: byte j = (low 4 bits of value j) | (low 4 bits of value 16+j) << 4
  4 bytes (little endian uint32): bit k = high (5th) bit of value k
Values are stored as v+16 (0..31). 20 bytes per 32 values = 5 bits per weight.
"""
import numpy as np

def pack_i5(q):
    q = np.asarray(q)
    assert q.ndim == 2 and q.shape[1] % 32 == 0, 'need (rows, cols) with cols % 32 == 0'
    assert q.min() >= -16 and q.max() <= 15, 'values must be in -16..15'
    u = (q.astype(np.int16) + 16).astype(np.uint8)
    rows, cols = u.shape
    b = u.reshape(rows, cols // 32, 32)
    lo = b & 15
    nib = lo[:, :, :16] | (lo[:, :, 16:] << 4)                      # (rows, blocks, 16)
    hi = (b >> 4).astype(np.uint32)                                  # 0/1
    word = (hi << np.arange(32, dtype=np.uint32)).sum(axis=2, dtype=np.uint32)   # (rows, blocks)
    hb = word.astype('<u4').view(np.uint8).reshape(rows, cols // 32, 4)
    return np.concatenate([nib, hb], axis=2).reshape(rows, -1).tobytes()

def unpack_i5(data, rows, cols):
    a = np.frombuffer(data, dtype=np.uint8).reshape(rows, cols // 32, 20)
    nib, hb = a[:, :, :16], a[:, :, 16:]
    word = hb.copy().view('<u4').reshape(rows, cols // 32)
    lo = np.concatenate([nib & 15, nib >> 4], axis=2)
    hi = ((word[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1).astype(np.uint8)
    return ((lo | (hi << 4)).astype(np.int16) - 16).reshape(rows, cols).astype(np.int8)

if __name__ == '__main__':
    r = np.random.default_rng(0).integers(-16, 16, (8, 128)).astype(np.int8)
    assert (unpack_i5(pack_i5(r), 8, 128) == r).all()
    print('pack/unpack ok')
