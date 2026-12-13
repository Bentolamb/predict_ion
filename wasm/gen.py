# Generates kernels.wat: SIMD f32 kernels reading int8/int16 weights straight from wasm memory.
def hsum(a0,a1,a2,a3):
    return f"""
      (local.set $s (f32x4.add (f32x4.add (local.get {a0}) (local.get {a1})) (f32x4.add (local.get {a2}) (local.get {a3}))))
      (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s)) (f32x4.extract_lane 1 (local.get $s)))
               (f32.add (f32x4.extract_lane 2 (local.get $s)) (f32x4.extract_lane 3 (local.get $s))))"""
def widen8(var):  # v128 of 16 i8 -> w0..w3 f32x4 locals
    return f"""
        (local.set $lo (i16x8.extend_low_i8x16_s (local.get {var})))
        (local.set $hi (i16x8.extend_high_i8x16_s (local.get {var})))
        (local.set $w0 (f32x4.convert_i32x4_s (i32x4.extend_low_i16x8_s (local.get $lo))))
        (local.set $w1 (f32x4.convert_i32x4_s (i32x4.extend_high_i16x8_s (local.get $lo))))
        (local.set $w2 (f32x4.convert_i32x4_s (i32x4.extend_low_i16x8_s (local.get $hi))))
        (local.set $w3 (f32x4.convert_i32x4_s (i32x4.extend_high_i16x8_s (local.get $hi))))"""
def widen16(wp):  # two loads of 8 i16
    return f"""
        (local.set $lo (v128.load (local.get {wp})))
        (local.set $hi (v128.load offset=16 (local.get {wp})))
        (local.set $w0 (f32x4.convert_i32x4_s (i32x4.extend_low_i16x8_s (local.get $lo))))
        (local.set $w1 (f32x4.convert_i32x4_s (i32x4.extend_high_i16x8_s (local.get $lo))))
        (local.set $w2 (f32x4.convert_i32x4_s (i32x4.extend_low_i16x8_s (local.get $hi))))
        (local.set $w3 (f32x4.convert_i32x4_s (i32x4.extend_high_i16x8_s (local.get $hi))))"""
LOCALS="(local $r i32) (local $c i32) (local $wp i32) (local $xp i32) (local $v v128) (local $lo v128) (local $hi v128) (local $w0 v128) (local $w1 v128) (local $w2 v128) (local $w3 v128) (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $s v128)"
def mv1(name,bits):
    esz=1 if bits==8 else 2
    wid=widen8('$v') if bits==8 else widen16('$wp')
    load8="(local.set $v (v128.load (local.get $wp)))" if bits==8 else ""
    return f"""
  (func (export "{name}") (param $w i32) (param $ws i32) (param $rows i32) (param $cols i32) (param $x i32) (param $y i32)
    {LOCALS}
    (local.set $r (i32.const 0))
    (block $done (loop $rowloop
      (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
      (local.set $wp (i32.add (local.get $w) (i32.mul (i32.mul (local.get $r) (local.get $ws)) (i32.const {esz}))))
      (local.set $xp (local.get $x))
      (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (local.get $a0)) (local.set $a2 (local.get $a0)) (local.set $a3 (local.get $a0))
      (local.set $c (i32.const 0))
      (block $cdone (loop $cl
        (br_if $cdone (i32.ge_u (local.get $c) (local.get $cols)))
        {load8}
        {wid}
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (local.get $w0) (v128.load (local.get $xp)))))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (local.get $w1) (v128.load offset=16 (local.get $xp)))))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (local.get $w2) (v128.load offset=32 (local.get $xp)))))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (local.get $w3) (v128.load offset=48 (local.get $xp)))))
        (local.set $wp (i32.add (local.get $wp) (i32.const {16*esz})))
        (local.set $xp (i32.add (local.get $xp) (i32.const 64)))
        (local.set $c (i32.add (local.get $c) (i32.const 16)))
        (br $cl)))
      (f32.store (i32.add (local.get $y) (i32.shl (local.get $r) (i32.const 2))) {hsum('$a0','$a1','$a2','$a3')})
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rowloop)))
  )"""
def mv4(name,bits):
    esz=1 if bits==8 else 2
    wid=widen8('$v') if bits==8 else widen16('$wp')
    load8="(local.set $v (v128.load (local.get $wp)))" if bits==8 else ""
    L=LOCALS+" "+" ".join(f"(local $b{j} v128)" for j in range(4))+" (local $xs i32)"
    body=""
    for j in range(4):
        body+=f"""
        (local.set $b{j} (f32x4.add (local.get $b{j}) (f32x4.add (f32x4.add (f32x4.mul (local.get $w0) (v128.load offset={0} (i32.add (local.get $xp) (i32.const {j}))))) (f32x4.const 0 0 0 0))))"""
    # simpler explicit form below
    body=""
    for j in range(4):
        xo=f"(i32.add (local.get $xp) (i32.mul (local.get $xs) (i32.const {j})))"
        body+=f"""
        (local.set $b{j} (f32x4.add (local.get $b{j}) (f32x4.add (f32x4.add (f32x4.mul (local.get $w0) (v128.load {xo})) (f32x4.mul (local.get $w1) (v128.load offset=16 {xo}))) (f32x4.add (f32x4.mul (local.get $w2) (v128.load offset=32 {xo})) (f32x4.mul (local.get $w3) (v128.load offset=48 {xo}))))))"""
    stores=""
    for j in range(4):
        stores+=f"""
      (f32.store (i32.add (local.get $y) (i32.shl (i32.add (local.get $r) (i32.mul (local.get $rows) (i32.const {j}))) (i32.const 2)))
        (f32.add (f32.add (f32x4.extract_lane 0 (local.get $b{j})) (f32x4.extract_lane 1 (local.get $b{j}))) (f32.add (f32x4.extract_lane 2 (local.get $b{j})) (f32x4.extract_lane 3 (local.get $b{j})))))"""
    return f"""
  (func (export "{name}") (param $w i32) (param $ws i32) (param $rows i32) (param $cols i32) (param $x i32) (param $y i32)
    {L}
    (local.set $xs (i32.shl (local.get $cols) (i32.const 2)))
    (local.set $r (i32.const 0))
    (block $done (loop $rowloop
      (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
      (local.set $wp (i32.add (local.get $w) (i32.mul (i32.mul (local.get $r) (local.get $ws)) (i32.const {esz}))))
      (local.set $xp (local.get $x))
      (local.set $b0 (v128.const i32x4 0 0 0 0)) (local.set $b1 (local.get $b0)) (local.set $b2 (local.get $b0)) (local.set $b3 (local.get $b0))
      (local.set $c (i32.const 0))
      (block $cdone (loop $cl
        (br_if $cdone (i32.ge_u (local.get $c) (local.get $cols)))
        {load8}
        {wid}
        {body}
        (local.set $wp (i32.add (local.get $wp) (i32.const {16*esz})))
        (local.set $xp (i32.add (local.get $xp) (i32.const 64)))
        (local.set $c (i32.add (local.get $c) (i32.const 16)))
        (br $cl)))
      {stores}
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rowloop)))
  )"""

MASK="(v128.const i8x16 1 2 4 8 16 32 64 128 1 2 4 8 16 32 64 128)"
def q5(half):  # $v := 16 signed values (-16..15) of this half of a 32-value block at $wp
    nib="(v128.and (local.get $nb) (i8x16.splat (i32.const 15)))" if half==0 else "(i8x16.shr_u (local.get $nb) (i32.const 4))"
    hib=("(v128.and (i8x16.eq (v128.and (i8x16.swizzle (i16x8.splat (i32.load16_u offset=%d (local.get $wp))) "
         "(v128.const i8x16 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1)) %s) %s) (i8x16.splat (i32.const 16)))") % (16+2*half, MASK, MASK)
    return f"(local.set $v (i8x16.sub (v128.or {nib} {hib}) (i8x16.splat (i32.const 16))))"
def mv1_i5(name):
    fma=lambda off: "".join(f"""
        (local.set $a{k} (f32x4.add (local.get $a{k}) (f32x4.mul (local.get $w{k}) (v128.load offset={off+16*k} (local.get $xp)))))""" for k in range(4))
    return f"""
  ;; 5-bit weights: blocks of 32 values = 16 bytes of nibbles (value j low nibble of byte j, value 16+j high nibble) + 4 bytes of high bits (bit k = value k); stored +16 (0..31). $ws is in BYTES per row.
  (func (export "{name}") (param $w i32) (param $ws i32) (param $rows i32) (param $cols i32) (param $x i32) (param $y i32)
    {LOCALS} (local $nb v128)
    (local.set $r (i32.const 0))
    (block $done (loop $rowloop
      (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
      (local.set $wp (i32.add (local.get $w) (i32.mul (local.get $r) (local.get $ws))))
      (local.set $xp (local.get $x))
      (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (local.get $a0)) (local.set $a2 (local.get $a0)) (local.set $a3 (local.get $a0))
      (local.set $c (i32.const 0))
      (block $cdone (loop $cl
        (br_if $cdone (i32.ge_u (local.get $c) (local.get $cols)))
        (local.set $nb (v128.load (local.get $wp)))
        {q5(0)} {widen8('$v')} {fma(0)}
        {q5(1)} {widen8('$v')} {fma(64)}
        (local.set $wp (i32.add (local.get $wp) (i32.const 20)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 128)))
        (local.set $c (i32.add (local.get $c) (i32.const 32)))
        (br $cl)))
      (f32.store (i32.add (local.get $y) (i32.shl (local.get $r) (i32.const 2))) {hsum('$a0','$a1','$a2','$a3')})
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rowloop)))
  )"""
def mv4_i5(name):
    L=LOCALS+" (local $nb v128) "+" ".join(f"(local $b{j} v128)" for j in range(4))+" (local $xs i32)"
    def half(off):
        out=""
        for j in range(4):
            xo=f"(i32.add (local.get $xp) (i32.mul (local.get $xs) (i32.const {j})))"
            out+=f"""
        (local.set $b{j} (f32x4.add (local.get $b{j}) (f32x4.add (f32x4.add (f32x4.mul (local.get $w0) (v128.load offset={off} {xo})) (f32x4.mul (local.get $w1) (v128.load offset={off+16} {xo}))) (f32x4.add (f32x4.mul (local.get $w2) (v128.load offset={off+32} {xo})) (f32x4.mul (local.get $w3) (v128.load offset={off+48} {xo}))))))"""
        return out
    stores=""
    for j in range(4):
        stores+=f"""
      (f32.store (i32.add (local.get $y) (i32.shl (i32.add (local.get $r) (i32.mul (local.get $rows) (i32.const {j}))) (i32.const 2)))
        (f32.add (f32.add (f32x4.extract_lane 0 (local.get $b{j})) (f32x4.extract_lane 1 (local.get $b{j}))) (f32.add (f32x4.extract_lane 2 (local.get $b{j})) (f32x4.extract_lane 3 (local.get $b{j})))))"""
    return f"""
  (func (export "{name}") (param $w i32) (param $ws i32) (param $rows i32) (param $cols i32) (param $x i32) (param $y i32)
    {L}
    (local.set $xs (i32.shl (local.get $cols) (i32.const 2)))
    (local.set $r (i32.const 0))
    (block $done (loop $rowloop
      (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
      (local.set $wp (i32.add (local.get $w) (i32.mul (local.get $r) (local.get $ws))))
      (local.set $xp (local.get $x))
      (local.set $b0 (v128.const i32x4 0 0 0 0)) (local.set $b1 (local.get $b0)) (local.set $b2 (local.get $b0)) (local.set $b3 (local.get $b0))
      (local.set $c (i32.const 0))
      (block $cdone (loop $cl
        (br_if $cdone (i32.ge_u (local.get $c) (local.get $cols)))
        (local.set $nb (v128.load (local.get $wp)))
        {q5(0)} {widen8('$v')} {half(0)}
        {q5(1)} {widen8('$v')} {half(64)}
        (local.set $wp (i32.add (local.get $wp) (i32.const 20)))
        (local.set $xp (i32.add (local.get $xp) (i32.const 128)))
        (local.set $c (i32.add (local.get $c) (i32.const 32)))
        (br $cl)))
      {stores}
      (local.set $r (i32.add (local.get $r) (i32.const 1)))
      (br $rowloop)))
  )"""
scores="""
  ;; out[p] = scale * dot(q[0..128), K[p*128 ..]) for p < len   (all f32, K rows contiguous)
  (func (export "scores") (param $q i32) (param $k i32) (param $len i32) (param $out i32) (param $scale f32)
    (local $p i32) (local $c i32) (local $kp i32) (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $s v128)
    (local.set $p (i32.const 0))
    (block $done (loop $pl
      (br_if $done (i32.ge_u (local.get $p) (local.get $len)))
      (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (local.get $a0)) (local.set $a2 (local.get $a0)) (local.set $a3 (local.get $a0))
      (local.set $c (i32.const 0))
      (local.set $kp (i32.add (local.get $k) (i32.mul (local.get $p) (i32.const 512))))
      (block $cdone (loop $cl
        (br_if $cdone (i32.ge_u (local.get $c) (i32.const 128)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (i32.add (local.get $q) (i32.shl (local.get $c) (i32.const 2)))) (v128.load (local.get $kp)))))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (v128.load offset=16 (i32.add (local.get $q) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=16 (local.get $kp)))))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (v128.load offset=32 (i32.add (local.get $q) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=32 (local.get $kp)))))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (v128.load offset=48 (i32.add (local.get $q) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=48 (local.get $kp)))))
        (local.set $kp (i32.add (local.get $kp) (i32.const 64)))
        (local.set $c (i32.add (local.get $c) (i32.const 16)))
        (br $cl)))
      (f32.store (i32.add (local.get $out) (i32.shl (local.get $p) (i32.const 2)))
        (f32.mul (local.get $scale) %s))
      (local.set $p (i32.add (local.get $p) (i32.const 1)))
      (br $pl)))
  )""" % hsum('$a0','$a1','$a2','$a3')
av="""
  ;; out[d] = dot(w[0..len4), V[d*rowBytes/4 ..]) for d < 128; len4 multiple of 4 (weights zero-padded)
  (func (export "av") (param $w i32) (param $v i32) (param $rowBytes i32) (param $len4 i32) (param $out i32)
    (local $d i32) (local $c i32) (local $vp i32) (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $s v128)
    (local.set $d (i32.const 0))
    (block $done (loop $dl
      (br_if $done (i32.ge_u (local.get $d) (i32.const 128)))
      (local.set $a0 (v128.const i32x4 0 0 0 0)) (local.set $a1 (local.get $a0)) (local.set $a2 (local.get $a0)) (local.set $a3 (local.get $a0))
      (local.set $vp (i32.add (local.get $v) (i32.mul (local.get $d) (local.get $rowBytes))))
      (local.set $c (i32.const 0))
      (block $c16 (loop $cl
        (br_if $c16 (i32.gt_u (i32.add (local.get $c) (i32.const 16)) (local.get $len4)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (i32.add (local.get $w) (i32.shl (local.get $c) (i32.const 2)))) (v128.load (local.get $vp)))))
        (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul (v128.load offset=16 (i32.add (local.get $w) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=16 (local.get $vp)))))
        (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul (v128.load offset=32 (i32.add (local.get $w) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=32 (local.get $vp)))))
        (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul (v128.load offset=48 (i32.add (local.get $w) (i32.shl (local.get $c) (i32.const 2)))) (v128.load offset=48 (local.get $vp)))))
        (local.set $vp (i32.add (local.get $vp) (i32.const 64)))
        (local.set $c (i32.add (local.get $c) (i32.const 16)))
        (br $cl)))
      (block $c4 (loop $tl
        (br_if $c4 (i32.ge_u (local.get $c) (local.get $len4)))
        (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul (v128.load (i32.add (local.get $w) (i32.shl (local.get $c) (i32.const 2)))) (v128.load (local.get $vp)))))
        (local.set $vp (i32.add (local.get $vp) (i32.const 16)))
        (local.set $c (i32.add (local.get $c) (i32.const 4)))
        (br $tl)))
      (f32.store (i32.add (local.get $out) (i32.shl (local.get $d) (i32.const 2))) %s)
      (local.set $d (i32.add (local.get $d) (i32.const 1)))
      (br $dl)))
  )""" % hsum('$a0','$a1','$a2','$a3')
wat="(module\n  (import \"env\" \"mem\" (memory 1))"+mv1('mv1_i8',8)+mv1('mv1_i16',16)+mv4('mv4_i8',8)+mv4('mv4_i16',16)+mv1_i5('mv1_i5')+mv4_i5('mv4_i5')+scores+av+"\n)\n"
open('kernels.wat','w').write(wat)
