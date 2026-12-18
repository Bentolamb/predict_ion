#!/usr/bin/env python3
"""Bundles the engine + extension into vinci_extension.js and builds Vinci.sb3 (project with the extension embedded)."""
import hashlib, json, os, urllib.parse, zipfile

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rd = lambda p: open(os.path.join(root, p), encoding="utf-8").read()

# 1) bundle
parts = [rd("engine/vinci_gpu.js"), rd("engine/vinci_model.js"), rd("engine/vinci_text.js"), rd("engine/vinci.js"), rd("extension/vinci_ext.js")]
# shadow require/module so the engine files attach to globalThis instead of looking for Node (also inside Electron)
bundle = "(function (require, module, exports) {\n" + "\n".join(parts) + "\n})(undefined, undefined, undefined);\n"
open(os.path.join(root, "vinci_extension.js"), "w", encoding="utf-8").write(bundle)

# 2) project
ids = iter(range(1, 10000))
nid = lambda: "v" + str(next(ids))
blocks = {}


def blk(op, inputs=None, fields=None, shadow=False, top=False, x=0, y=0):
    b = nid()
    blocks[b] = {"opcode": op, "next": None, "parent": None, "inputs": inputs or {}, "fields": fields or {}, "shadow": shadow, "topLevel": top}
    if top:
        blocks[b]["x"], blocks[b]["y"] = x, y
    return b


def chain(ids_):
    for a, b in zip(ids_, ids_[1:]):
        blocks[a]["next"] = b
        blocks[b]["parent"] = a
    return ids_[0]


def own(parent, child):
    blocks[child]["parent"] = parent


txt = lambda s: [1, [10, str(s)]]
num = lambda n: [1, [4, str(n)]]

# script 1: green flag -> load, then ask / generate / show forever
flag = blk("event_whenflagclicked", top=True, x=20, y=20)
load = blk("vinci_load", {"URL": txt("https://huggingface.co/bentolamb/qwenkit/resolve/main/weights_vinci.zip")})
ask = blk("sensing_askandwait", {"QUESTION": txt("What should Vinci draw?")})
ans = blk("sensing_answer")
gen = blk("vinci_generate", {"PROMPT": [3, ans, [10, ""]], "NEG": txt("blurry, low quality"), "SIZE": num(512), "STEPS": num(20), "CFG": num(4), "SEED": num(1)})
own(gen, ans)
show = blk("vinci_show")
loop = blk("control_forever", {"SUBSTACK": [2, ask]})
chain([ask, gen, show])
blocks[ask]["parent"] = loop
chain([flag, load, loop])

# script 2: show status in a speech bubble
flag2 = blk("event_whenflagclicked", top=True, x=420, y=20)
st = blk("vinci_getStatus")
say = blk("looks_say", {"MESSAGE": [3, st, [10, ""]]})
own(say, st)
wait = blk("control_wait", {"DURATION": num(0.3)})
loop2 = blk("control_forever", {"SUBSTACK": [2, say]})
chain([say, wait])
blocks[say]["parent"] = loop2
chain([flag2, loop2])

svg_bg = '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="2" height="2" viewBox="0 0 2 2"><rect width="2" height="2" fill="#ffffff"/></svg>'
svg_sp = '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40"><circle cx="20" cy="20" r="18" fill="#8250df"/><text x="20" y="26" font-size="18" text-anchor="middle" fill="#fff" font-family="sans-serif">V</text></svg>'
assets = {}
def asset(svg):
    h = hashlib.md5(svg.encode()).hexdigest()
    assets[h + ".svg"] = svg
    return h

bg, sp = asset(svg_bg), asset(svg_sp)
common = {"volume": 100, "layerOrder": 0, "tempo": 60, "videoTransparency": 50, "videoState": "off", "textToSpeechLanguage": None}
stage = dict(common, isStage=True, name="Stage", variables={}, lists={}, broadcasts={}, blocks={}, comments={}, currentCostume=0,
             costumes=[{"name": "backdrop1", "bitmapResolution": 1, "dataFormat": "svg", "assetId": bg, "md5ext": bg + ".svg", "rotationCenterX": 1, "rotationCenterY": 1}], sounds=[])
sprite = dict(common, isStage=False, name="Vinci", variables={}, lists={}, broadcasts={}, blocks=blocks, comments={}, currentCostume=0,
              costumes=[{"name": "v", "bitmapResolution": 1, "dataFormat": "svg", "assetId": sp, "md5ext": sp + ".svg", "rotationCenterX": 20, "rotationCenterY": 20}], sounds=[],
              layerOrder=1, visible=True, x=-200, y=-150, size=100, direction=90, draggable=False, rotationStyle="all around")
project = {"targets": [stage, sprite], "monitors": [], "extensions": ["vinci"], "meta": {"semver": "3.0.0", "vm": "0.2.0", "agent": "Vinci"},
           "extensionURLs": {"vinci": "data:application/javascript," + urllib.parse.quote(bundle, safe="~()*!.'")}}
with zipfile.ZipFile(os.path.join(root, "Vinci.sb3"), "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("project.json", json.dumps(project, separators=(",", ":")))
    for n, s in assets.items():
        z.writestr(n, s)
print("bundle %.0f KB, Vinci.sb3 %.0f KB" % (len(bundle) / 1e3, os.path.getsize(os.path.join(root, "Vinci.sb3")) / 1e3))
