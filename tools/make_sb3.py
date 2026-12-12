"""Builds Predict_ion.sb3 from assets/ so it can be opened in TurboWarp or packaged with the TurboWarp Packager."""
import json, os, zipfile
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
a = os.path.join(root, 'assets')
with zipfile.ZipFile(os.path.join(root, 'Predict_ion.sb3'), 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(os.path.join(a, 'project.json'), 'project.json')
    p = json.load(open(os.path.join(a, 'project.json')))
    used = sorted({c['md5ext'] for t in p['targets'] for c in t['costumes'] + t['sounds']})
    for f in used: z.write(os.path.join(a, f), f)
print('ok')
