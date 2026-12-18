/* vinci_text.js - prompt cleaning (PRX pipeline's clean_text) and the Gemma BPE tokenizer, read from tokenizer.json. */
(function (root) {
'use strict';

// Python's \b, \w and \d are Unicode aware; JavaScript's are not, so they are spelled out.
const WC = '\\p{L}\\p{N}_';
const B = `(?:(?<=[${WC}])(?![${WC}])|(?<![${WC}])(?=[${WC}]))`;
const re = (s, f) => new RegExp(s, 'u' + (f || 'g'));

function unquotePlus(s) {
  try { return decodeURIComponent(s.replace(/\+/g, ' ').replace(/%(?![0-9a-fA-F]{2})/g, '%25')); } catch (e) { return s.replace(/\+/g, ' '); }
}
function htmlUnescape(s) {
  const named = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0' };
  return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (m, e) => {
    if (e[0] === '#') { const c = e[1] === 'x' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10); return c > 0 && c < 0x110000 ? String.fromCodePoint(c) : m; }
    return named[e] !== undefined ? named[e] : m;
  });
}
function fixText(s) {            // light stand-in for ftfy.fix_text: NFC, ligatures, full-width ASCII, control characters
  s = s.normalize('NFC');
  s = s.replace(/[\ufb00-\ufb06]/g, (c) => ({ '\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi', '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st' })[c]);
  s = s.replace(/[\uff01-\uff5e]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0));
  return s.replace(/[\u0000-\u0008\u000b\u000e-\u001f\u007f-\u009f\u200b\ufeff]/g, '');
}

const BAD_PUNCT = re('[#®•©™&@·º½¾¿¡§~\\)\\(\\]\\[\\}\\{\\|\\\\\\/\\*]{1,}');

function cleanText(text) {
  let t = String(text);
  t = unquotePlus(t).trim().toLowerCase();
  t = t.replace(/<person>/g, 'person');
  t = t.replace(re(`${B}((?:https?|www):(?:\\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\\-]+[.](?:com|co|ru|net|org|edu|gov|it)[${WC}/-]*${B}\\/?(?!@))`), '');
  t = t.replace(re(`@[${WC}]+${B}`), '');
  for (const [lo, hi] of [[0x31c0, 0x31ef], [0x31f0, 0x31ff], [0x3200, 0x32ff], [0x3300, 0x33ff], [0x3400, 0x4dbf], [0x4dc0, 0x4dff], [0x4e00, 0x9fff]]) {
    t = t.replace(re(`[\\u{${lo.toString(16)}}-\\u{${hi.toString(16)}}]+`), '');
  }
  t = t.replace(re('[\\u002D\\u058A\\u05BE\\u1400\\u1806\\u2010-\\u2015\\u2E17\\u2E1A\\u2E3A\\u2E3B\\u2E40\\u301C\\u3030\\u30A0\\uFE31\\uFE32\\uFE58\\uFE63\\uFF0D]+'), '-');
  t = t.replace(re('[`´«»\\u201c\\u201d¨]'), '"');
  t = t.replace(re("['\\u2018\\u2019]"), "'");
  t = t.replace(/&quot;?/g, '').replace(/&amp/g, '');
  t = t.replace(re('\\p{Nd}{1,3}\\.\\p{Nd}{1,3}\\.\\p{Nd}{1,3}\\.\\p{Nd}{1,3}'), ' ');
  t = t.replace(re('\\p{Nd}:\\p{Nd}\\p{Nd}\\s+$'), '');
  t = t.replace(/\\n/g, ' ');
  t = t.replace(re(`#\\p{Nd}{1,3}${B}`), '');
  t = t.replace(re(`#\\p{Nd}{5,}${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}{6,}${B}`), '');
  t = t.replace(re('[^\\s]+\\.(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)'), '');
  t = t.replace(/["']{2,}/g, '"');
  t = t.replace(/\.{2,}/g, ' ');
  t = t.replace(BAD_PUNCT, ' ');
  t = t.replace(re('\\s+\\.\\s+'), ' ');
  if ((t.match(/[-_]/g) || []).length > 3) t = t.replace(/[-_]/g, ' ');
  t = fixText(t);
  t = htmlUnescape(htmlUnescape(t)).trim();
  t = t.replace(re(`${B}[a-zA-Z]{1,3}\\p{Nd}{3,15}${B}`), '');
  t = t.replace(re(`${B}[a-zA-Z]+\\p{Nd}+[a-zA-Z]+${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}+[a-zA-Z]+\\p{Nd}+${B}`), '');
  t = t.replace(re('(worldwide\\s+)?(free\\s+)?shipping'), '');
  t = t.replace(re('(free\\s)?download(\\sfree)?'), '');
  t = t.replace(re(`${B}click${B}\\s(?:for|on)\\s[${WC}]+`), '');
  t = t.replace(re(`${B}(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)(\\simage[s]?)?`), '');
  t = t.replace(re(`${B}page\\s+\\p{Nd}+${B}`), '');
  t = t.replace(re(`${B}\\p{Nd}*[a-zA-Z]+\\p{Nd}+[a-zA-Z]+\\p{Nd}+[a-zA-Z\\p{Nd}]*${B}`), ' ');
  t = t.replace(re(`${B}\\p{Nd}+\\.?\\p{Nd}*[x\\u0445\\u00d7]\\p{Nd}+\\.?\\p{Nd}*${B}`), '');
  t = t.replace(re(`${B}\\s+:\\s+`), ': ');
  t = t.replace(re(`(\\P{Nd}[,\\./])${B}`), '$1 ');
  t = t.replace(re('\\s+'), ' ');
  t = t.replace(re('^["\']([\\s\\S]+)["\']$'), '$1');
  t = t.replace(/^['_,\-:;]/, '');
  t = t.replace(/['_,\-:+]$/, '');
  t = t.replace(/^\.\S+$/, '');
  return t.trim();
}

// ---------------------------------------------------------------- tokenizer
class Tokenizer {
  constructor(json) {
    const m = json.model;
    if (m.type !== 'BPE') throw new Error('only BPE tokenizers are supported');
    this.vocab = new Map(Object.entries(m.vocab));
    this.rank = new Map();
    m.merges.forEach((x, i) => { this.rank.set(Array.isArray(x) ? x[0] + ' ' + x[1] : x, i); });
    this.byteFallback = !!m.byte_fallback; this.unk = m.unk_token; this.fuseUnk = !!m.fuse_unk;
    this.norm = json.normalizer; this.pre = json.pre_tokenizer;
    this.added = (json.added_tokens || []).filter((a) => !a.normalized).map((a) => a.content);
    this.addedIds = new Map((json.added_tokens || []).map((a) => [a.content, a.id]));
    const long = this.added.filter((a) => a.trim().length > 0).sort((a, b) => b.length - a.length);
    const ws = this.added.filter((a) => a.trim().length === 0).sort((a, b) => b.length - a.length);
    const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    this.addedRe = this.added.length ? new RegExp([...long, ...ws].map(esc).join('|'), 'g') : null;
    this.post = json.post_processor;
    this.bos = this.vocab.get('<bos>');
    this.cache = new Map();
  }

  normalize(s) {
    const apply = (n, s) => {
      if (!n) return s;
      if (n.type === 'Sequence') return n.normalizers.reduce((a, x) => apply(x, a), s);
      if (n.type === 'Replace') return s.split(n.pattern.String).join(n.content);
      if (n.type === 'Prepend') return n.prepend + s;
      if (n.type === 'NFC') return s.normalize('NFC');
      if (n.type === 'NFKC') return s.normalize('NFKC');
      return s;
    };
    return apply(this.norm, s);
  }

  bpe(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let syms = [];
    const enc = new TextEncoder();
    for (const ch of word) {
      if (this.vocab.has(ch)) syms.push(ch);
      else if (this.byteFallback) {
        for (const b of enc.encode(ch)) {
          const tok = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
          syms.push(this.vocab.has(tok) ? tok : this.unk);
        }
      } else syms.push(this.unk);
    }
    for (;;) {
      let best = -1, bi = -1;
      for (let i = 0; i + 1 < syms.length; i++) {
        const r = this.rank.get(syms[i] + ' ' + syms[i + 1]);
        if (r !== undefined && (best < 0 || r < best)) { best = r; bi = i; }
      }
      if (bi < 0) break;
      syms.splice(bi, 2, syms[bi] + syms[bi + 1]);
    }
    const ids = [];
    for (const s of syms) {
      const id = this.vocab.get(s);
      if (id === undefined) { if (!(this.fuseUnk && ids.length && ids[ids.length - 1] === this.vocab.get(this.unk))) ids.push(this.vocab.get(this.unk)); }
      else ids.push(id);
    }
    if (word.length < 64) this.cache.set(word, ids);
    return ids;
  }

  /** text -> ids exactly like the HF tokenizer (without <bos>) */
  encode(text) {
    const ids = [];
    const chunks = [];
    if (this.addedRe) {
      let last = 0, m; this.addedRe.lastIndex = 0;
      while ((m = this.addedRe.exec(text))) { if (m.index > last) chunks.push([text.slice(last, m.index), false]); chunks.push([m[0], true]); last = m.index + m[0].length; }
      if (last < text.length) chunks.push([text.slice(last), false]);
    } else chunks.push([text, false]);
    for (const [c, isAdded] of chunks) {
      if (isAdded) ids.push(this.addedIds.get(c));
      else if (c) ids.push(...this.bpe(this.normalize(c)));
    }
    return ids;
  }

  /** what PRXPipeline feeds the text encoder: <bos> + cleaned prompt, at most 256 tokens */
  promptIds(prompt) { return [this.bos].concat(this.encode(cleanText(prompt))).slice(0, 256); }
}

const api = { cleanText, Tokenizer };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.VinciText = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
