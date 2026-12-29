// phoneme tables (features of each phoneme, kana to phonemes, sizes of the voice model)
const TV = [1,0,0.7071068,0.5773503,0.5,0.4719292,0.3303504,0.5688801,0.170664,0.4944682,0.1483405,0.4472136,0.4850713,0.2425356,-0.4850713,0.6666667,-0.3333333,0.5547002,0.2773501], TB = { art: "011111111111111111111111221111111111111111111111212111111111111111111111211211111111111111111111011111111111111111111111111011111111111111111111111221111111111111111111111212111111111111111111111111311311113111111111111111414141114111111111111111515115615111111111111111711871117111111111111111911a19919111111111111111331311111111111111111111444141111111111111111111555115611111111111111111771871111111111111111111991a199111111111111111111111111313111111311111111111111444111111411111111111111311311113111111111111111441411114111111111111111313111113111111111111111444111114111111111111111441114114111111111111111211211111111111111111111444111141111111111111111313111131111111111111111441114141111111111111111bb1111b11bb1111111111111441111414111111111111111cc1111cc11d1111111111111311311131111111111111111bb11b1111bb1111111111111441411141111111111111111cc111c111de1111111111111f1f1111111g1111111111111411411111441111111111111411141111441111111111111311131113111111111111111414111111441111111111111bbb111111bb1111111111111411411111441111111111111bbb1111b11b1111111111111414111141141111111111111bb111b1b11b1111111111111bb111b11b1b1111111111111bb1111b1b1b1111111111111411411141141111111111111414111114141111111111111bbb11111b1b1111111111111h1h111111hi1111111111111ccc111111cd111111111111111111111111111111111111111111111111111111111111111111111111".match(/.{24}/g).map(r => [...r].map(c => TV[parseInt(c, 36)])),
  b0: [2,0,1,2,2,3,4,5,6,7,8,9,10,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,11,12,18,19,20,21,17,23,25,15,16,11,12,2,2,2], d1: [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,33,33,33,33,33,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,34,34,34,34,34,34,34,34,34,34,34,35,35,-1,-1,-1],
  c1: [8,8,9,9,10,10,11,11,12,12,18,19,18,19,18,19,18,19,18,19,20,21,37,33,20,21,20,21,20,21,22,23,38,33,36,39,21,22,23,22,23,24,24,24,24,24,25,26,27,25,26,27,32,26,27,25,26,27,25,26,27,28,28,28,28,28,29,29,29,29,29,29,30,30,30,30,30,31,31,9,11,12,35,34,18,18,34,34,34,34], c2: [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,8,8,9,9,10,10,11,11,12,12,8,8,9,9,10,10,11,11,12,12,8,8,9,9,-1,10,10,11,11,12,12,8,9,10,11,12,8,8,8,9,9,9,10,10,10,11,11,11,12,12,12,8,9,10,11,12,8,8,10,10,12,12,8,9,10,11,12,8,8,-1,-1,-1,-1,10,8,11,8,9,11,12],
  arch: { 6: [14,0,36,3,6,5,7,4,18,8,12] }, rng: [4.0,6.0,1.0,4.0,4.0,1.5] };
// tsubu-tts engine. Text front end ported to JavaScript from sizumita/awa-tts (Apache-2.0) and changed. No learned weights live in this file.
const Tsubu = (() => {
const SR = 24000, HOP = 256, PI = Math.PI, SHRINK = 5, U32 = 4294967296;
// ---------- voice decoding ----------
function decodeVoice(d) {
  let i = 0, a = 0, b = U32 - 1, x = 0; const G = {}, C = {};
  const nx = () => { x = (x * 256) % U32 + (i < d.length ? d[i] : 0); i++; }; nx(); nx(); nx(); nx();
  const get = p => { const m = a + Math.floor((b - a) * p / 65536), bit = x <= m ? 1 : 0; if (bit) b = m; else a = m + 1;
    while (((a ^ b) >>> 24) === 0) { a = (a * 256) % U32; b = (b * 256) % U32 + 255; nx(); } return bit; };
  const raw = n => { let r = 0; while (n--) r = r * 2 + get(32768); return r; };
  const ctx = (k, t) => { const g = G[k] || (G[k] = [.5, .5]), c = C[k + "," + t] || (C[k + "," + t] = [0, 0]), pg = g[1] / (g[0] + g[1]), p = (c[1] + SHRINK * pg) / (c[0] + c[1] + SHRINK),
    v = get(Math.min(65500, Math.max(36, Math.floor(p * 65536)))); g[v]++; c[v]++; return v; };
  const arch = raw(3); if (!TB.arch[arch]) throw Error("未対応の音源です");
  const [D, eh, dh, el, dl, ek, dk, r, ch, cn, nph] = TB.arch[arch], sc = TB.rng.map(q => (raw(8) - 127) / 127 * q);
  const sp = { mean: [1, ch + cn], phase: [1, nph], f0_lin: [16, 3], dur_lin: [16, 2], base_dur: [1, 36], in_proj: [40, D], edw: [D, ek], ew1: [D, eh], ew2: [eh, D], ddw: [D, dk], dw1: [D, dh], dw2: [dh, D],
    gb_u: [(el + dl) * 2, r], gb_v: [r, D], pos: [4, D], out_v: [D, ch], out_n: [D, cn], dur_w: [D, 2], f0_h: [D, 3], f0_d: [1, D] };
  const M = { D, eh, dh, el, dl, ek, dk, r, ch, cn, nph, sc, bytes: d.length, params: 0 }; let t = 0;
  for (const n in sp) { const [R, S] = sp[n]; if (!R || !S) continue; const q = new Float64Array(R * S); M.params += R * S;
    if (raw(1)) { const st = 2 ** ((raw(6) - 40) / 4);
      for (let y = 0; y < R; y++) for (let z = 0; z < S; z++) { const o = y * S + z, nb = (z > 0 && q[o - 1] !== 0 ? 1 : 0) + (y > 0 && q[o - S] !== 0 ? 1 : 0);
        if (ctx(nb, t)) { const s = get(32768); let m = 1; while (m < 40 && ctx(3 + Math.min(m, 3), t)) m++; q[o] = s ? -m : m; } }
      for (let o = 0; o < q.length; o++) q[o] *= st; }
    M[n] = q; t++; }
  return M; }
// ---------- text -> phonemes ----------
const [A, I, U, E, O] = [8, 9, 10, 11, 12], CL = 36, NN = 35, VL = new Set([18, 20, 22, 25, 27, 32, 37, 38, 39, 40, 42, 44, 48, 49, 51]), FR = new Set([20, 37, 25, 32, 42, 48]);
const isV = i => i >= 8 && i <= 12, isU = i => i >= 13 && i <= 17, isB = i => (i >= 1 && i <= 3) || (i >= 5 && i <= 7), isM = i => i === 2 || (i >= 5 && i <= 7);
const YO = { "ャ": A, "ュ": U, "ョ": O }, V5 = { "ァ": A, "ィ": I, "ゥ": U, "ェ": E, "ォ": O }, PAL = { "キ": 40, "ギ": 41, "シ": 37, "ジ": 33, "チ": 38, "ヂ": 33, "ニ": 46, "ヒ": 42, "ビ": 43, "ピ": 44, "ミ": 45, "リ": 47 };
function two(h, s) { const y = YO[s], v = V5[s]; if (PAL[h] && (y || s === "ェ")) return [PAL[h], y || E];
  if (h === "フ") return v && v !== U ? [32, v] : y ? [48, y] : 0;
  if (h === "テ" || h === "デ") { const k = h === "デ" ? 1 : 0; return s === "ィ" ? [22 + k, I] : y ? [49 + k, y] : 0; }
  if (s === "ゥ" && (h === "ト" || h === "ド")) return [h === "ト" ? 22 : 23, U];
  if (h === "ウ" && (s === "ィ" || s === "ェ" || s === "ォ")) return [31, v];
  if ((h === "ヴ" || h === "ツ") && v && v !== U) return [h === "ヴ" ? 34 : 39, v];
  if (s === "ィ" && (h === "ス" || h === "ズ")) return [h === "ス" ? 20 : 21, I];
  if (h === "イ" && s === "ェ") return [29, E];
  if ((h === "ク" || h === "グ") && (v || s === "ヮ")) return [h === "ク" ? 51 : 52, v || A]; return 0; }
function moras(s) { const o = []; for (let i = 0; i < s.length; i++) { const t = i + 1 < s.length && two(s[i], s[i + 1]); if (t) { o.push(t); i++; continue; }
    if (s[i] === "ー") { const l = o.length ? o[o.length - 1] : null; if (l && l.length === 1 && l[0] === NN) o.push([NN]); else { const v = o.flat().reverse().find(isV); if (v) o.push([v]); } continue; }
    const c = s.charCodeAt(i) - 0x30A1; if (c >= 0 && c < 90) o.push(TB.c2[c] >= 0 ? [TB.c1[c], TB.c2[c]] : [TB.c1[c]]); } return o; }
function toIds(text) { // kana with optional ' (accent), / (phrase), _ (pause)
  const tail = text.trim().slice(-1), fin = /[?？]/.test(tail) ? 6 : /[!！]/.test(tail) ? 7 : /[。.]/.test(tail) ? 5 : 0, ph = []; let cur = "";
  const push = sep => { if (!cur) { if (ph.length && sep === 2) ph[ph.length - 1].sep = 2; return; } ph.push({ s: cur, sep }); cur = ""; };
  for (let c of text) { const k = c.charCodeAt(0); if (k >= 0x3041 && k <= 0x3096) c = String.fromCharCode(k + 0x60);
    if (/[\/ \u3000]/.test(c)) push(1); else if (/[_、,。.?？!！]/.test(c)) push(2); else if (c === "'" || /[ァ-ヺー]/.test(c)) cur += c; } push(0);
  const ms = []; for (const p of ph) { const at = p.s.indexOf("'"), pm = moras(p.s.replace(/'/g, "")), n = pm.length; if (!n) continue; let nu = at > 0 ? moras(p.s.slice(0, at)).length : n; if (nu >= n) nu = 0;
    pm.forEach((m, j) => ms.push({ m, hi: nu === 1 ? j === 0 : j > 0 && (nu === 0 || j < nu), brk: j === n - 1 ? p.sep : 0, fe: j === n - 1 && p.s.endsWith("'") })); }
  if (!ms.length) return null; ms[ms.length - 1].brk = 0; const ids = [1], pit = [0], dm = [];
  ms.forEach((m, j) => { const last = m.brk || j + 1 === ms.length, v = m.fe ? 3 : !m.hi ? 1 : !last && !ms[j + 1].hi ? 3 : 2; for (const p of m.m) { ids.push(p); pit.push(v); }
    if (m.brk) { ids.push(m.brk === 1 ? 3 : 5); pit.push(0); } }); if (fin) { ids.push(fin); pit.push(0); } ids.push(2); pit.push(0);
  let o0 = -1, ol = -1; ids.forEach((s, i) => { if (s === 3 || isM(s)) { const l = dm[dm.length - 1]; if (l && (l.af === 0 || l.af === 3)) l.af = s; } else if ((s >= 8 && s <= 17) || s === NN || s === CL) { dm.push({ o0, ol, e: i, p: pit[i], af: 0 }); o0 = ol = -1; } else if (s > 7) { if (o0 < 0) o0 = s; ol = s; } });
  const cand = m => (ids[m.e] === I || ids[m.e] === U) && VL.has(m.ol), can = k => { const m = dm[k], n = dm[k + 1]; return n && !isM(m.af) ? m.p !== 3 && ids[n.e] !== CL && VL.has(n.o0) : m.ol === 20 && ids[m.e] === U; }, done = [];
  for (let k = 0; k < dm.length;) { if (!cand(dm[k]) || done[k - 1] || !can(k)) { k++; continue; } if (dm[k + 1] && !isM(dm[k].af) && FR.has(dm[k + 1].o0) && cand(dm[k + 1]) && can(k + 1)) { done[k + 1] = 1; k += 2; continue; } done[k] = 1; k++; }
  dm.forEach((m, k) => { if (done[k]) ids[m.e] = ids[m.e] === I ? 14 : 15; }); return { ids, pit }; }
const ASP = new Set([20, 37, 25, 32, 38, 39, 22, 18, 27, 42, 40, 44, 49]);
function prosody(ids, pit) { const L = ids.length, F = ids.map(() => new Float64Array(16)), q = ids.includes(6) ? 1 : 0; let falls = 0, i = 0;
  while (i < L) { if (isB(ids[i])) { i++; continue; } const s = i; while (i < L && !isB(ids[i])) i++; const n = i - s; let f = 0;
    for (let k = s; k < i; k++) { F[k][6] = n > 1 ? (k - s) / (n - 1) : 0; F[k][7] = Math.exp(-(i - 1 - k) / 2); F[k][8] = Math.min(falls / 4, 1); if (f && pit[k] === 1) F[k][9] = 1; if (pit[k] === 3) f = 1; }
    if (f) falls++; if (i < L && ids[i] === 5) falls = Math.max(0, falls - 2); }
  for (let k = 0; k < L; k++) { const f = F[k], t = ids[k], n = k + 1 < L ? ids[k + 1] : 2; f[pit[k]] = 1; f[4] = k / Math.max(1, L - 1); f[5] = Math.exp(-(L - 1 - k) / 4); f[10] = q * (.2 + .8 * Math.exp(-(L - 1 - k) / 5));
    f[11] = isV(t) ? 1 : t === NN ? .5 : isU(t) || t === CL ? -.5 : isB(t) ? -1 : 0; if ((isV(t) || t === NN) && isM(n)) f[12] = 1; if (k >= L - 3 && !isM(t) && t !== 1) f[13] = 1; if (isM(t) || t === 1) f[14] = 1; f[15] = isU(t) || ASP.has(t) ? 1 : t === 21 || t === 33 || t === 34 ? .5 : 0; }
  return F; }
// ---------- network ----------
const mul = (X, T, n, W, m) => { const Y = new Float64Array(T * m); for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) { const x = X[t * n + i]; if (x) for (let j = 0; j < m; j++) Y[t * m + j] += x * W[i * m + j]; } return Y; };
const norm = (X, T, D) => { for (let t = 0; t < T; t++) { let s = 0; for (let i = 0; i < D; i++) s += X[t * D + i] ** 2; s = 1 / Math.sqrt(s / D + 1.2e-7); for (let i = 0; i < D; i++) X[t * D + i] *= s; } return X; };
function stack(M, h, T, H, ks, off, n, dw, w1, w2) { const D = M.D, nl = M.el + M.dl, gb = mul(M.gb_u, nl * 2, M.r, M.gb_v, D);
  for (let l = 0; l < n; l++) { const d = 1 << l % 3, r = norm(h.slice(), T, D), c = new Float64Array(T * D);
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) r[t * D + i] = r[t * D + i] * (1 + gb[(off + l) * D + i]) + gb[(nl + off + l) * D + i];
    for (let t = 0; t < T; t++) for (let k = 0; k < ks; k++) { const s = t + (k - (ks >> 1)) * d; if (s >= 0 && s < T) for (let i = 0; i < D; i++) c[t * D + i] += r[s * D + i] * dw[i * ks + k]; }
    const a = mul(c, T, D, w1, H); for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; const y = mul(a, T, H, w2, D); for (let i = 0; i < h.length; i++) h[i] += y[i]; } return norm(h, T, D); }
// ---------- DSP ----------
function fft(re, im, n, inv) { for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= n; len <<= 1) { const an = (inv ? 2 : -2) * PI / len, h = len >> 1; for (let k = 0; k < h; k++) { const c = Math.cos(an * k), s = Math.sin(an * k); for (let i = k; i < n; i += len) { const x = re[i + h] * c - im[i + h] * s, y = re[i + h] * s + im[i + h] * c; re[i + h] = re[i] - x; im[i + h] = im[i] - y; re[i] += x; im[i] += y; } } }
  if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; } }
function filt(src, J, spec, n, hop, ph, out) { const h = n >> 1, w = Float64Array.from({ length: n }, (_, i) => .5 - .5 * Math.cos(2 * PI * i / n)), acc = new Float64Array((J - 1) * hop + n), ws = new Float64Array(acc.length), cr = new Float64Array(n), ci = new Float64Array(n), xr = new Float64Array(n), xi = new Float64Array(n); let last = null;
  for (let j = 0; j < J; j++) { const lm = spec(j); if (lm !== last) { for (let k = 0; k <= h; k++) { cr[k] = Math.max(-14, Math.min(6, lm[k])); if (k && k < h) cr[n - k] = cr[k]; } ci.fill(0); fft(cr, ci, n, true); for (let k = 1; k < h; k++) { cr[k] *= 2; cr[n - k] = 0; } ci.fill(0);
      if (ph) for (let k = 0; k < ph.length; k++) { const v = ph[k] / (1 + (k + 1) / 4); cr[1 + k] -= v; cr[n - 1 - k] += v; } fft(cr, ci, n, false); last = lm; }
    for (let k = 0; k < n; k++) { const s = j * hop + k - h; xr[k] = s >= 0 && s < src.length ? src[s] * w[k] : 0; xi[k] = 0; } fft(xr, xi, n, false);
    for (let k = 0; k < n; k++) { const g = Math.exp(cr[k]), c = g * Math.cos(ci[k]), s = g * Math.sin(ci[k]), r = xr[k]; xr[k] = r * c - xi[k] * s; xi[k] = r * s + xi[k] * c; } fft(xr, xi, n, true);
    for (let k = 0; k < n; k++) { acc[j * hop + k] += xr[k] * w[k]; ws[j * hop + k] += w[k] * w[k]; } }
  for (let i = 0; i < out.length; i++) out[i] += acc[i + h] / Math.max(1e-12, ws[i + h]); }
const melcos = (n, B) => Array.from({ length: n }, (_, k) => Float64Array.from({ length: B }, (_, b) => Math.cos(k * PI * Math.log1p(12000 * b / (B - 1) / 700) / Math.log1p(12000 / 700))));
function synth(M, text, opt = {}) { const pr = toIds(text); return pr ? run(M, pr.ids, pr.pit, opt) : new Float32Array(0); }
function run(M, ids, pit, { speed = 1, pitch = 0, trace = null } = {}) { const L = ids.length, { D, sc, ch, cn } = M, F = prosody(ids, pit), X = new Float64Array(L * 40), P = new Float64Array(L * 16);
  ids.forEach((t, i) => { X.set(TB.art[t], i * 40); X.set(F[i], i * 40 + 24); P.set(F[i], i * 16); });
  const h = stack(M, norm(mul(X, L, 40, M.in_proj, D), L, D), L, M.eh || M.dh, M.ek, 0, M.el, M.edw, M.ew1 || M.dw1, M.ew2 || M.dw2), dw = mul(h, L, D, M.dur_w, 2), dl = mul(P, L, 16, M.dur_lin, 2);
  const dur = ids.map((t, i) => { const d0 = M.base_dur[TB.b0[t]] + (TB.d1[t] >= 0 ? M.base_dur[TB.d1[t]] : 0) + sc[0] + dw[i * 2] + dl[i * 2], d1 = sc[1] + dw[i * 2 + 1] + dl[i * 2 + 1]; return t <= 2 || t === 4 || t >= 8 || d1 > 0 ? Math.max(1, Math.round(Math.expm1(Math.max(0, Math.min(6, d0))) / speed)) : 0; });
  const T = dur.reduce((a, b) => a + b, 0); if (!(T < 7000)) throw Error("壊れすぎて声になりません");
  const fq = mul(P, L, 16, M.f0_lin, 3), fh = mul(h, L, D, M.f0_h, 3), hd = new Float64Array(T * D), mac = new Float64Array(T); let c = 0;
  for (let i = 0; i < L; i++) for (let o = 0; o < dur[i]; o++, c++) { const d = dur[i], r = (o + .5) / d, s = 1 - r, xp = [r, s, Math.log1p(d) * .25, Math.min(o, d - 1 - o, 8) * .125]; for (let k = 0; k < D; k++) { let v = h[i * D + k]; for (let q = 0; q < 4; q++) v += xp[q] * M.pos[q * D + k]; hd[c * D + k] = v; }
    const f = k => fq[i * 3 + k] + fh[i * 3 + k]; mac[c] = s * s * f(0) + 2 * r * s * f(1) + r * r * f(2); }
  const z = stack(M, norm(hd, T, D), T, M.dh, M.dk, M.el, M.dl, M.ddw, M.dw1, M.dw2), sp = x => Math.max(.15, Math.min(5, Math.log1p(Math.exp(x)))), tf = sp(sc[3]), tb = sp(sc[4]), ker = Array.from({ length: 11 }, (_, k) => k < 5 ? Math.exp(-(5 - k) / tf) : k > 5 ? Math.exp(-(k - 5) / tb) : 1), ks = ker.reduce((a, b) => a + b);
  const lf = new Float64Array(T); for (let t = 0; t < T; t++) { let v = sc[2] + pitch * Math.LN2 / 12; for (let k = 0; k < 11; k++) { const s = t + k - 5; if (s >= 0 && s < T) v += mac[s] * ker[k] / ks; } for (let k = 0; k < D; k++) v += z[t * D + k] * M.f0_d[k]; lf[t] = Math.log(Math.max(50, Math.min(1100, 200 * Math.exp(v)))); }
  const ov = mul(z, T, D, M.out_v, ch), on = mul(z, T, D, M.out_n, cn), Bh = melcos(ch, 257), Bn = melcos(cn, 129), sv = [], sn = [];
  for (let t = 0; t < T; t++) { const v = new Float64Array(257), n = new Float64Array(129); for (let k = 0; k < ch; k++) { const g = (ov[t * ch + k] + M.mean[k]) * (k ? 1.5 / (1 + .25 * k) : 3); for (let b = 0; b < 257; b++) v[b] += g * Bh[k][b]; }
    for (let k = 0; k < cn; k++) { const g = (on[t * cn + k] + M.mean[ch + k]) * (k ? 1.2 / (1 + .28 * k) : 2.5); for (let b = 0; b < 129; b++) n[b] += g * Bn[k][b]; } for (let b = 0; b < 129; b++) n[b] += sc[5] * v[b * 2]; sv.push(v); sn.push(n); }
  if (trace) Object.assign(trace, { ids, dur });
  const N = T * HOP, pul = new Float64Array(N), noi = new Float64Array(N), out = new Float64Array(N); let p = 0, sd = 1234567;
  for (let i = 0; i < N; i++) { const t = i / HOP | 0, f = Math.exp(lf[t] + (lf[Math.min(T - 1, t + 1)] - lf[t]) * (i % HOP) / HOP); p += f / SR; p -= Math.floor(p); const th = 2 * PI * p, H = Math.max(1, .47 * SR / f), nh = Math.floor(H), d = 2 * Math.sin(th / 2);
    pul[i] = ((Math.abs(d) < 1e-6 ? nh : Math.sin((nh + .5) * th) / d - .5) + (H - nh) * Math.cos((nh + 1) * th)) * Math.sqrt(2 / H); }
  const rnd = () => { sd = sd + 0x6D2B79F5 | 0; let t = Math.imul(sd ^ sd >>> 15, 1 | sd); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / U32; };
  for (let i = 0; i < N; i++) noi[i] = Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * PI * rnd());
  const avg = new Float64Array(257); let tick = [avg, new Float64Array(257)];
  filt(pul, (N >> 7) + 3, j => { j = Math.min(j, 2 * T - 1); const a = sv[j >> 1], b = sv[Math.min(T - 1, j + 1 >> 1)]; tick.reverse(); const o = tick[0]; for (let k = 0; k < 257; k++) o[k] = .5 * (a[k] + b[k]); return o; }, 512, 128, M.phase, out);
  filt(noi, (N >> 6) + 3, j => sn[Math.min(j, 4 * T - 1) >> 2], 256, 64, null, out);
  const a = Math.max(1, dur[0] * 64), b = Math.max(1, dur[L - 1] * 64), cl = v => .5 - .5 * Math.cos(PI * Math.max(0, Math.min(1, v))); for (let i = 0; i < N; i++) out[i] *= cl((i - a) / a) * cl((N - b - i) / b);
  const db = []; for (let i = 0; i + 480 <= N; i += 480) { let s = 0; for (let k = 0; k < 480; k++) s += out[i + k] ** 2; db.push(10 * Math.log10(s / 480 + 1e-10)); } const top = Math.max(...db), ld = db.filter(v => v > top - 25); let g = Math.min(2.5, Math.max(.5, 10 ** ((-18 - ld.reduce((x, y) => x + y, 0) / ld.length) / 20))), pk = 0;
  for (let i = 0; i < N; i++) pk = Math.max(pk, Math.abs(out[i] * g)); if (pk > .97) g *= .97 / pk; return Float32Array.from(out, v => v * g); }
return { decodeVoice, synth }; })();

// StackChan: expose as an ES module.
export default Tsubu;
