// The same GPT as model.py, written in plain JavaScript.
// It remembers the keys and values of older characters (a "KV cache"),
// so each new character needs only one pass.

export function loadWeights(meta, buffer) {
  const w = {};
  let at = 0;
  for (const { name, shape, rows } of meta.tensors) {
    const size = shape.reduce((a, b) => a * b, 1);
    const cols = size / rows;
    const scale = new Float32Array(buffer, at, rows);
    at += rows * 4;
    const q = new Int8Array(buffer, at, size);
    at += size + ((4 - (size % 4)) % 4);
    const t = new Float32Array(size);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) t[r * cols + c] = q[r * cols + c] * scale[r];
    w[name] = t;
  }
  return w;
}

function linear(x, weight, bias, outSize) {
  const n = x.length;
  const y = new Float32Array(outSize);
  for (let o = 0; o < outSize; o++) {
    let sum = bias ? bias[o] : 0;
    const row = o * n;
    for (let i = 0; i < n; i++) sum += weight[row + i] * x[i];
    y[o] = sum;
  }
  return y;
}

function layerNorm(x, weight, bias) {
  const n = x.length;
  let mean = 0, variance = 0;
  for (const v of x) mean += v / n;
  for (const v of x) variance += (v - mean) ** 2 / n;
  const d = Math.sqrt(variance + 1e-5);
  return x.map((v, i) => ((v - mean) / d) * weight[i] + bias[i]);
}

function softmax(x) {
  const max = x.reduce((a, b) => Math.max(a, b), -Infinity);
  const e = x.map((v) => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

export class GPT {
  constructor(meta, buffer) {
    this.cfg = meta.config;
    this.w = loadWeights(meta, buffer);
    this.reset();
  }

  reset() {
    this.pos = 0;
    const { n_layer, block_size, n_embd } = this.cfg;
    this.cache = Array.from({ length: n_layer }, () => ({
      k: new Float32Array(block_size * n_embd),
      v: new Float32Array(block_size * n_embd),
    }));
  }

  attention(x, layer) {
    const { n_embd: C, n_head: H } = this.cfg;
    const size = C / H, t = this.pos, { k, v } = this.cache[layer];
    const name = `blocks.${layer}.attn.`;
    const qkv = linear(x, this.w[name + "qkv.weight"], null, 3 * C);
    k.set(qkv.subarray(C, 2 * C), t * C);
    v.set(qkv.subarray(2 * C), t * C);
    const out = new Float32Array(C);
    for (let h = 0; h < H; h++) {
      const o = h * size;
      const scores = new Float32Array(t + 1);
      for (let p = 0; p <= t; p++) {
        let dot = 0;
        for (let i = 0; i < size; i++) dot += qkv[o + i] * k[p * C + o + i];
        scores[p] = dot / Math.sqrt(size);
      }
      const weights = softmax(scores);
      for (let p = 0; p <= t; p++)
        for (let i = 0; i < size; i++) out[o + i] += weights[p] * v[p * C + o + i];
    }
    return linear(out, this.w[name + "proj.weight"], this.w[name + "proj.bias"], C);
  }

  // Give the model one character number. Returns a score for every possible next one.
  next(id) {
    const w = this.w, { n_embd: C, n_layer, vocab_size } = this.cfg;
    let x = new Float32Array(C);
    for (let i = 0; i < C; i++)
      x[i] = w["tok_emb.weight"][id * C + i] + w["pos_emb.weight"][this.pos * C + i];
    for (let l = 0; l < n_layer; l++) {
      const b = `blocks.${l}.`;
      const a = this.attention(layerNorm(x, w[b + "ln1.weight"], w[b + "ln1.bias"]), l);
      x = x.map((v, i) => v + a[i]);
      let f = layerNorm(x, w[b + "ln2.weight"], w[b + "ln2.bias"]);
      f = linear(f, w[b + "ffwd.0.weight"], w[b + "ffwd.0.bias"], 4 * C).map((v) => Math.max(0, v));
      f = linear(f, w[b + "ffwd.2.weight"], w[b + "ffwd.2.bias"], C);
      x = x.map((v, i) => v + f[i]);
    }
    this.pos++;
    return linear(layerNorm(x, w["ln.weight"], w["ln.bias"]), w["head.weight"], w["head.bias"], vocab_size);
  }

  // Read a list of characters from the start. Returns the scores after the last one.
  read(ids) {
    this.reset();
    let logits;
    for (const id of ids.slice(-this.cfg.block_size)) logits = this.next(id);
    return logits;
  }

  get full() {
    return this.pos >= this.cfg.block_size;
  }
}

export function sample(logits, temperature) {
  const p = softmax(logits.map((v) => v / temperature));
  let r = Math.random();
  for (let i = 0; i < p.length; i++) if ((r -= p[i]) < 0) return i;
  return p.length - 1;
}
