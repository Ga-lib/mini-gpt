// Checks that the JavaScript model gives the same answer as PyTorch.
// Run: node demo/check.mjs
import { readFileSync } from "node:fs";
import { GPT } from "./gpt.js";

const meta = JSON.parse(readFileSync(new URL("model.json", import.meta.url)));
const bin = readFileSync(new URL("model.bin", import.meta.url));
const model = new GPT(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));

const logits = model.read(meta.check.ids);
const worst = Math.max(...meta.check.logits.map((v, i) => Math.abs(v - logits[i])));
const start = performance.now();
for (let i = 0; i < 50; i++) model.next(1);
console.log(`biggest difference ${worst.toExponential(1)}, ${((performance.now() - start) / 50).toFixed(1)} ms per character`);
if (!(worst < 1e-3)) process.exit(1);
