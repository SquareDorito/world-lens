import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";

const webRoot = path.resolve(import.meta.dirname, "..");
const publicDir = path.join(webRoot, "public");
const modelsDir = path.join(publicDir, "models");
const ortDir = path.join(publicDir, "ort");
const ortSrcDir = path.join(webRoot, "node_modules", "onnxruntime-web", "dist");

// 1. Ensure self-hosted pure-WASM ONNX Runtime files exist in public/ort/
fs.mkdirSync(ortDir, { recursive: true });
for (const fname of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  const dest = path.join(ortDir, fname);
  if (!fs.existsSync(dest)) {
    fs.copyFileSync(path.join(ortSrcDir, fname), dest);
    console.log(`[prepare-assets] Copied ${fname} -> public/ort/`);
  }
}

// 2. Ensure ONNX models + static JSON data exist (auto-fetch from GitHub Release in CI/Vercel Git builds)
const sentinel = path.join(modelsDir, "world_model_traced.onnx");
if (!fs.existsSync(sentinel)) {
  const url =
    process.env.WORLD_LENS_ASSETS_URL ||
    "https://github.com/SquareDorito/world-lens/releases/download/latest-weights/web_onnx_assets.tar.gz";
  console.log(`[prepare-assets] Downloading ONNX bundle from ${url} ...`);
  fs.mkdirSync(publicDir, { recursive: true });
  execSync(`curl -fsSL "${url}" | tar -xz -C "${publicDir}"`, { stdio: "inherit" });
  console.log("[prepare-assets] Extracted ONNX models and static probe/weight-diff data.");
}
