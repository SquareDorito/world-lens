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

// 2. Ensure Platformer ONNX models + static JSON data exist
const sentinel = path.join(modelsDir, "world_model_traced.onnx");
if (!fs.existsSync(sentinel)) {
  const url =
    process.env.WORLD_LENS_ASSETS_URL ||
    "https://github.com/SquareDorito/world-lens/releases/download/latest-weights/web_onnx_assets.tar.gz";
  console.log(`[prepare-assets] Downloading Platformer ONNX bundle from ${url} ...`);
  fs.mkdirSync(publicDir, { recursive: true });
  execSync(`curl -fsSL "${url}" | tar -xz -C "${publicDir}"`, { stdio: "inherit" });
  console.log("[prepare-assets] Extracted Platformer ONNX models and static data.");
}

// 3. Optional: also pull Mario Kart ONNX bundle if published to GitHub Release
const kartSentinel = path.join(modelsDir, "kart", "world_model_traced.onnx");
if (!fs.existsSync(kartSentinel)) {
  const kartUrl =
    process.env.WORLD_LENS_KART_ASSETS_URL ||
    "https://github.com/SquareDorito/world-lens/releases/download/latest-weights/web_kart_onnx_assets.tar.gz";
  try {
    console.log(`[prepare-assets] Checking for Mario Kart ONNX bundle at ${kartUrl} ...`);
    execSync(`curl -fsSL "${kartUrl}" | tar -xz -C "${publicDir}"`, { stdio: "inherit" });
    console.log("[prepare-assets] Extracted Mario Kart ONNX models and static data.");
  } catch {
    console.log("[prepare-assets] Mario Kart ONNX bundle not published yet (skipping cleanly).");
  }
}
