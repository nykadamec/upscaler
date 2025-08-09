import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  experimental: {
    // Ensure ESM packages like transformers.js are transpiled if needed
    // (harmless if not needed)
    turbo: {
      resolveAlias: {
        // Workaround for onnxruntime-web ESM resolution in some setups
        "onnxruntime-web/webgpu": "onnxruntime-web/webgpu",
      },
    },
  },
};

export default nextConfig;
