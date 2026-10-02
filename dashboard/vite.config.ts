import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  server: {
    proxy: {
      "/api/training": {
        target: process.env.TRAJECTORY_API || "http://127.0.0.1:8787",
        changeOrigin: true,
      },
    },
  },
  preview: { proxy: {} },
  build: {
    rollupOptions: {
      output: {
        manualChunks: { charts: ["recharts"] },
      },
    },
  },
  test: { include: ["tests/**/*.test.ts"], environment: "node" },
});
