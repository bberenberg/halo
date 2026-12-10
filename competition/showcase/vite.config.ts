import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const rootDir = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      input: {
        main: resolve(rootDir, "index.html"),
        paper: resolve(rootDir, "paper/index.html"),
        playground: resolve(rootDir, "playground/index.html"),
      },
      output: {
        manualChunks: {
          recharts: ["recharts"],
        },
      },
    },
  },
});
