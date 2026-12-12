import { readFileSync } from "node:fs";
import { renderManuscript } from "./src/lib/manuscript";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const rootDir = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  base: "./",
  plugins: [
    react(),
    tailwindcss(),
    {
      name: "banana-writeup",
      resolveId(id) {
        if (id === "virtual:banana-writeup") return "\0" + id;
      },
      load(id) {
        if (id !== "\0virtual:banana-writeup") return;
        const source = resolve(rootDir, "../WRITEUP_DRAFT.md");
        this.addWatchFile(source);
        const chapters = renderManuscript(readFileSync(source, "utf8"));
        return "export default " + JSON.stringify(chapters);
      },
    },
  ],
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
