/// <reference types="vite/client" />
import { describe, expect, it } from "vitest";

const textModules = import.meta.glob(
  ["../**/*.{ts,tsx,css}", "../../index.html", "../../paper/index.html", "../../playground/index.html"],
  { query: "?raw", import: "default", eager: true }
) as Record<string, string>;

describe("Showcase and paper copy hygiene", () => {
  const entries = Object.entries(textModules).filter(
    ([path]) => !path.endsWith("/copyHygiene.test.ts")
  );

  it("loads source and HTML files for inspection", () => {
    expect(entries.length).toBeGreaterThan(10);
  });

  it("links to explicit nested HTML files on the static Space", () => {
    const links = entries.flatMap(([, source]) =>
      [...source.matchAll(/href:\s*"([^"]+)"|href="([^"]+)"/g)].map(match => match[1] ?? match[2])
    ).filter(link => /^\.\.?\/(paper|playground)\//.test(link));
    expect(links.length).toBeGreaterThan(0);
    for (const link of links) expect(link.split("#")[0]).toMatch(/\/index\.html$/);
  });

  it("contains zero em-dashes across UI, showcase, and paper files", () => {
    const offenders = entries
      .filter(([, content]) => content.includes("\u2014"))
      .map(([path]) => path);
    expect(offenders).toEqual([]);
  });

  it("contains zero deprecated lovable references", () => {
    const forbidden = new RegExp("lov" + "able", "i");
    const offenders = entries
      .filter(([, content]) => forbidden.test(content))
      .map(([path]) => path);
    expect(offenders).toEqual([]);
  });
});
