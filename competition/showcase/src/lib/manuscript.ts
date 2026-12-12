import MarkdownIt from "markdown-it";

export type Chapter = {
  id: string;
  title: string;
  level: number;
  html: string;
};

export function renderManuscript(markdown: string): Chapter[] {
  const parser = new MarkdownIt({ html: false });
  parser.renderer.rules.table_open = () =>
    '<div class="paper-table" role="region" aria-label="Results table" tabindex="0"><table class="booktabs">';
  parser.renderer.rules.table_close = () => "</table></div>";
  const tokens = parser.parse(markdown, {});
  const headings = tokens.flatMap((token, i) =>
    token.type === "heading_open" ? [i] : []
  );
  if (!headings.length || tokens[0].tag !== "h1") throw new Error("Missing article title");
  const ids = new Set<string>();
  return headings.map((start, i) => {
    const title = tokens[start + 1].content;
    const id = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    if (ids.has(id)) throw new Error("Duplicate heading " + title);
    ids.add(id);
    const section = tokens.slice(start + 3, headings[i + 1]);
    const html = parser.renderer.render(section, parser.options, {});
    return { id, title, level: Number(tokens[start].tag.slice(1)), html };
  });
}
