#!/usr/bin/env node
/**
 * Build the static viewer site into site/.
 *
 * The repository's shareable web artifacts are the self-contained
 * Gaussian-splat viewer pages built by 3d/viewer/build_standalone.py
 * (three.js + Spark embedded as base64, splat embedded or fetched from
 * its usual URLs). This script assembles them, unchanged, into a single
 * deployable folder with an index page, so the site can be served as-is.
 *
 * Output: site/
 *   index.html                     gallery page linking the viewers
 *   lighthouse.html                Brush lighthouse splat viewer
 *   zanjic-green-demo.html         Zanjic Church GREEN training demo
 *   zanjic-green-demo-densify.html Zanjic Church densified demo
 */
import { copyFileSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "site");

const pages = [
  {
    from: "3d/brush-lighthouse/viewer.html",
    to: "lighthouse.html",
    title: "Brush lighthouse",
    subtitle: "Gaussian splat, Brush 0.3.0 (30,000 steps)",
  },
  {
    from: "3d/zanjic-church/demos/zanjic_green_demo.html",
    to: "zanjic-green-demo.html",
    title: "Zanjic Church — GREEN demo",
    subtitle: "Procedural reconstruction, phone-proven viewer",
  },
  {
    from: "3d/zanjic-church/demos/zanjic_green_demo_densify.html",
    to: "zanjic-green-demo-densify.html",
    title: "Zanjic Church — densified demo",
    subtitle: "Densified procedural reconstruction",
  },
];

function escapeHtml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function indexHtml(pages) {
  const cards = pages
    .map(
      (p) => `    <a class="card" href="${escapeHtml(p.to)}">
      <h2>${escapeHtml(p.title)}</h2>
      <p>${escapeHtml(p.subtitle)}</p>
    </a>`,
    )
    .join("\n");
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gaussian splat viewers</title>
<style>
  html, body { margin: 0; min-height: 100%; background: #0b1a26; color: #e8eef4;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 640px; margin: 0 auto; padding: 48px 20px; }
  h1 { font-size: 1.4rem; margin: 0 0 8px; }
  .lede { color: #9fb3c4; margin: 0 0 32px; }
  .card { display: block; padding: 18px 20px; margin-bottom: 14px;
    border: 1px solid #23405a; border-radius: 10px; text-decoration: none;
    color: inherit; background: #10222f; }
  .card:hover { border-color: #3f7ca8; }
  .card h2 { font-size: 1.05rem; margin: 0 0 4px; }
  .card p { margin: 0; color: #9fb3c4; font-size: 0.9rem; }
</style>
</head>
<body>
<main>
  <h1>Gaussian splat viewers</h1>
  <p class="lede">Standalone viewers built by <code>3d/viewer/build_standalone.py</code>.</p>
${cards}
</main>
</body>
</html>
`;
}

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const p of pages) {
  copyFileSync(join(root, p.from), join(out, p.to));
}
writeFileSync(join(out, "index.html"), indexHtml(pages));
console.log(`site: wrote index.html and ${pages.length} viewer page(s) to ${out}`);
