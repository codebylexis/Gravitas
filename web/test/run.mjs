// Runs the WebGPU tests in headless Chrome. Needs Node 22 or newer and Chrome or Chromium.
//
//   node web/test/run.mjs                           tests
//   node web/test/run.mjs benchmark 10000 100000    milliseconds per step for each count
//
// Set CHROME to the path of the browser if it is not found. Exits with 77 without WebGPU.

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wgsl": "text/plain" };

const server = createServer(async (request, response) => {
  try {
    const path = normalize(new URL(request.url, "http://localhost").pathname);
    const body = path === "/blank" ? "<!doctype html>" : await readFile(join(ROOT, path.endsWith("/") ? path + "index.html" : path));
    response.writeHead(200, { "Content-Type": TYPES[extname(path)] ?? "text/html" }).end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = [
  process.env.CHROME, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
].find((path) => path && existsSync(path));
if (!browser) {
  console.log("skipped: Chrome was not found");
  process.exit(77);
}
const profile = await mkdtemp(join(tmpdir(), "gravitas-"));
const chrome = spawn(browser, [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
  "--enable-unsafe-webgpu", ...(process.env.CHROME_FLAGS?.split(" ") ?? []), "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });

// Minimal client for the Chrome DevTools protocol
const endpoint = await new Promise((resolve, reject) => {
  let log = "";
  chrome.stderr.on("data", (data) => {
    log += data;
    const match = log.match(/ws:\/\/[^\s]+/);
    if (match) resolve(match[0]);
  });
  chrome.on("exit", () => reject(new Error(`Chrome closed: ${log}`)));
});
const socket = new WebSocket(endpoint);
await new Promise((resolve) => socket.addEventListener("open", resolve));
let nextId = 1;
const pending = new Map();
socket.addEventListener("message", ({ data }) => {
  const message = JSON.parse(data);
  pending.get(message.id)?.(message);
  pending.delete(message.id);
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, ({ result, error }) => (error ? reject(new Error(error.message)) : resolve(result)));
  socket.send(JSON.stringify({ id, method, params, sessionId }));
});

let exitCode = 1;
try {
  const { targetId } = await send("Target.createTarget", { url: `${origin}/blank` });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  // Until the page has loaded, scripts would run in the empty document it replaces
  const isLoaded = async () => (await send("Runtime.evaluate", {
    expression: `location.origin === "${origin}" && document.readyState === "complete"`,
  }, sessionId)).result.value;
  while (!(await isLoaded())) await new Promise((resolve) => setTimeout(resolve, 20));

  const [command, ...counts] = process.argv.slice(2);
  const call = command === "benchmark" ? `runBenchmark(${JSON.stringify(counts.map(Number))})` : "runTests()";
  const { result, exceptionDetails } = await send("Runtime.evaluate", {
    expression: `import("${origin}/test/tests.js").then((tests) => tests.${call})`, awaitPromise: true, returnByValue: true,
  }, sessionId);
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);

  const report = result.value;
  if (report.skipped) {
    console.log(`skipped: ${report.skipped}`);
    exitCode = 77;
  } else if (report.times) {
    console.log(`GPU: ${report.gpu}`);
    for (const [n, time] of Object.entries(report.times)) console.log(`${n} ${time.toFixed(2)}`);
    exitCode = 0;
  } else {
    console.log(`GPU: ${report.gpu}${report.fallback ? " (software)" : ""}`);
    for (const { ok, text } of report.results) console.log(`${ok ? "ok  " : "FAIL"}  ${text}`);
    exitCode = report.results.every(({ ok }) => ok) ? 0 : 1;
  }
} catch (error) {
  console.error(error.message);
}
const closed = new Promise((resolve) => chrome.on("exit", resolve));
chrome.kill();
await closed;
await rm(profile, { recursive: true, force: true, maxRetries: 5 });
process.exit(exitCode);
