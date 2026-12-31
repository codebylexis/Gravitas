import { singleGalaxy, collidingGalaxies, SQUARED_SOFTENING } from "./galaxy.js";
import { Renderer } from "./renderer.js";
import { Simulation } from "./simulation.js";

const element = (id) => document.getElementById(id);
const canvas = element("canvas"), message = element("message"), status = element("status");
const SCENES = { collision: { create: collidingGalaxies, distance: 13 }, galaxy: { create: singleGalaxy, distance: 7 } };

function fail(text) {
  message.textContent = text;
  message.hidden = false;
}

async function start() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    fail("This page needs WebGPU, which this browser does not provide. Try a current version of Chrome, Edge or Safari.");
    return;
  }
  const device = await adapter.requestDevice();
  let failed = false;
  device.lost.then(({ message }) => { failed = true; fail(`The GPU stopped responding. Reload the page to try again. ${message}`); });
  device.addEventListener("uncapturederror", ({ error }) => { failed = true; fail(`GPU error: ${error.message}`); });

  const renderer = await Renderer.create(device, canvas);
  let simulation, paused = false, loading = false;

  async function load() {
    if (loading) return;
    loading = true;
    message.textContent = "Creating the galaxies…";
    message.hidden = false;
    await new Promise((resolve) => setTimeout(resolve, 30)); // lets the browser show the message
    const scene = SCENES[element("scene").value];
    const state = scene.create(Number(element("count").value), Math.floor(Math.random() * 1e9));
    const next = await Simulation.create(device, { ...state, theta: 0.8, squaredSoftening: SQUARED_SOFTENING, timeStep: 0.003 });
    simulation?.destroy();
    simulation = next;
    renderer.setSimulation(simulation);
    renderer.distance = scene.distance;
    message.hidden = true;
    loading = false;
  }

  element("scene").addEventListener("change", load);
  element("count").addEventListener("change", load);
  element("restart").addEventListener("click", load);
  const togglePause = () => {
    paused = !paused;
    element("pause").textContent = paused ? "Resume" : "Pause";
  };
  element("pause").addEventListener("click", togglePause);
  addEventListener("keydown", (event) => {
    // On a focused control, Space already does something else
    if (event.code === "Space" && event.target === document.body) togglePause();
  });

  let dragging = false;
  canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("pointercancel", () => { dragging = false; });
  canvas.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    renderer.yaw -= event.movementX * 0.005;
    renderer.pitch = Math.min(Math.max(renderer.pitch + event.movementY * 0.005, -1.55), 1.55);
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    renderer.distance = Math.min(Math.max(renderer.distance * Math.exp(event.deltaY * 0.001), 1), 100);
  }, { passive: false });

  await load();
  let frames = 0, since = performance.now();
  while (!failed) {
    await new Promise(requestAnimationFrame);
    if (loading) continue;
    if (!paused) simulation.step();
    renderer.draw();
    // Without waiting, slow GPUs would pile up frames and the page would stop responding
    await device.queue.onSubmittedWorkDone();

    frames++;
    const now = performance.now();
    if (now - since > 500) {
      status.textContent = `${Math.round((1000 * frames) / (now - since))} frames per second`;
      frames = 0;
      since = now;
    }
  }
}

start().catch((error) => fail(error.message));
