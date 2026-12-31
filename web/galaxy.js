// Initial conditions: disk galaxies in equilibrium with a dark matter halo. This is a port of
// src/Galaxy/Galaxy.cpp, which explains the method.

export const KIND = { star: 0, companionStar: 1, bulgeStar: 2, darkMatter: 3 };
export const SQUARED_SOFTENING = 0.0025;
const TOTAL_MASS = 125;

const DISK = { mass: 0.15, scale: 0.5, height: 0.1, edge: 2.5 };
const BULGE = { mass: 0.03, scale: 0.1, edge: 1.5, particles: 0.05 };
const HALO = { mass: 0.82, scale: 2, edge: 10, particles: 0.5 };
const TOOMRE_Q = 1.5;

// Small seeded generator (mulberry32), so that a seed always gives the same galaxy
function createRandom(seed) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  return { uniform, normal };
}

// Functions of the radius are sampled at logarithmic intervals
const SIZE = 512, FIRST = 1e-3, LOG_STEP = Math.log(HALO.edge / FIRST) / (SIZE - 1);
const RADII = Array.from({ length: SIZE }, (_, i) => FIRST * Math.exp(LOG_STEP * i));

function lookUp(table, r) {
  const position = Math.log(Math.max(r, FIRST) / FIRST) / LOG_STEP;
  const i = Math.min(Math.floor(position), SIZE - 2);
  return table[i] + (table[i + 1] - table[i]) * Math.min(position - i, 1);
}

// Hernquist sphere, cut off at its edge
const fractionAtEdge = (s) => (s.edge / (s.edge + s.scale)) ** 2;
const massInside = (s, r) => (r >= s.edge ? s.mass : (s.mass * (r / (r + s.scale)) ** 2) / fractionAtEdge(s));
const density = (s, r) => (r >= s.edge ? 0 : 1 / (r * (r + s.scale) ** 3));

const surfaceDensity = (r) => (DISK.mass / (2 * Math.PI * DISK.scale ** 2)) * Math.exp(-r / DISK.scale);

function diskGravity(r) {
  const rings = 200, sectors = 96, step = DISK.edge / rings, softening = SQUARED_SOFTENING + DISK.height ** 2;
  let sum = 0;
  for (let i = 0; i < rings; i++) {
    const ring = (i + 0.5) * step;
    let ringSum = 0;
    for (let j = 0; j < sectors; j++) {
      const x = r - ring * Math.cos(((j + 0.5) * Math.PI) / sectors);
      ringSum += x / (r * r + ring * ring - 2 * r * (r - x) + softening) ** 1.5;
    }
    sum += surfaceDensity(ring) * ring * ringSum;
  }
  return (sum * step * 2 * Math.PI) / sectors;
}

// Everything is computed for a galaxy of mass 1. Speeds grow with the square root of the mass.
function createModel() {
  const softened = (enclosed, r) => (enclosed * r) / (r * r + SQUARED_SOFTENING) ** 1.5;
  const spheres = RADII.map((r) => softened(massInside(HALO, r) + massInside(BULGE, r), r));
  const gravity = RADII.map((r, i) => {
    const x = r / DISK.scale;
    return spheres[i] + softened(DISK.mass * (1 - (1 + x) * Math.exp(-x)), r);
  });
  const circularSpeed = RADII.map((r, i) => Math.sqrt(Math.max(r * (spheres[i] + diskGravity(r)), 0)));

  const escapeSpeed = new Array(SIZE);
  for (let i = SIZE - 1, potential = -1 / HALO.edge; i >= 0; i--) {
    escapeSpeed[i] = Math.sqrt(-2 * potential);
    if (i > 0) potential -= 0.5 * (gravity[i] + gravity[i - 1]) * (RADII[i] - RADII[i - 1]);
  }

  const squaredOmega = RADII.map((r, i) => (circularSpeed[i] / r) ** 2);
  const epicyclic = RADII.map((_, i) => {
    const before = Math.max(i - 1, 0), after = Math.min(i + 1, SIZE - 1);
    const slope = (squaredOmega[after] - squaredOmega[before]) / ((after - before) * LOG_STEP);
    return Math.sqrt(Math.max(slope + 4 * squaredOmega[i], squaredOmega[i]));
  });
  return { gravity, circularSpeed, escapeSpeed, epicyclic };
}

function jeansDispersion(model, sphere) {
  const dispersion = new Array(SIZE).fill(0);
  for (let i = SIZE - 2, pressure = 0; i >= 0; i--) {
    const here = density(sphere, RADII[i]), next = density(sphere, RADII[i + 1]);
    pressure += 0.5 * (RADII[i + 1] - RADII[i]) * (here * model.gravity[i] + next * model.gravity[i + 1]);
    if (here > 0) dispersion[i] = Math.sqrt(pressure / here);
  }
  return dispersion;
}

function boundVelocity(escapeSpeed, draw) {
  let velocity;
  for (let attempt = 0; attempt < 100; attempt++) {
    velocity = draw();
    if (Math.hypot(...velocity) < 0.95 * escapeSpeed) return velocity;
  }
  const scale = (0.95 * escapeSpeed) / Math.hypot(...velocity);
  return velocity.map((v) => v * scale);
}

function createGalaxy(count, mass, random) {
  const model = createModel(), { uniform, normal } = random, particles = [];
  const speedScale = Math.sqrt(mass);

  const addSphere = (sphere, number, kind) => {
    const dispersion = jeansDispersion(model, sphere), first = particles.length;
    let expected = 0, actual = 0;
    for (let i = 0; i < number; i++) {
      const root = Math.sqrt(uniform() * fractionAtEdge(sphere));
      const r = (sphere.scale * root) / (1 - root), sigma = lookUp(dispersion, r);
      const z = 2 * uniform() - 1, angle = 2 * Math.PI * uniform(), planar = Math.sqrt(1 - z * z);
      const velocity = boundVelocity(lookUp(model.escapeSpeed, r), () => [sigma * normal(), sigma * normal(), sigma * normal()]);
      expected += 3 * sigma * sigma;
      actual += velocity[0] ** 2 + velocity[1] ** 2 + velocity[2] ** 2;
      particles.push({
        position: [r * planar * Math.cos(angle), r * planar * Math.sin(angle), r * z],
        velocity, mass: (mass * sphere.mass) / number, kind,
      });
    }
    const correction = Math.min(Math.sqrt(expected / actual), 1.05);
    for (let i = first; i < particles.length; i++) particles[i].velocity = particles[i].velocity.map((v) => v * correction);
  };

  const haloCount = Math.floor(HALO.particles * count), bulgeCount = Math.floor(BULGE.particles * count);
  addSphere(HALO, haloCount, KIND.darkMatter);
  addSphere(BULGE, bulgeCount, KIND.bulgeStar);

  const diskCount = count - haloCount - bulgeCount, reference = 2.5 * DISK.scale;
  const dispersionScale = ((TOOMRE_Q * 3.36 * surfaceDensity(reference)) / lookUp(model.epicyclic, reference))
    * Math.exp((0.5 * reference) / DISK.scale);
  for (let i = 0; i < diskCount; i++) {
    let r;
    do r = -DISK.scale * Math.log(uniform() * uniform()); while (r > DISK.edge);
    const angle = 2 * Math.PI * uniform(), cos = Math.cos(angle), sin = Math.sin(angle);
    const circular = lookUp(model.circularSpeed, r), kappa = lookUp(model.epicyclic, r);
    const sigma = Math.min(dispersionScale * Math.exp((-0.5 * r) / DISK.scale), 0.5 * circular);
    const ratio = (0.5 * kappa * r) / circular;
    const rotation = Math.sqrt(Math.max(0, circular ** 2 + sigma ** 2 * (1 - ratio ** 2 - (2 * r) / DISK.scale)));
    const verticalSigma = Math.sqrt(Math.PI * surfaceDensity(r) * DISK.height);
    const velocity = boundVelocity(lookUp(model.escapeSpeed, r), () => {
      const radial = sigma * normal(), tangential = rotation + sigma * ratio * normal();
      return [radial * cos - tangential * sin, radial * sin + tangential * cos, verticalSigma * normal()];
    });
    particles.push({
      position: [r * cos, r * sin, DISK.height * Math.atanh(2 * uniform() - 1)],
      velocity, mass: (mass * DISK.mass) / diskCount, kind: KIND.star,
    });
  }

  const center = [0, 0, 0], drift = [0, 0, 0];
  for (const p of particles) {
    for (let axis = 0; axis < 3; axis++) {
      p.velocity[axis] *= speedScale;
      center[axis] += (p.position[axis] * p.mass) / mass;
      drift[axis] += (p.velocity[axis] * p.mass) / mass;
    }
  }
  for (const p of particles) {
    for (let axis = 0; axis < 3; axis++) {
      p.position[axis] -= center[axis];
      p.velocity[axis] -= drift[axis];
    }
  }
  return particles;
}

function pack(particles) {
  const bodies = new Float32Array(4 * particles.length), velocities = new Float32Array(4 * particles.length);
  particles.forEach((p, i) => {
    bodies.set([...p.position, p.mass], 4 * i);
    velocities.set([...p.velocity, p.kind], 4 * i);
  });
  return { bodies, velocities };
}

export function singleGalaxy(count, seed = 1) {
  return pack(createGalaxy(count, TOTAL_MASS, createRandom(seed)));
}

// Two galaxies on a parabolic orbit. See ParticleSystemCollision.cpp.
export function collidingGalaxies(count, seed = 1) {
  const random = createRandom(seed), separation = 6, pericenter = 0.9;
  const sideways = Math.sqrt(2 * TOTAL_MASS * pericenter) / separation;
  const inwards = Math.sqrt((2 * TOTAL_MASS) / separation - sideways ** 2);
  const tilts = [15, 65].map((tilt) => ((tilt + 30 * random.uniform() - 15) * Math.PI) / 180);

  const particles = [];
  for (const g of [0, 1]) {
    const side = g - 0.5, cos = Math.cos(tilts[g]), sin = Math.sin(tilts[g]), axis = [0.6, 0.8, 0];
    // Rodrigues' rotation formula around the axis, which lies in the orbital plane
    const tilt = ([x, y, z]) => {
      const along = (x * axis[0] + y * axis[1]) * (1 - cos);
      return [
        x * cos + axis[1] * z * sin + axis[0] * along,
        y * cos - axis[0] * z * sin + axis[1] * along,
        z * cos + (axis[0] * y - axis[1] * x) * sin,
      ];
    };
    const number = g === 0 ? count - Math.floor(count / 2) : Math.floor(count / 2);
    for (const p of createGalaxy(number, TOTAL_MASS / 2, random)) {
      p.position = tilt(p.position);
      p.velocity = tilt(p.velocity);
      p.position[0] += side * separation;
      p.velocity[0] -= side * inwards;
      p.velocity[1] += side * sideways;
      if (g === 1 && p.kind === KIND.star) p.kind = KIND.companionStar;
      particles.push(p);
    }
  }
  return pack(particles);
}
