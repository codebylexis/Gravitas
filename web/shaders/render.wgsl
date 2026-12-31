// Particles as soft points of light, added up in a floating point image. The image gets a
// glow and is tone mapped to the screen, like in the OpenGL version.

struct Camera {
    viewProjection: mat4x4f,
    right: vec3f, // camera axes in world space, scaled to the radius of a sprite
    light: f32,
    up: vec3f,
    minimumSize: f32, // smallest sprite radius, as a fraction of the distance
}

const WORLD_SIZE = 8.66;
const DARK_MATTER = 3.0; // same kinds as galaxy.js

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> bodies: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;

struct Sprite {
    @builtin(position) position: vec4f,
    @location(0) corner: vec2f,
    @location(1) @interpolate(flat) light: vec3f,
}

fn getColor(kind: f32, speed: f32) -> vec3f {
    let t = clamp(speed / (WORLD_SIZE * 1.5), 0.0, 1.0);
    if (kind == 1.0) { return mix(vec3f(1.0, 0.22, 0.10), vec3f(1.0, 0.75, 0.45), smoothstep(0.1, 0.8, t)); }
    if (kind == 2.0) { return vec3f(1.0, 0.72, 0.42); }
    let color = mix(vec3f(0.10, 0.22, 1.0), vec3f(0.55, 0.75, 1.0), smoothstep(0.1, 0.6, t));
    return mix(color, vec3f(1.0, 0.65, 0.35), smoothstep(0.6, 1.0, t));
}

@vertex
fn particleVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Sprite {
    var out: Sprite;
    out.corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0; // triangle strip
    let kind = velocities[i].w;
    let center = camera.viewProjection * vec4f(bodies[i].xyz, 1.0);
    if (kind == DARK_MATTER || center.w <= 0.0) {
        out.position = vec4f(2.0, 2.0, 2.0, 1.0); // outside the screen
        return out;
    }
    // Sprites can't get smaller than a few pixels, so they are dimmed instead
    let radius = length(camera.right);
    let enlarged = max(1.0, camera.minimumSize * center.w / radius);
    let offset = (camera.right * out.corner.x + camera.up * out.corner.y) * enlarged;
    out.position = camera.viewProjection * vec4f(bodies[i].xyz + offset, 1.0);
    out.light = getColor(kind, length(velocities[i].xyz)) * camera.light / (enlarged * enlarged);
    return out;
}

@fragment
fn particleFragment(in: Sprite) -> @location(0) vec4f {
    let squaredRadius = dot(in.corner, in.corner);
    if (squaredRadius > 1.0) { discard; }
    return vec4f(in.light * exp(-4.0 * squaredRadius) * (1.0 - squaredRadius), 1.0);
}

struct Screen {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

// One triangle that covers the whole screen
@vertex
fn screenVertex(@builtin(vertex_index) vertex: u32) -> Screen {
    let corner = vec2f(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return Screen(vec4f(corner * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), corner);
}

@group(0) @binding(3) var linear: sampler;
@group(0) @binding(4) var image: texture_2d<f32>;
@group(0) @binding(5) var glow: texture_2d<f32>;
override HORIZONTAL: bool = true;

// Averages the pixels that fall into one pixel of the smaller image
@fragment
fn shrink(in: Screen) -> @location(0) vec4f {
    let footprint = fwidth(in.uv);
    var sum = vec4f(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            sum += textureSampleLevel(image, linear, in.uv + (vec2f(f32(x), f32(y)) - 1.5) * 0.25 * footprint, 0.0);
        }
    }
    return sum / 16.0;
}

@fragment
fn blur(in: Screen) -> @location(0) vec4f {
    let direction = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), HORIZONTAL) / vec2f(textureDimensions(image));
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = -12; i <= 12; i++) {
        let weight = exp(-0.5 * f32(i * i) / 25.0);
        sum += textureSampleLevel(image, linear, in.uv + direction * f32(i), 0.0) * weight;
        total += weight;
    }
    return sum / total;
}

@fragment
fn combine(in: Screen) -> @location(0) vec4f {
    let x = textureSampleLevel(image, linear, in.uv, 0.0).rgb + 0.6 * textureSampleLevel(glow, linear, in.uv, 0.0).rgb;
    // Fit of the ACES film curve by Krzysztof Narkowicz
    let mapped = clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
    return vec4f(pow(mapped, vec3f(1.0 / 2.2)), 1.0);
}
