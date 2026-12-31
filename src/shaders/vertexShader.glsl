#version 410 core

layout(location = 0) in vec4 position; // w is the ParticleKind
layout(location = 1) in vec4 velocity;

flat out vec3 light;

uniform mat4 modelViewProjection;
uniform vec3 cameraPos;
uniform float worldSize;
uniform bool perspectiveSize;  // if true, closer particles are drawn larger
uniform int totalParticles;
uniform float pixelsPerRadian; // framebuffer height divided by the field of view

const float DARK_MATTER = 3.0; // must match Particle.h

// Color by kind, from slow to fast
vec3 getColor(){
    float t = clamp(length(velocity.xyz) / (worldSize * 1.5), 0.0, 1.0);
    if (position.w == 1.0) return mix(vec3(1.0, 0.22, 0.10), vec3(1.0, 0.75, 0.45), smoothstep(0.1, 0.8, t));
    if (position.w == 2.0) return vec3(1.0, 0.72, 0.42);
    vec3 color = mix(vec3(0.10, 0.22, 1.0), vec3(0.55, 0.75, 1.0), smoothstep(0.1, 0.6, t));
    return mix(color, vec3(1.0, 0.65, 0.35), smoothstep(0.6, 1.0, t));
}

void main()
{
    if (position.w == DARK_MATTER) {
        // Dark matter only acts through gravity: move it out of view
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 1.0;
        light = vec3(0.0);
        return;
    }
    gl_Position = modelViewProjection * vec4(position.xyz, 1.0);

    // With more particles, each one is smaller and carries less light, so the total stays the same
    float crowding = clamp(20000.0 / float(totalParticles), 0.02, 20.0);
    float radius = worldSize * 0.0035 * pow(crowding, 0.3333);
    float viewDistance = perspectiveSize ? distance(cameraPos, position.xyz) : worldSize * 0.75;
    float size = 2.0 * radius * pixelsPerRadian / viewDistance;

    // A sprite can't be smaller than a few pixels. Dimming it instead keeps distant regions
    // from getting brighter, and avoids flickering.
    float drawnSize = clamp(size, 3.0, 200.0);
    float dimming = min(size / drawnSize, 1.0);
    gl_PointSize = drawnSize;
    light = getColor() * dimming * dimming * 0.38 * min(pow(crowding, 0.3333), 1.6);
}
