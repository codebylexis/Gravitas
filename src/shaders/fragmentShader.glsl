#version 410 core

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 BrightColor; // input of the bloom effect

in float speed;
flat in float particleSize;

uniform float worldSize;

// Maps speed to a gradient: blue (slow), orange, yellow (fast)
vec3 getParticleColor(){
    float t = clamp(speed / (worldSize * 1.5), 0.0, 1.0);
    vec3 color = mix(vec3(0.0, 0.0, 1.0), vec3(1.0, 0.5, 0.0), smoothstep(0.0, 0.5, t));
    return mix(color, vec3(1.0, 1.0, 0.0), smoothstep(0.5, 1.0, t));
}

void main()
{
    // Points are squares; cut the corners off the ones large enough to notice
    vec2 fromCenter = gl_PointCoord - 0.5;
    if (particleSize >= 3.0 && dot(fromCenter, fromCenter) > 0.25) discard;

    FragColor = vec4(getParticleColor(), 1.0);
    BrightColor = FragColor;
}
