#version 410 core

layout(location = 0) in vec4 position;
layout(location = 1) in vec4 velocity;

out float speed;
flat out float particleSize;

uniform mat4 modelViewProjection;
uniform vec3 cameraPos;
uniform float worldSize;
uniform bool perspectiveSize; // if true, closer particles are drawn larger
uniform int totalParticles;
uniform float pixelScale;     // pixels per screen coordinate (2 on Retina displays)

float getParticleSize(){
    float size = worldSize / distance(cameraPos, position.xyz);

    // With few particles, always draw them large enough to be seen
    if (totalParticles < 1000) return max(size, 3.0);
    return perspectiveSize ? max(size, 1.0) : 1.0;
}

void main()
{
    particleSize = getParticleSize();
    gl_PointSize = particleSize * pixelScale;
    gl_Position = modelViewProjection * vec4(position.xyz, 1.0);
    speed = length(velocity.xyz);
}
