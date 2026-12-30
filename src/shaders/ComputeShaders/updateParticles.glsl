#version 430 core

// Leapfrog integration, identical to ParticleSystem::updateParticlePosition on the CPU:
// kick the velocity, then drift the position with the new velocity. The velocities are
// half a step ahead of the positions; see ParticleSolver::nextKickStep().

layout(local_size_x = 64) in;

uniform int numParticles;
uniform float kickStep;
uniform float driftStep;

layout(std430, binding=0) buffer positionsBuffer
{
    vec4 positions[];
};

layout(std430, binding=1) buffer velocitiesBuffer
{
    vec4 velocities[];
};

layout(std430, binding=4) readonly buffer forcesBuffer
{
    vec4 forces[]; // force per unit mass
};

void main() {
    const uint index = gl_GlobalInvocationID.x;
    if (index >= numParticles) return;

    velocities[index].xyz += forces[index].xyz * kickStep;
    positions[index].xyz += velocities[index].xyz * driftStep;
}
