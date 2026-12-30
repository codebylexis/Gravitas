#version 430 core

// Writes the particles in the order given by their sorted Morton codes.
// Every per-particle attribute has to move together, including the mass.

layout(local_size_x = 256) in;

layout(std430, binding=0) readonly buffer positionsBuffer { vec4 positions[]; };
layout(std430, binding=1) readonly buffer velocitiesBuffer { vec4 velocities[]; };
layout(std430, binding=3) readonly buffer massesBuffer { vec4 masses[]; };

layout(std430, binding=17) writeonly buffer sortedPositionsBuffer { vec4 sortedPositions[]; };
layout(std430, binding=18) writeonly buffer sortedVelocitiesBuffer { vec4 sortedVelocities[]; };
layout(std430, binding=19) writeonly buffer sortedMassesBuffer { vec4 sortedMasses[]; };

struct KeyIndex{
    uint mortonCode;
    uint particleIndex;
};

layout(std430, binding=16) readonly buffer mortonBuffer
{
    KeyIndex mortonCodes[];
};

uniform int numParticles;

void main(){
    const uint index = gl_GlobalInvocationID.x;
    if (index >= numParticles) return;

    const uint source = mortonCodes[index].particleIndex;
    sortedPositions[index] = positions[source];
    sortedVelocities[index] = velocities[source];
    sortedMasses[index] = masses[source];
}
