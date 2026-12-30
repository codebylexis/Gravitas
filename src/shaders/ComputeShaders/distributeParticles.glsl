#version 430 core

// Writes each particle index into its task's slice of taskParticles

layout(local_size_x = 256) in;

struct Task {
    int root;           // father tree leaf this task hangs from, -1 if it has no particles
    int totalParticles; // particle count, turned into an inclusive prefix sum by prefixSum.glsl
};

layout(std430, binding=9) buffer tasksBuffer
{
    Task tasks[];
};

layout(std430, binding=10) buffer particleOffsetsBuffer
{
    ivec2 particleOffsets[]; // .x = position inside the task's slice, .y = node index
};

layout(std430, binding=12) buffer taskParticlesBuffer
{
    int taskParticles[];
};

uniform int totalParticles;
uniform int totalTasks;

void main(){
    const uint particleId = gl_GlobalInvocationID.x;
    if (particleId >= totalParticles) return;

    const int taskId = particleOffsets[particleId].y % totalTasks;
    const int sliceStart = taskId > 0 ? tasks[taskId - 1].totalParticles : 0;
    taskParticles[sliceStart + particleOffsets[particleId].x] = int(particleId);
}
