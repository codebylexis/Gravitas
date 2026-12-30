#version 430 core

layout(local_size_x = 256) in;

struct Task {
    int root;           // father tree leaf this task hangs from, -1 if it has no particles
    int totalParticles; // particle count, turned into an inclusive prefix sum by prefixSum.glsl
};

layout(std430, binding=9) buffer tasksBuffer
{
    Task tasks[];
};

uniform int totalTasks;

void main(){
    const uint index = gl_GlobalInvocationID.x;
    if (index >= totalTasks) return;
    tasks[index] = Task(-1, 0);
}
