#include "ComputeShader.h"

ComputeShader::ComputeShader(const std::string &fileName) {
    link({compile(GL_COMPUTE_SHADER, fileName)});
}

void ComputeShader::dispatch(size_t threads, size_t localSize) const {
    glDispatchCompute(static_cast<GLuint>((threads + localSize - 1) / localSize), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
}
