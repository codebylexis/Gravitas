#ifndef N_BODY_COMPUTESHADER_H
#define N_BODY_COMPUTESHADER_H

#include <cstddef>
#include "Shader.h"

class ComputeShader : public Shader {
public:
    explicit ComputeShader(const std::string &fileName);

    // Runs at least `threads` threads, given the shader's local_size_x, and makes the
    // results visible to later shaders and draw calls. The shader must be in use.
    void dispatch(size_t threads, size_t localSize) const;
};

#endif //N_BODY_COMPUTESHADER_H
