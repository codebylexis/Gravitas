#ifndef N_BODY_VERTEXFRAGMENTSHADER_H
#define N_BODY_VERTEXFRAGMENTSHADER_H

#include "Shader.h"

class VertexFragmentShader : public Shader {
public:
    VertexFragmentShader(const std::string &vertexFile, const std::string &fragmentFile);
};

#endif //N_BODY_VERTEXFRAGMENTSHADER_H
