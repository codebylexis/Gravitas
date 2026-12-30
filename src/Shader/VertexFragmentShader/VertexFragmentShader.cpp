#include "VertexFragmentShader.h"

VertexFragmentShader::VertexFragmentShader(const std::string &vertexFile, const std::string &fragmentFile) {
    const GLuint vertex = compile(GL_VERTEX_SHADER, vertexFile);
    const GLuint fragment = compile(GL_FRAGMENT_SHADER, fragmentFile);
    link({vertex, fragment});
}
