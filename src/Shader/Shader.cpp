#include "Shader.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

Shader::~Shader() {
    glDeleteProgram(program);
}

void Shader::use() const {
    glUseProgram(program);
}

void Shader::setBool(const std::string &name, bool value) const {
    glUniform1i(glGetUniformLocation(program, name.c_str()), value);
}

void Shader::setInt(const std::string &name, int value) const {
    glUniform1i(glGetUniformLocation(program, name.c_str()), value);
}

void Shader::setFloat(const std::string &name, float value) const {
    glUniform1f(glGetUniformLocation(program, name.c_str()), value);
}

void Shader::setVec2(const std::string &name, const glm::vec2 &value) const {
    glUniform2fv(glGetUniformLocation(program, name.c_str()), 1, &value[0]);
}

void Shader::setVec3(const std::string &name, const glm::vec3 &value) const {
    glUniform3fv(glGetUniformLocation(program, name.c_str()), 1, &value[0]);
}

void Shader::setMat4(const std::string &name, const glm::mat4 &value) const {
    glUniformMatrix4fv(glGetUniformLocation(program, name.c_str()), 1, GL_FALSE, &value[0][0]);
}

GLuint Shader::compile(GLenum type, const std::string &fileName) {
    files += (files.empty() ? "" : ", ") + fileName;

    // GRAVITAS_SHADER_DIR is an absolute path set by CMake, so the program can be
    // started from any directory
    const std::string path = std::string(GRAVITAS_SHADER_DIR) + "/" + fileName;
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open shader: " + path);
    }
    std::stringstream stream;
    stream << file.rdbuf();
    const std::string source = stream.str();
    const char *code = source.c_str();

    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &code, nullptr);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        throw std::runtime_error("Failed to compile " + fileName + ":\n" + log);
    }
    return shader;
}

void Shader::link(const std::vector<GLuint> &stages) {
    program = glCreateProgram();
    for (const GLuint stage : stages) glAttachShader(program, stage);
    glLinkProgram(program);
    for (const GLuint stage : stages) glDeleteShader(stage);

    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char log[1024];
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        throw std::runtime_error("Failed to link " + files + ":\n" + log);
    }
}
