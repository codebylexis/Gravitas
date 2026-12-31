#ifndef N_BODY_SHADER_H
#define N_BODY_SHADER_H

#include <string>
#include <vector>
#include <glad/glad.h>
#include <glm/glm.hpp>

// Base class for shader programs. Subclasses compile their stages and call link().
// File names are relative to src/shaders. Any compile or link error throws.
class Shader {
public:
    virtual ~Shader();
    Shader(const Shader &) = delete;
    Shader &operator=(const Shader &) = delete;

    void use() const;

    // Uniforms. The shader must be in use.
    void setBool(const std::string &name, bool value) const;
    void setInt(const std::string &name, int value) const;
    void setFloat(const std::string &name, float value) const;
    void setVec2(const std::string &name, const glm::vec2 &value) const;
    void setVec3(const std::string &name, const glm::vec3 &value) const;
    void setMat4(const std::string &name, const glm::mat4 &value) const;

protected:
    Shader() = default;
    GLuint compile(GLenum type, const std::string &fileName);
    void link(const std::vector<GLuint> &stages);

private:
    GLuint program = 0;
    std::string files;  // names of the source files, for error messages
};

#endif //N_BODY_SHADER_H
