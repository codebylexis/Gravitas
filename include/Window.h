#ifndef N_BODY_WINDOW_H
#define N_BODY_WINDOW_H

#include <string>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

// Owns the GLFW window and its OpenGL context.
//
// Compute shaders need OpenGL 4.3. Drawing only needs 4.1, the newest version macOS
// offers, so the CPU solvers fall back to it when 4.3 is not available.
class Window {
public:
    // Throws std::runtime_error if no suitable OpenGL context can be created
    Window(glm::ivec2 size, const std::string &title, bool needsComputeShaders);
    ~Window();
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    GLFWwindow *getWindow() const { return window; }

    // Size in pixels. On high-density displays this is larger than the size requested.
    glm::ivec2 getFramebufferSize() const;

    // Pixels per screen coordinate: 1 on standard displays, 2 on Retina displays
    float getPixelScale() const;

private:
    GLFWwindow *window = nullptr;
};

#endif //N_BODY_WINDOW_H
