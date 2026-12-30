#include "Window.h"
#include <stdexcept>

Window::Window(glm::ivec2 size, const std::string &title, bool needsComputeShaders) {
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW");
    }

    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    window = glfwCreateWindow(size.x, size.y, title.c_str(), nullptr, nullptr);

    if (window == nullptr && !needsComputeShaders) {
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);  // required by macOS
        window = glfwCreateWindow(size.x, size.y, title.c_str(), nullptr, nullptr);
    }
    if (window == nullptr) {
        glfwTerminate();
        throw std::runtime_error(needsComputeShaders
            ? "The GPU solvers (-v 3, 4 and 7) need OpenGL 4.3, which is not available on this computer.\n"
              "macOS only supports OpenGL 4.1. Use a CPU solver instead: -v 1, 2, 5 or 6."
            : "Failed to create a window with OpenGL 4.1");
    }

    glfwMakeContextCurrent(window);
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        glfwTerminate();
        throw std::runtime_error("Failed to load the OpenGL functions");
    }
    glEnable(GL_PROGRAM_POINT_SIZE);
}

Window::~Window() {
    glfwDestroyWindow(window);
    glfwTerminate();
}

glm::ivec2 Window::getFramebufferSize() const {
    glm::ivec2 size;
    glfwGetFramebufferSize(window, &size.x, &size.y);
    return size;
}

float Window::getPixelScale() const {
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    return width > 0 ? static_cast<float>(getFramebufferSize().x) / static_cast<float>(width) : 1.f;
}
