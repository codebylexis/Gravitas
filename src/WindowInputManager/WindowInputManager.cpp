#include "WindowInputManager.h"
#include <algorithm>
#include <iostream>

namespace {
    // GLFW callbacks are plain functions; the instance travels in the window's user pointer
    WindowInputManager *getManager(GLFWwindow *window) {
        return static_cast<WindowInputManager *>(glfwGetWindowUserPointer(window));
    }
}

WindowInputManager::WindowInputManager(const Window &window, RenderLoop &loop, ParticleSimulation &simulation)
    : window(window), renderLoop(loop), simulation(simulation)
{
    GLFWwindow *handle = window.getWindow();
    glfwSetWindowUserPointer(handle, this);

    glfwSetKeyCallback(handle, [](GLFWwindow *win, int key, int, int action, int) {
        if (action == GLFW_PRESS) getManager(win)->onKeyPressed(key);
    });

    glfwSetFramebufferSizeCallback(handle, [](GLFWwindow *win, int width, int height) {
        WindowInputManager *manager = getManager(win);
        manager->simulation.getParticleDrawer().resize({width, height}, manager->window.getPixelScale());
    });

    glfwSetCursorPosCallback(handle, [](GLFWwindow *win, double x, double y) {
        getManager(win)->simulation.getParticleDrawer().getCamera().rotateCallback(glm::vec2(x, y));
    });

    glfwSetScrollCallback(handle, [](GLFWwindow *win, double, double yOffset) {
        getManager(win)->simulation.getParticleDrawer().getCamera().zoomCallback(static_cast<float>(yOffset));
    });

    glfwSetMouseButtonCallback(handle, [](GLFWwindow *win, int button, int action, int) {
        if (button != GLFW_MOUSE_BUTTON_LEFT) return;
        Camera &camera = getManager(win)->simulation.getParticleDrawer().getCamera();
        double x, y;
        glfwGetCursorPos(win, &x, &y);
        camera.setPreviousMousePos(glm::vec2(x, y));
        camera.setIsDragging(action == GLFW_PRESS);
    });
}

void WindowInputManager::onKeyPressed(int key) {
    Bloom &bloom = simulation.getParticleDrawer().getBloom();

    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(window.getWindow(), GLFW_TRUE);
            break;
        case GLFW_KEY_SPACE:
            renderLoop.togglePause();
            break;
        case GLFW_KEY_B:
            bloom.setActive(!bloom.isActive());
            break;
        case GLFW_KEY_D:
        case GLFW_KEY_I:
            bloom.setIntensity(std::max(0.f, bloom.getIntensity() + (key == GLFW_KEY_I ? 0.1f : -0.1f)));
            std::cout << "Bloom intensity: " << bloom.getIntensity() << "\n";
            break;
        case GLFW_KEY_Q:
            simulation.getParticleDrawer().togglePerspectiveSize();
            break;
        default:
            break;
    }
}
