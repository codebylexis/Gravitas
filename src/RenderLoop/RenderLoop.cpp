#include "RenderLoop.h"
#include "RenderTimer.h"

void RenderLoop::run(ParticleSimulation &simulation) {
    glfwSwapInterval(1);  // VSync
    RenderTimer timer;

    while (!glfwWindowShouldClose(window.getWindow())) {
        timer.update(window, paused);
        if (!paused) {
            simulation.update();
        }
        simulation.draw(static_cast<float>(timer.getDeltaTime()));
        glfwSwapBuffers(window.getWindow());
        glfwPollEvents();
    }
    timer.printFinalStats();
}
