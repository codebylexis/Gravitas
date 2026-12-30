#include "RenderTimer.h"
#include <iostream>
#include <sstream>

RenderTimer::RenderTimer() : lastFrameTime(glfwGetTime()), lastTitleTime(lastFrameTime) {}

void RenderTimer::update(const Window &window, bool paused) {
    const double now = glfwGetTime();
    deltaTime = now - lastFrameTime;
    lastFrameTime = now;

    if (!paused) {
        totalElapsedTime += deltaTime;
        totalIterations++;
    }

    framesSinceTitle++;
    const double elapsed = now - lastTitleTime;
    if (elapsed >= 1.0) {
        std::ostringstream title;
        title.precision(3);
        title << "Gravitas | " << 1000.0 * elapsed / framesSinceTitle << " ms/frame ("
              << framesSinceTitle / elapsed << " FPS)" << (paused ? " | Paused: press Space" : "");
        glfwSetWindowTitle(window.getWindow(), title.str().c_str());
        lastTitleTime = now;
        framesSinceTitle = 0;
    }
}

void RenderTimer::printFinalStats() const {
    std::cout << "\nSimulated steps: " << totalIterations << "\n";
    if (totalIterations > 0) {
        const double averageFrameTime = totalElapsedTime / totalIterations;
        std::cout << "Elapsed time: " << totalElapsedTime << " s\n"
                  << "Average frame time: " << averageFrameTime * 1000.0 << " ms ("
                  << 1.0 / averageFrameTime << " FPS)\n";
    }
}
