// Produces the raw data for the README figures; tools/make_figures.py drives it.
//
//   figures render VERSION INIT N SEED STEPS TIMESTEP ZOOM OUTPUT.ppm   save a frame
//                 ZOOM is in scroll wheel steps; negative values move the camera away
//   figures benchmark VERSION N                                    print milliseconds per step

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include "Factory.h"
#include "ParticleSimulation.h"
#include "Window.h"

namespace {
    constexpr float SOFTENING = 0.0935f;
    const glm::vec3 WORLD(5.f);

    void render(char **args) {
        const auto version = static_cast<Version>(std::atoi(args[0]));
        const auto type = static_cast<InitializationType>(std::atoi(args[1]));
        const int n = std::atoi(args[2]);
        const auto seed = static_cast<unsigned int>(std::atoi(args[3]));
        const int steps = std::atoi(args[4]);
        const float timeStep = std::strtof(args[5], nullptr);

        glfwInit();
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        const Window window({1000, 640}, "figures", needsComputeShaders(version));
        auto particles = createInitializer(type, n, seed)->generateParticles(WORLD);
        auto solver = createSolver(version, timeStep, SOFTENING, static_cast<int>(particles->size()));
        const glm::ivec2 size = window.getFramebufferSize();
        ParticleSimulation simulation(std::move(particles), std::move(solver), WORLD, size, window.getPixelScale());

        for (int i = 0; i < steps; i++) simulation.update();

        // Drawing also moves the camera towards its target; a long time step gets it there
        simulation.getParticleDrawer().getCamera().zoomCallback(std::strtof(args[6], nullptr));
        simulation.draw(100.f);
        simulation.draw(0.f);

        std::vector<char> pixels(3 * static_cast<size_t>(size.x) * size.y);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, size.x, size.y, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

        // OpenGL returns the bottom row first
        std::ofstream file(args[7], std::ios::binary);
        file << "P6\n" << size.x << " " << size.y << "\n255\n";
        for (int y = size.y - 1; y >= 0; y--) {
            file.write(&pixels[3 * static_cast<size_t>(size.x) * y], 3 * size.x);
        }
    }

    // Median time of a step, measured on a solid ball, without drawing.
    void benchmark(char **args) {
        const auto version = static_cast<Version>(std::atoi(args[0]));
        const int n = std::atoi(args[1]);
        const bool gpu = needsComputeShaders(version);
        std::unique_ptr<Window> window;
        if (gpu) {
            glfwInit();
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
            window = std::make_unique<Window>(glm::ivec2(64, 64), "benchmark", true);
        }
        const auto particles = createInitializer(BALL, n, 1)->generateParticles(WORLD);
        const auto solver = createSolver(version, 0.001f, SOFTENING, n);
        if (gpu) particles->createBuffers(true);
        const auto step = [&] {
            solver->updateParticlePositions(particles.get());
            if (gpu) glFinish();  // dispatches return immediately; wait for the actual work
        };
        step();  // warm-up

        std::vector<double> times;
        double total = 0.0;
        while (times.size() < 3 || (total < 500.0 && times.size() < 200)) {
            const auto start = std::chrono::steady_clock::now();
            step();
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            total += times.back();
        }
        std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
        std::cout << times[times.size() / 2] << "\n";
    }
}

int main(int argc, char *argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    try {
        if (command == "render" && argc == 10) render(argv + 2);
        else if (command == "benchmark" && argc == 4) benchmark(argv + 2);
        else {
            std::cerr << "See the comment at the top of tools/figures.cpp for the usage\n";
            return EXIT_FAILURE;
        }
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
