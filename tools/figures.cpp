// Produces the raw data for the README figures; tools/make_figures.py drives it.
//
//   figures render VERSION INIT N SEED STEPS TIMESTEP ZOOM OUTPUT.ppm   save a frame
//                 ZOOM is in scroll wheel steps; negative values move the camera away
//   figures movie INIT N SEED STEPS_PER_FRAME FRAMES TIMESTEP ZOOM    write PPM frames to stdout
//   figures accuracy METHOD THETA N              print milliseconds and mean force error; METHOD is
//                 mass or quadrupoles (Barnes-Hut), or multipole
//   figures momentum VERSION                     print the momentum drift of a galaxy collision
//   figures energy THETA                         print the energy drift of a galaxy over time
//   figures benchmark VERSION N                                    print milliseconds per step

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <omp.h>
#include <iostream>
#include <string>
#include "Diagnostics.h"
#include "Factory.h"
#include "FastMultipole.h"
#include "Galaxy.h"
#include "Octree.h"
#include "ParticleSimulation.h"
#include "Window.h"

namespace {
    constexpr float SOFTENING = 0.0935f;
    const glm::vec3 WORLD(5.f);

    float softening(InitializationType type) {
        return type == GALAXY || type == COLLISION ? GALAXY_SQUARED_SOFTENING : SOFTENING;
    }

    // Writes the window's contents as a PPM image
    void writeImage(std::ostream &output, glm::ivec2 size) {
        std::vector<char> pixels(3 * static_cast<size_t>(size.x) * size.y);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, size.x, size.y, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());

        output << "P6\n" << size.x << " " << size.y << "\n255\n";
        // OpenGL returns the bottom row first
        for (int y = size.y - 1; y >= 0; y--) {
            output.write(&pixels[3 * static_cast<size_t>(size.x) * y], 3 * size.x);
        }
    }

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
        auto solver = createSolver(version, timeStep, softening(type), static_cast<int>(particles->size()));
        const glm::ivec2 size = window.getFramebufferSize();
        ParticleSimulation simulation(std::move(particles), std::move(solver), WORLD, size);

        for (int i = 0; i < steps; i++) simulation.update();

        // Drawing also moves the camera towards its target; a long time step gets it there
        simulation.getParticleDrawer().getCamera().zoomCallback(std::strtof(args[6], nullptr));
        simulation.draw(100.f);
        simulation.draw(0.f);

        std::ofstream file(args[7], std::ios::binary);
        writeImage(file, size);
    }

    // The camera circles slowly while the simulation runs
    void movie(char **args) {
        const auto type = static_cast<InitializationType>(std::atoi(args[0]));
        const int n = std::atoi(args[1]);
        const auto seed = static_cast<unsigned int>(std::atoi(args[2]));
        const int stepsPerFrame = std::atoi(args[3]), frames = std::atoi(args[4]);
        const float timeStep = std::strtof(args[5], nullptr);

        glfwInit();
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        const Window window({1280, 720}, "figures", false);
        const glm::ivec2 size = window.getFramebufferSize();
        ParticleSimulation simulation(createInitializer(type, n, seed)->generateParticles(WORLD),
                                      createSolver(BARNES_HUT_CPU_PARALLEL, timeStep, softening(type), n), WORLD, size);
        Camera &camera = simulation.getParticleDrawer().getCamera();
        camera.zoomCallback(std::strtof(args[6], nullptr));
        simulation.draw(100.f);
        camera.setIsDragging(true);

        for (int frame = 0; frame < frames; frame++) {
            camera.rotateCallback({-0.3f * static_cast<float>(frame), 0.f});
            simulation.draw(100.f);
            writeImage(std::cout, size);
            for (int i = 0; i < stepsPerFrame; i++) simulation.update();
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

    // Force error and cost of a method alone, for a galaxy. The fastest run is kept.
    void accuracy(char **args) {
        const std::string method = args[0];
        const float theta = std::strtof(args[1], nullptr);
        const int n = std::atoi(args[2]), threads = omp_get_max_threads();
        const auto particles = createInitializer(GALAXY, n, 1)->generateParticles(WORLD);
        Octree octree(theta, threads, method == "quadrupoles");
        FastMultipole multipole(theta, threads);

        double fastest = 1e9, total = 0.0;
        for (int i = 0; i < 5 || total < 700.0; i++) {
            const auto start = std::chrono::steady_clock::now();
            if (method == "multipole") {
                multipole.computeForces(*particles, GALAXY_SQUARED_SOFTENING);
            } else {
                octree.build(*particles);
                octree.computeForces(*particles, GALAXY_SQUARED_SOFTENING);
            }
            const double time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            fastest = std::min(fastest, time);
            total += time;
        }

        // The exact sum is slow, so large systems are sampled
        Bodies bodies;
        bodies.load(*particles);
        const int samples = std::min(n, 20000);
        double sum = 0.0;
        #pragma omp parallel for reduction(+: sum)
        for (int s = 0; s < samples; s++) {
            const auto i = static_cast<size_t>(static_cast<long long>(s) * n / samples);
            const glm::vec3 exact = gravity(bodies, glm::vec3(particles->getPositions()[i]), GALAXY_SQUARED_SOFTENING);
            sum += glm::length(glm::vec3(particles->getForces()[i]) - exact) / glm::length(exact);
        }
        std::cout << fastest << " " << sum / samples << "\n";
    }

    // Change of the total momentum during a galaxy collision, relative to the sum of |m v|
    void momentum(char **args) {
        const auto version = static_cast<Version>(std::atoi(args[0]));
        constexpr int n = 20000, steps = 1000;
        const auto particles = createInitializer(COLLISION, n, 1)->generateParticles(WORLD);
        const auto solver = createSolver(version, 0.0035f, GALAXY_SQUARED_SOFTENING, n);
        double scale = 0.0;
        const auto measure = [&] {
            glm::dvec3 sum(0.0);
            scale = 0.0;
            for (size_t i = 0; i < particles->size(); i++) {
                const glm::dvec3 p = glm::dvec3(particles->getVelocities()[i]) * static_cast<double>(particles->getMasses()[i].x);
                sum += p;
                scale += glm::length(p);
            }
            return sum;
        };
        const glm::dvec3 before = measure();
        for (int i = 0; i < steps; i++) solver->updateParticlePositions(particles.get());
        const glm::dvec3 after = measure();
        std::cout << glm::length(after - before) / scale << "\n";
    }

    void energy(char **args) {
        constexpr int n = 10000, steps = 3000;
        constexpr float timeStep = 0.002f;
        const auto particles = createInitializer(GALAXY, n, 1)->generateParticles(WORLD);
        const auto solver = createSolver(BARNES_HUT_CPU_PARALLEL, timeStep, GALAXY_SQUARED_SOFTENING, n, std::strtof(args[0], nullptr));
        const double initial = measureEnergy(*particles, GALAXY_SQUARED_SOFTENING, 0.f).total();
        for (int i = 1; i <= steps; i++) {
            solver->updateParticlePositions(particles.get());
            if (i % 50 == 0) {
                const double now = measureEnergy(*particles, GALAXY_SQUARED_SOFTENING, timeStep * 0.5f).total();
                std::cout << i << " " << now / initial - 1.0 << "\n";
            }
        }
    }
}

int main(int argc, char *argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    try {
        if (command == "render" && argc == 10) render(argv + 2);
        else if (command == "movie" && argc == 9) movie(argv + 2);
        else if (command == "accuracy" && argc == 5) accuracy(argv + 2);
        else if (command == "momentum" && argc == 3) momentum(argv + 2);
        else if (command == "energy" && argc == 3) energy(argv + 2);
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
