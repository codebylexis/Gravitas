// Gravitas — N-body gravitational simulation.
// Creates the solver and the initial particles selected on the command line and runs the
// render loop until the window is closed.

#include <cstdlib>
#include <exception>
#include <iostream>

#include "ArgumentsParser.h"
#include "Factory.h"
#include "ParticleSimulation.h"
#include "RenderLoop.h"
#include "Window.h"
#include "WindowInputManager.h"

int main(int argc, char *argv[]) {
    const ArgumentsParser args(argc, argv);

    // The particles start inside a 5×5×5 cube with one corner at the origin.
    // They are free to leave it.
    const glm::vec3 worldDimensions(5.f);

    try {
        auto particles = createInitializer(
            args.getInitializationType(), args.getNumParticles(), args.getSeed(), args.getFilePath()
        )->generateParticles(worldDimensions);

        const Window window({1300, 750}, "Gravitas | Press Space to start", needsComputeShaders(args.getVersion()));

        std::cout << "Solver " << args.getVersion() << ", " << particles->size() << " particles, time step "
                  << args.getTimeStep() << ", squared softening " << args.getSquaredSoftening()
                  << ", seed " << args.getSeed() << "\nPress Space to start. Run with -h to see all options.\n";

        auto solver = createSolver(args.getVersion(), args.getTimeStep(), args.getSquaredSoftening(),
                                   static_cast<int>(particles->size()));

        ParticleSimulation simulation(std::move(particles), std::move(solver), worldDimensions,
                                      window.getFramebufferSize(), window.getPixelScale());
        RenderLoop renderLoop(window);
        const WindowInputManager inputManager(window, renderLoop, simulation);
        renderLoop.run(simulation);
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
