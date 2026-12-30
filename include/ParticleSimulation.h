#ifndef PARTICLESIMULATION_H
#define PARTICLESIMULATION_H

#include <memory>
#include "ParticleDrawer.h"
#include "ParticleSolver.h"
#include "ParticleSystem.h"

// Owns the particles, the solver and the drawer of one simulation run.
//
// Each frame RenderLoop calls update(), which advances the physics by one time step,
// and then draw(). CPU solvers work in host memory, so update() ends by uploading the
// new state; GPU solvers already wrote it to the buffers the drawer reads.
class ParticleSimulation {
public:
    ParticleSimulation(
        std::unique_ptr<ParticleSystem> particleSystem,
        std::unique_ptr<ParticleSolver> particleSolver,
        glm::vec3 worldDim,
        glm::ivec2 framebufferSize,
        float pixelScale
    );

    void update();
    void draw(float dt);
    ParticleDrawer &getParticleDrawer() { return particleDrawer; }

private:
    std::unique_ptr<ParticleSystem> particleSystem;
    std::unique_ptr<ParticleSolver> particleSolver;
    ParticleDrawer particleDrawer;
};

#endif // PARTICLESIMULATION_H
