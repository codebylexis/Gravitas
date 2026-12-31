#include "ParticleSimulation.h"
#include <utility>

ParticleSimulation::ParticleSimulation(
    std::unique_ptr<ParticleSystem> system,
    std::unique_ptr<ParticleSolver> solver,
    glm::vec3 worldDim,
    glm::ivec2 framebufferSize
)
    : particleSystem(std::move(system)),
      particleSolver(std::move(solver)),
      particleDrawer(worldDim, framebufferSize)
{
    particleSystem->createBuffers(particleSolver->usesGPU());
}

void ParticleSimulation::update() {
    particleSolver->updateParticlePositions(particleSystem.get());
    if (!particleSolver->usesGPU()) {
        particleSystem->upload();
    }
}

void ParticleSimulation::draw(float dt) {
    particleDrawer.draw(*particleSystem, dt);
}
