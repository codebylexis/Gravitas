#ifndef N_BODY_PARTICLESYSTEM_H
#define N_BODY_PARTICLESYSTEM_H

#include <memory>
#include <vector>
#include <glm/glm.hpp>
#include "ComputeShader.h"
#include "OpenGLBuffer.h"
#include "Particle.h"

// State of all the particles, stored as a struct of arrays.
//
// Each attribute has its own contiguous array of vec4, which keeps the solvers' reads
// sequential and can be copied to an OpenGL buffer without repacking.
//
// CPU solvers work on the host arrays, and upload() sends the result to the renderer.
// GPU solvers work directly on the OpenGL buffers; after createBuffers() the host
// arrays are no longer updated for them.
class ParticleSystem {
public:
    explicit ParticleSystem(const std::vector<Particle> &particles);
    ~ParticleSystem();
    ParticleSystem(const ParticleSystem &) = delete;
    ParticleSystem &operator=(const ParticleSystem &) = delete;

    // Creates the OpenGL buffers. Compute shader buffers are only created if usesGPU.
    void createBuffers(bool usesGPU);

    // Copies positions and velocities to the buffers used for drawing (CPU solvers)
    void upload();

    // Binds positions (attribute 0) and velocities (attribute 1) for drawing
    void bindVertexArray() const;

    // Rearranges the particles so that the one at order[i] moves to i (CPU solvers).
    // The forces are not moved, because they are recomputed right after.
    void reorder(const std::vector<int> &order, int threads);

    // Reorders the particles along a Z-order curve. Requires the bounding box at binding 6.
    void gpuSort();

    // Leapfrog step for one particle: kick the velocity, then drift the position.
    // See ParticleSolver::nextKickStep() for why the two steps can differ.
    void updateParticlePosition(size_t i, float kickStep, float driftStep) {
        velocities[i] += forces[i] * kickStep;
        positions[i] += velocities[i] * driftStep;
    }

    size_t size() const { return positions.size(); }

    const std::vector<glm::vec4> &getPositions() const { return positions; }
    const std::vector<glm::vec4> &getVelocities() const { return velocities; }
    const std::vector<glm::vec4> &getMasses() const { return masses; }  // only x is used
    std::vector<glm::vec4> &getForces() { return forces; }              // force per unit mass

private:
    // positions.w holds the ParticleKind. It travels with the particle when they are sorted.
    std::vector<glm::vec4> positions, velocities, masses, forces;
    std::vector<glm::vec4> reordered;  // scratch space of reorder()

    GLuint vertexArray = 0;
    OpenGLBuffer positionsBuffer, velocitiesBuffer, massesBuffer, forcesBuffer;

    // Morton sort (GPU solvers only)
    unsigned int paddedNumParticles = 0;
    OpenGLBuffer mortonBuffer, sortedPositions, sortedVelocities, sortedMasses;
    std::unique_ptr<ComputeShader> mortonShader, bitonicSortShader, rearrangeShader;
};

#endif //N_BODY_PARTICLESYSTEM_H
