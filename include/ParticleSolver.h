#ifndef N_BODY_PARTICLESOLVER_H
#define N_BODY_PARTICLESOLVER_H

#include "ParticleSystem.h"

// Abstract base class for all physics solvers.
//
// Subclasses compute the forces with a specific algorithm (brute force or Barnes-Hut)
// on a specific target (one CPU thread, all CPU cores, GPU), then integrate.
// ParticleSimulation calls updateParticlePositions() once per frame.
class ParticleSolver {
public:
    ParticleSolver(float timeStep, float squaredSoftening)
        : timeStep(timeStep), squaredSoftening(squaredSoftening) {}
    virtual ~ParticleSolver() = default;

    virtual void updateParticlePositions(ParticleSystem *particles) = 0;

    // Whether the solver works on the OpenGL buffers through compute shaders
    virtual bool usesGPU() const = 0;

protected:
    const float timeStep;
    const float squaredSoftening;

    // Leapfrog keeps velocities half a step ahead of positions: v(t + dt/2), x(t).
    // Initial conditions give both at t = 0, so the first velocity update only advances
    // half a step. From then on every update is a full step.
    float nextKickStep() {
        const float step = firstStep ? timeStep * 0.5f : timeStep;
        firstStep = false;
        return step;
    }

private:
    bool firstStep = true;
};

#endif //N_BODY_PARTICLESOLVER_H
