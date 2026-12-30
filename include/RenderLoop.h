#ifndef N_BODY_RENDERLOOP_H
#define N_BODY_RENDERLOOP_H

#include "ParticleSimulation.h"
#include "Window.h"

// Main loop: advance the simulation, draw, present, handle input.
// While paused the physics stops but drawing continues, so the camera stays interactive.
class RenderLoop {
public:
    explicit RenderLoop(const Window &window) : window(window) {}
    void run(ParticleSimulation &simulation);
    void togglePause() { paused = !paused; }

private:
    const Window &window;
    bool paused = true;  // so the initial configuration can be inspected
};

#endif //N_BODY_RENDERLOOP_H
