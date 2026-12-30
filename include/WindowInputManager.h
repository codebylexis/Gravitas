#ifndef N_BODY_WINDOWINPUTMANAGER_H
#define N_BODY_WINDOWINPUTMANAGER_H

#include "ParticleSimulation.h"
#include "RenderLoop.h"
#include "Window.h"

// Connects keyboard, mouse and window events to the simulation.
// Must stay alive for as long as the window receives events.
class WindowInputManager {
public:
    WindowInputManager(const Window &window, RenderLoop &loop, ParticleSimulation &simulation);

private:
    const Window &window;
    RenderLoop &renderLoop;
    ParticleSimulation &simulation;

    void onKeyPressed(int key);
};

#endif //N_BODY_WINDOWINPUTMANAGER_H
