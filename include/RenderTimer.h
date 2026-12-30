#ifndef N_BODY_RENDERTIMER_H
#define N_BODY_RENDERTIMER_H

#include <cstddef>
#include "Window.h"

// Measures frame times and shows them in the window title once per second
class RenderTimer {
public:
    RenderTimer();
    void update(const Window &window, bool paused);
    double getDeltaTime() const { return deltaTime; }
    void printFinalStats() const;

private:
    double deltaTime = 0.0;
    double lastFrameTime;

    // Reset every time the title is updated
    double lastTitleTime;
    size_t framesSinceTitle = 0;

    // Totals over the whole run, not counting the time spent paused
    double totalElapsedTime = 0.0;
    size_t totalIterations = 0;
};

#endif //N_BODY_RENDERTIMER_H
