#ifndef N_BODY_PARTICLEDRAWER_H
#define N_BODY_PARTICLEDRAWER_H

#include <glm/glm.hpp>
#include "Bloom.h"
#include "Camera.h"
#include "ParticleSystem.h"
#include "VertexFragmentShader.h"

// Draws the particles as points colored by speed, with an optional bloom effect
class ParticleDrawer {
public:
    // framebufferSize is in pixels; see Window::getPixelScale() for pixelScale
    ParticleDrawer(glm::vec3 worldDim, glm::ivec2 framebufferSize, float pixelScale);

    void draw(const ParticleSystem &particles, float dt);
    void resize(glm::ivec2 framebufferSize, float pixelScale);

    Camera &getCamera() { return camera; }
    Bloom &getBloom() { return bloom; }
    void togglePerspectiveSize() { perspectiveSize = !perspectiveSize; }

private:
    Camera camera;
    Bloom bloom;
    VertexFragmentShader particleShader;
    float worldSize;
    float pixelScale;
    bool perspectiveSize = false;

    void drawParticles(const ParticleSystem &particles);
};

#endif //N_BODY_PARTICLEDRAWER_H
