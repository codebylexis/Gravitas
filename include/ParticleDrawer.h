#ifndef N_BODY_PARTICLEDRAWER_H
#define N_BODY_PARTICLEDRAWER_H

#include <glm/glm.hpp>
#include "Bloom.h"
#include "Camera.h"
#include "ParticleSystem.h"
#include "VertexFragmentShader.h"

// Draws the particles as soft points of light, colored by kind and speed. Dark matter is
// not drawn.
class ParticleDrawer {
public:
    // framebufferSize is in pixels
    ParticleDrawer(glm::vec3 worldDim, glm::ivec2 framebufferSize);

    void draw(const ParticleSystem &particles, float dt);
    void resize(glm::ivec2 framebufferSize);

    Camera &getCamera() { return camera; }
    Bloom &getBloom() { return bloom; }
    void togglePerspectiveSize() { perspectiveSize = !perspectiveSize; }

private:
    Camera camera;
    Bloom bloom;
    VertexFragmentShader particleShader;
    float worldSize;
    float framebufferHeight;
    bool perspectiveSize = true;
};

#endif //N_BODY_PARTICLEDRAWER_H
