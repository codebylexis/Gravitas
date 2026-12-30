#ifndef N_BODY_BLOOM_H
#define N_BODY_BLOOM_H

#include <glad/glad.h>
#include <glm/glm.hpp>
#include "VertexFragmentShader.h"

// Glow effect. The scene is drawn to an off-screen framebuffer with two color outputs
// (the image and the bright parts); the bright parts are then blurred horizontally and
// vertically, and finally added on top of the image.
class Bloom {
public:
    explicit Bloom(glm::ivec2 size);
    ~Bloom();
    Bloom(const Bloom &) = delete;
    Bloom &operator=(const Bloom &) = delete;

    void resize(glm::ivec2 size);

    // Redirects drawing to the off-screen framebuffer
    void bindSceneFramebuffer() const;

    // Blurs the bright parts and draws the combined image to the window
    void render(float pixelScale) const;

    bool isActive() const { return active; }
    void setActive(bool value) { active = value; }
    float getIntensity() const { return intensity; }
    void setIntensity(float value) { intensity = value; }

private:
    bool active = true;
    float intensity = 0.4f;

    GLuint sceneFramebuffer = 0, depthBuffer = 0;
    GLuint sceneTextures[2] = {};  // [0] = image, [1] = bright parts
    GLuint blurFramebuffers[2] = {};
    GLuint blurTextures[2] = {};
    GLuint emptyVertexArray = 0;   // the full-screen triangle needs no vertex data

    VertexFragmentShader blurShader, combineShader;
};

#endif //N_BODY_BLOOM_H
