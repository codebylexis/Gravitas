#ifndef N_BODY_BLOOM_H
#define N_BODY_BLOOM_H

#include <glad/glad.h>
#include <glm/glm.hpp>
#include "VertexFragmentShader.h"

// High dynamic range output with a glow effect. The scene is drawn to an off-screen
// floating point image, where light can add up beyond white. A small copy of it is blurred
// horizontally and vertically, added back as glow, and the result is tone mapped to the window.
class Bloom {
public:
    explicit Bloom(glm::ivec2 size);
    ~Bloom();
    Bloom(const Bloom &) = delete;
    Bloom &operator=(const Bloom &) = delete;

    void resize(glm::ivec2 size);

    // Redirects drawing to the off-screen image
    void bindSceneFramebuffer() const;

    // Adds the glow and draws the final image to the window
    void render() const;

    // Without the glow, the image is still tone mapped
    bool isActive() const { return active; }
    void setActive(bool value) { active = value; }
    float getIntensity() const { return intensity; }
    void setIntensity(float value) { intensity = value; }

private:
    bool active = true;
    float intensity = 0.6f;
    glm::ivec2 size{0}, blurSize{0};

    // [0] = scene, [1] and [2] = horizontal and vertical blur
    GLuint framebuffers[3] = {}, textures[3] = {};
    GLuint emptyVertexArray = 0;  // the full-screen triangle needs no vertex data

    VertexFragmentShader blurShader, combineShader;
};

#endif //N_BODY_BLOOM_H
