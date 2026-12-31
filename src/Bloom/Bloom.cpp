#include "Bloom.h"
#include <algorithm>
#include <stdexcept>

namespace {
    // The glow is computed at this height whatever the size of the window, which keeps it
    // fast and gives it the same relative size on every screen
    constexpr int BLUR_HEIGHT = 270;
}

Bloom::Bloom(glm::ivec2 size)
    : blurShader("fullscreen_vs.glsl", "blur_fs.glsl"),
      combineShader("fullscreen_vs.glsl", "combine_fs.glsl")
{
    glGenFramebuffers(3, framebuffers);
    glGenTextures(3, textures);
    glGenVertexArrays(1, &emptyVertexArray);
    resize(size);

    for (int i = 0; i < 3; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[i], 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            throw std::runtime_error("The bloom framebuffer is not complete");
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

Bloom::~Bloom() {
    glDeleteFramebuffers(3, framebuffers);
    glDeleteTextures(3, textures);
    glDeleteVertexArrays(1, &emptyVertexArray);
}

void Bloom::resize(glm::ivec2 newSize) {
    size = newSize;
    blurSize = {std::max(1, size.x * BLUR_HEIGHT / size.y), BLUR_HEIGHT};

    for (int i = 0; i < 3; i++) {
        const glm::ivec2 textureSize = i == 0 ? size : blurSize;
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, textureSize.x, textureSize.y, 0, GL_RGBA, GL_FLOAT, nullptr);
        // Mipmaps average the scene down to the size of the blur without skipping pixels
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, i == 0 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
}

void Bloom::bindSceneFramebuffer() const {
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[0]);
}

void Bloom::render() const {
    glDisable(GL_BLEND);
    glBindVertexArray(emptyVertexArray);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glGenerateMipmap(GL_TEXTURE_2D);

    // Blurring one axis at a time gives the same result as a 2D blur for far fewer samples
    glViewport(0, 0, blurSize.x, blurSize.y);
    blurShader.use();
    blurShader.setInt("image", 0);
    for (int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[i + 1]);
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        blurShader.setVec2("direction", i == 0 ? glm::vec2(1.f / blurSize.x, 0.f) : glm::vec2(0.f, 1.f / blurSize.y));
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, size.x, size.y);
    combineShader.use();
    combineShader.setInt("scene", 0);
    combineShader.setInt("blur", 1);
    combineShader.setFloat("intensity", active ? intensity : 0.f);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, textures[2]);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}
