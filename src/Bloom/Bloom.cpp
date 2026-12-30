#include "Bloom.h"
#include <stdexcept>

Bloom::Bloom(glm::ivec2 size)
    : blurShader("fullscreen_vs.glsl", "blur_fs.glsl"),
      combineShader("fullscreen_vs.glsl", "combine_fs.glsl")
{
    glGenFramebuffers(1, &sceneFramebuffer);
    glGenRenderbuffers(1, &depthBuffer);
    glGenTextures(2, sceneTextures);
    glGenFramebuffers(2, blurFramebuffers);
    glGenTextures(2, blurTextures);
    glGenVertexArrays(1, &emptyVertexArray);

    resize(size);

    glBindFramebuffer(GL_FRAMEBUFFER, sceneFramebuffer);
    for (int i = 0; i < 2; i++) {
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, sceneTextures[i], 0);
    }
    const GLenum outputs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, outputs);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthBuffer);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error("The bloom framebuffer is not complete");
    }

    for (int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, blurFramebuffers[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, blurTextures[i], 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

Bloom::~Bloom() {
    glDeleteFramebuffers(1, &sceneFramebuffer);
    glDeleteRenderbuffers(1, &depthBuffer);
    glDeleteTextures(2, sceneTextures);
    glDeleteFramebuffers(2, blurFramebuffers);
    glDeleteTextures(2, blurTextures);
    glDeleteVertexArrays(1, &emptyVertexArray);
}

void Bloom::resize(glm::ivec2 size) {
    for (const GLuint texture : {sceneTextures[0], sceneTextures[1], blurTextures[0], blurTextures[1]}) {
        glBindTexture(GL_TEXTURE_2D, texture);
        // Floating point, so the glow can go above 1.0 before it is combined
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, size.x, size.y, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glBindRenderbuffer(GL_RENDERBUFFER, depthBuffer);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, size.x, size.y);
}

void Bloom::bindSceneFramebuffer() const {
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFramebuffer);
}

void Bloom::render(float pixelScale) const {
    glDisable(GL_DEPTH_TEST);
    glBindVertexArray(emptyVertexArray);
    glActiveTexture(GL_TEXTURE0);

    // Blurring one axis at a time gives the same result as a 2D blur for far fewer samples
    blurShader.use();
    blurShader.setInt("image", 0);
    blurShader.setFloat("pixelScale", pixelScale);
    for (int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, blurFramebuffers[i]);
        glBindTexture(GL_TEXTURE_2D, i == 0 ? sceneTextures[1] : blurTextures[0]);
        blurShader.setBool("horizontal", i == 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    combineShader.use();
    combineShader.setInt("scene", 0);
    combineShader.setInt("blur", 1);
    combineShader.setFloat("intensity", intensity);
    glBindTexture(GL_TEXTURE_2D, sceneTextures[0]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, blurTextures[1]);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}
