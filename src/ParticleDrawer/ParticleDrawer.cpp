#include "ParticleDrawer.h"

ParticleDrawer::ParticleDrawer(glm::vec3 worldDim, glm::ivec2 framebufferSize)
    : camera(framebufferSize, worldDim),
      bloom(framebufferSize),
      particleShader("vertexShader.glsl", "fragmentShader.glsl"),
      worldSize(glm::length(worldDim)),
      framebufferHeight(static_cast<float>(framebufferSize.y)) {}

void ParticleDrawer::draw(const ParticleSystem &particles, float dt) {
    bloom.bindSceneFramebuffer();
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Light adds up, so the drawing order doesn't matter and no depth test is needed
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);

    particleShader.use();
    particleShader.setMat4("modelViewProjection", camera.getViewProjection());
    particleShader.setVec3("cameraPos", camera.getPosition());
    particleShader.setFloat("worldSize", worldSize);
    particleShader.setFloat("pixelsPerRadian", framebufferHeight / camera.getFieldOfView());
    particleShader.setBool("perspectiveSize", perspectiveSize);
    particleShader.setInt("totalParticles", static_cast<int>(particles.size()));

    particles.bindVertexArray();
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(particles.size()));

    bloom.render();
    camera.update(dt);
}

void ParticleDrawer::resize(glm::ivec2 framebufferSize) {
    // Minimizing a window reports a size of zero
    if (framebufferSize.x == 0 || framebufferSize.y == 0) return;

    framebufferHeight = static_cast<float>(framebufferSize.y);
    glViewport(0, 0, framebufferSize.x, framebufferSize.y);
    camera.setAspectRatio(framebufferSize);
    bloom.resize(framebufferSize);
}
