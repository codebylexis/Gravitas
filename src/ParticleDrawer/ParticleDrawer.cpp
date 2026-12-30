#include "ParticleDrawer.h"

ParticleDrawer::ParticleDrawer(glm::vec3 worldDim, glm::ivec2 framebufferSize, float pixelScale)
    : camera(framebufferSize, worldDim),
      bloom(framebufferSize),
      particleShader("vertexShader.glsl", "fragmentShader.glsl"),
      worldSize(glm::length(worldDim)),
      pixelScale(pixelScale) {}

void ParticleDrawer::draw(const ParticleSystem &particles, float dt) {
    if (bloom.isActive()) {
        bloom.bindSceneFramebuffer();
        drawParticles(particles);
        bloom.render(pixelScale);
    } else {
        drawParticles(particles);
    }
    camera.update(dt);
}

void ParticleDrawer::drawParticles(const ParticleSystem &particles) {
    glEnable(GL_DEPTH_TEST);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    particleShader.use();
    particleShader.setMat4("modelViewProjection", camera.getViewProjection());
    particleShader.setVec3("cameraPos", camera.getPosition());
    particleShader.setFloat("worldSize", worldSize);
    particleShader.setFloat("pixelScale", pixelScale);
    particleShader.setBool("perspectiveSize", perspectiveSize);
    particleShader.setInt("totalParticles", static_cast<int>(particles.size()));

    particles.bindVertexArray();
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(particles.size()));
}

void ParticleDrawer::resize(glm::ivec2 framebufferSize, float newPixelScale) {
    // Minimizing a window reports a size of zero
    if (framebufferSize.x == 0 || framebufferSize.y == 0) return;

    pixelScale = newPixelScale;
    glViewport(0, 0, framebufferSize.x, framebufferSize.y);
    camera.setAspectRatio(framebufferSize);
    bloom.resize(framebufferSize);
}
