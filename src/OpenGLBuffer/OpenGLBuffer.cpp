#include "OpenGLBuffer.h"

OpenGLBuffer::~OpenGLBuffer() {
    if (id != 0) {
        glDeleteBuffers(1, &id);
    }
}

void OpenGLBuffer::create(GLsizeiptr size, const void *data, GLenum usage) {
    glGenBuffers(1, &id);
    replaceData(size, data, usage);
}

void OpenGLBuffer::replaceData(GLsizeiptr size, const void *data, GLenum usage) {
    glBindBuffer(GL_ARRAY_BUFFER, id);
    glBufferData(GL_ARRAY_BUFFER, size, data, usage);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void OpenGLBuffer::copyFrom(const OpenGLBuffer &source, GLsizeiptr size) {
    glBindBuffer(GL_COPY_READ_BUFFER, source.id);
    glBindBuffer(GL_COPY_WRITE_BUFFER, id);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, size);
}

void OpenGLBuffer::bindBase(GLuint bindingPoint) const {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, bindingPoint, id);
}
