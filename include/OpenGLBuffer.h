#ifndef OPENGLBUFFER_H
#define OPENGLBUFFER_H

#include <glad/glad.h>

// Owns one OpenGL buffer object and deletes it on destruction
class OpenGLBuffer {
public:
    OpenGLBuffer() = default;
    ~OpenGLBuffer();
    OpenGLBuffer(const OpenGLBuffer &) = delete;
    OpenGLBuffer &operator=(const OpenGLBuffer &) = delete;

    // Allocates the buffer. data may be null to leave the contents undefined.
    void create(GLsizeiptr size, const void *data, GLenum usage);

    // Replaces the whole contents. The driver can hand out fresh memory instead of
    // waiting for the previous frame to finish reading the old data.
    void replaceData(GLsizeiptr size, const void *data, GLenum usage);

    // Copies the first `size` bytes of another buffer, entirely on the GPU
    void copyFrom(const OpenGLBuffer &source, GLsizeiptr size);

    // Binds the buffer to a shader storage binding point (requires OpenGL 4.3)
    void bindBase(GLuint bindingPoint) const;

    GLuint getID() const { return id; }

private:
    GLuint id = 0;
};

#endif // OPENGLBUFFER_H
