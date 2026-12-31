#version 410 core

// Soft round sprite. Sprites are added together in a floating point framebuffer, so dense
// regions become brighter than white; combine_fs.glsl compresses that range for the screen.

out vec4 FragColor;

flat in vec3 light;

void main()
{
    vec2 fromCenter = gl_PointCoord * 2.0 - 1.0;
    float squaredRadius = dot(fromCenter, fromCenter);
    if (squaredRadius > 1.0) discard;
    float falloff = exp(-4.0 * squaredRadius) * (1.0 - squaredRadius);
    FragColor = vec4(light * falloff, 1.0);
}
