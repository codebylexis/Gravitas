#version 410 core

// Adds the blurred bright parts on top of the scene

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D scene;
uniform sampler2D blur;
uniform float intensity;

void main()
{
    FragColor = vec4(texture(scene, TexCoords).rgb + texture(blur, TexCoords).rgb * intensity, 1.0);
}
