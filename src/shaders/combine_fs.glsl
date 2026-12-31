#version 410 core

// Adds the glow to the scene and maps the high dynamic range to what a screen can show

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D scene;
uniform sampler2D blur;
uniform float intensity; // zero when bloom is off

// Fit of the ACES film curve by Krzysztof Narkowicz
vec3 toneMap(vec3 x){
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main()
{
    vec3 light = texture(scene, TexCoords).rgb + texture(blur, TexCoords).rgb * intensity;
    FragColor = vec4(pow(toneMap(light), vec3(1.0 / 2.2)), 1.0);
}
