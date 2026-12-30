#version 410 core

// One axis of a Gaussian-like blur. The weights add up to about 1.95 rather than 1,
// which brightens the glow.

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D image;
uniform bool horizontal;
uniform float pixelScale; // keeps the glow the same visual size on high-density displays

const int kernelSize = 13;
const float weight[kernelSize] = float[] (
    0.090572, 0.098889, 0.103768, 0.10591,
    0.10512, 0.10137, 0.094814, 0.0857,
    0.074365, 0.061311, 0.047085, 0.032248,
    0.01734
);

void main()
{
    vec2 texel = pixelScale / vec2(textureSize(image, 0));
    vec2 direction = horizontal ? vec2(texel.x, 0.0) : vec2(0.0, texel.y);

    vec3 result = texture(image, TexCoords).rgb * weight[0];
    for (int i = 1; i < kernelSize; i++)
    {
        result += texture(image, TexCoords + direction * i).rgb * weight[i];
        result += texture(image, TexCoords - direction * i).rgb * weight[i];
    }

    FragColor = vec4(result, 1.0);
}
