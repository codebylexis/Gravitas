#version 410 core

// One axis of a Gaussian blur

out vec4 FragColor;

in vec2 TexCoords;

uniform sampler2D image;
uniform vec2 direction; // one step along the axis, in texture coordinates

const int RADIUS = 12;
const float SIGMA = 5.0;

void main()
{
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = -RADIUS; i <= RADIUS; i++)
    {
        float weight = exp(-0.5 * float(i * i) / (SIGMA * SIGMA));
        sum += texture(image, TexCoords + direction * float(i)).rgb * weight;
        total += weight;
    }
    FragColor = vec4(sum / total, 1.0);
}
