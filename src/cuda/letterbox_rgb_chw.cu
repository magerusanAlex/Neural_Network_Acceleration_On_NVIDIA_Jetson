// YOLO26n-seg: un fir per pixel de iesire, trei plane RGB contigue.
// Geometrie align_corners=false; cuantizare uint8 cu rotunjire ties-to-even.
extern "C" __global__ void letterbox_rgb_chw(
    const unsigned char* input, float* output,
    int height, int width, int resized_h, int resized_w,
    int top, int left, int size)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = size * size;
    if (index >= plane) return;
    const int y = index / size - top;
    const int x = index % size - left;
    if (y < 0 || y >= resized_h || x < 0 || x >= resized_w) {
        for (int c = 0; c < 3; ++c) output[c * plane + index] = 114.0f / 255.0f;
        return;
    }
    const float sy = fmaxf(0.0f, ((float)height / resized_h) * (y + 0.5f) - 0.5f);
    const float sx = fmaxf(0.0f, ((float)width / resized_w) * (x + 0.5f) - 0.5f);
    const int y0 = (int)sy, x0 = (int)sx;
    const int y1 = min(y0 + 1, height - 1), x1 = min(x0 + 1, width - 1);
    const float wy = sy - y0, wx = sx - x0;
    for (int rgb = 0; rgb < 3; ++rgb) {
        const int bgr = 2 - rgb;
        const float a = input[(y0 * width + x0) * 3 + bgr];
        const float b = input[(y0 * width + x1) * 3 + bgr];
        const float c = input[(y1 * width + x0) * 3 + bgr];
        const float d = input[(y1 * width + x1) * 3 + bgr];
        const float value = (1.0f - wy) * ((1.0f - wx) * a + wx * b)
                          + wy * ((1.0f - wx) * c + wx * d);
        output[rgb * plane + index] = (float)__float2int_rn(value) / 255.0f;
    }
}
