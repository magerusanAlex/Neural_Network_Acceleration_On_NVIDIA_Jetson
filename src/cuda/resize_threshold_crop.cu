// Un fir per pixel de masca. Combina upsample biliniar, pragul zero si crop.
// Echivalent cu align_corners=false; chenarele sunt in coordonate 640x640.
extern "C" __global__ void resize_threshold_crop(
    const float* logits, const float* boxes, unsigned char* masks,
    int count, int height, int width, int out_h, int out_w)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = out_h * out_w;
    if (index >= count * plane) return;
    const int mask = index / plane;
    const int pixel = index % plane;
    const int y = pixel / out_w, x = pixel % out_w;
    const float* box = boxes + mask * 4;
    if (x < box[0] || x >= box[2] || y < box[1] || y >= box[3]) {
        masks[index] = 0;
        return;
    }
    const float sy = fmaxf(0.0f, ((float)height / out_h) * (y + 0.5f) - 0.5f);
    const float sx = fmaxf(0.0f, ((float)width / out_w) * (x + 0.5f) - 0.5f);
    const int y0 = (int)sy, x0 = (int)sx;
    const int y1 = min(y0 + 1, height - 1), x1 = min(x0 + 1, width - 1);
    const float wy = sy - y0, wx = sx - x0;
    const float* src = logits + mask * height * width;
    const float value = (1.0f - wy) * ((1.0f - wx) * src[y0 * width + x0] + wx * src[y0 * width + x1])
                      + wy * ((1.0f - wx) * src[y1 * width + x0] + wx * src[y1 * width + x1]);
    masks[index] = value > 0.0f;
}
