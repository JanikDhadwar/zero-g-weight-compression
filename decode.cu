__device__ __forceinline__ unsigned word_at(const unsigned *headers,
        const unsigned char *data, int index) {
    unsigned h = headers[index >> 5];
    const unsigned char *p = data + ((h >> 9) * 16u);
    int lane = index & 31;
    if (!(h & 256)) return ((const unsigned short *)p)[lane];
    unsigned sm = p[lane];
    unsigned nibble = (p[32 + (lane & 15)] >> ((lane >> 4) * 4)) & 15;
    unsigned exponent = nibble == 15 ? 0 : (h & 255) + nibble;
    return ((sm & 128) << 8) | (exponent << 7) | (sm & 127);
}
extern "C" __global__ void restore(const unsigned *h, const unsigned char *p,
                                     unsigned short *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = word_at(h, p, i);
}
extern "C" __global__ void product(const unsigned *h, const unsigned char *p,
        const unsigned short *x, unsigned short *y, int rows, int cols) {
    int row = blockIdx.x, token = blockIdx.y, t = threadIdx.x;
    float sum = 0;
    for (int c = t; c < cols; c += 128) {
        float w = __uint_as_float(word_at(h, p, row * cols + c) << 16);
        sum = fmaf(w, __uint_as_float((unsigned)x[token * cols + c] << 16), sum);
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    __shared__ float partial[4];
    if ((t & 31) == 0) partial[t >> 5] = sum;
    __syncthreads();
    if (t == 0) {
        unsigned bits = __float_as_uint((partial[0] + partial[1]) + (partial[2] + partial[3]));
        y[token * rows + row] = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
}
