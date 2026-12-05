// Four consecutive BF16 weights per thread. The stored checkpoint layout is shared
// with the scalar kernel. Each 4-byte sign/mantissa load is aligned.
extern "C" __global__ void vector_product(const unsigned *headers, const unsigned char *data,
        const unsigned short *x, unsigned short *y, int rows, int cols) {
    int row = blockIdx.x, token = blockIdx.y, t = threadIdx.x;
    float accum[4] = {};
    for (int c = 4*t; c < cols; c += 4*128) {
        int i = row * cols + c;
        unsigned h = headers[i >> 5];
        const unsigned char *p = data + ((h >> 9) * 16u);
        int lane = c & 31;
        unsigned short w[4];
        if (h & 256) {
            unsigned sm = *(const unsigned *)(p + lane);
            unsigned codes = *(const unsigned *)(p + 32 + (lane & 15));
            codes >>= (lane >> 4)*4;
            #pragma unroll
            for (int k=0; k<4; ++k) {
                unsigned s = (sm >> (8*k)) & 255;
                unsigned e = (codes >> (8*k)) & 15;
                w[k] = ((s & 128) << 8) | ((e == 15 ? 0 : (h & 255)+e) << 7) | (s & 127);
            }
        } else {
            unsigned long long raw = *(const unsigned long long *)(p + lane*2);
            #pragma unroll
            for (int k=0; k<4; ++k) w[k] = raw >> (16*k);
        }
        unsigned long long xv = *(const unsigned long long *)(x + token*cols + c);
        #pragma unroll
        for (int k=0; k<4; ++k) {
            float a = __uint_as_float((unsigned)w[k] << 16);
            float b = __uint_as_float((unsigned)(xv >> (16*k)) << 16);
            accum[k] = fmaf(a,b,accum[k]);
        }
    }
    float sum = (accum[0]+accum[1]) + (accum[2]+accum[3]);
    for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffff,sum,d);
    __shared__ float partial[4];
    if ((t&31)==0) partial[t>>5]=sum;
    __syncthreads();
    if (t==0) {
        unsigned bits = __float_as_uint((partial[0]+partial[1])+(partial[2]+partial[3]));
        y[token*rows+row]=(bits+0x7fff+((bits>>16)&1))>>16;
    }
}
