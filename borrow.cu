#define INPUTS const unsigned *sm, const unsigned char *lo, const unsigned char *hi, const unsigned *table, const unsigned *directory, const unsigned *exceptions
__device__ __forceinline__ unsigned get_exponents(int q, INPUTS) {
    unsigned code = lo[q] | (((hi[q/2] >> (4*(q&1))) & 15) << 8);
    if (code < 4032) {
#ifdef COMPACT
        bool loan = ((table[code >> 5] >> (code & 31)) & 1) != 0;
        unsigned exponent_word = 0, tail = 0, ordinal = 0;
        if (loan) {
            #pragma unroll
            for (int i=0;i<4;i++) {
                unsigned digit=(code>>(3*i))&7;
                if (digit!=7) {
                    tail |= (digit>>2)<<ordinal;
                    ordinal++;
                }
            }
        }
        #pragma unroll
        for (int i=0;i<4;i++) {
            unsigned digit=(code>>(3*i))&7;
            unsigned rank=loan ? (digit==7 ? 7+tail : digit&3) : digit;
            unsigned exp=(table[128+(rank>>2)]>>(8*(rank&3)))&255;
            exponent_word |= exp<<(8*i);
        }
        return exponent_word;
#else
        return table[code];
#endif
    }
    return exceptions[directory[q/64] + (code & 63)];
}
__device__ __forceinline__ unsigned bits(unsigned s, unsigned e) {
    return ((s&128)<<8) | ((e&255)<<7) | (s&127);
}
extern "C" __global__ void unpack4(INPUTS, unsigned short *out, int count) {
    int q = blockIdx.x*blockDim.x+threadIdx.x;
    if(q >= count) return;
    unsigned s=sm[q], e=get_exponents(q,sm,lo,hi,table,directory,exceptions);
    #pragma unroll
    for(int i=0;i<4;i++) out[q*4+i]=bits(s>>(8*i),e>>(8*i));
}
extern "C" __global__ void dot4(INPUTS, const unsigned short *x, unsigned short *out, int cols) {
    int t=threadIdx.x;
    float a[4]={};
    for(int j=t;j<cols/4;j+=blockDim.x) {
        int q=blockIdx.x*(cols/4)+j;
        unsigned s=sm[q], e=get_exponents(q,sm,lo,hi,table,directory,exceptions);
        unsigned long long v=((const unsigned long long*)x)[j];
        #pragma unroll
        for(int i=0;i<4;i++) {
            float w=__uint_as_float(bits(s>>(8*i),e>>(8*i))<<16);
            float input=__uint_as_float((unsigned)(v>>(16*i))<<16);
            a[i]=fmaf(w,input,a[i]);
        }
    }
    float sum=(a[0]+a[1])+(a[2]+a[3]);
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
    __shared__ float partial[4];
    if((t&31)==0) partial[t>>5]=sum;
    __syncthreads();
    if(t==0) {
        unsigned b=__float_as_uint((partial[0]+partial[1])+(partial[2]+partial[3]));
        out[blockIdx.x]=(b+0x7fff+((b>>16)&1))>>16;
    }
}
