/* Ordinary loops deliberately left to the compiler's vectorizer. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
#define N 257

NOINLINE void half_add(uint8_t *restrict d, const uint8_t *restrict a,
                       const uint8_t *restrict b, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = ((unsigned)a[i] + b[i] + 1) >> 1;
}

NOINLINE void signed_half(int8_t *restrict d, const int8_t *restrict a,
                          const int8_t *restrict b, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = ((int)a[i] - b[i]) >> 1;
}

NOINLINE void narrow_add(uint8_t *restrict d, const uint16_t *restrict a,
                         const uint16_t *restrict b, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = (uint16_t)(a[i] + b[i] + 128) >> 8;
}

NOINLINE void narrow_sub(uint8_t *restrict d, const uint16_t *restrict a,
                         const uint16_t *restrict b, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = (uint16_t)(a[i] - b[i]) >> 8;
}

NOINLINE void absolute_long(uint16_t *restrict d, const int8_t *restrict a,
                            const int8_t *restrict b, unsigned n)
{
    for (unsigned i = 0; i < n; i++) {
        int difference = (int)a[i] - b[i];
        d[i] += difference < 0 ? -difference : difference;
    }
}

NOINLINE void sign_count(uint32_t *restrict d, const int32_t *restrict a, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = __builtin_clrsb(a[i]);
}

NOINLINE void sign_count64(uint64_t *restrict d, const int64_t *restrict a, unsigned n)
{
    for (unsigned i = 0; i < n; i++) d[i] = __builtin_clrsbll(a[i]);
}

static uint64_t hash(uint64_t h, const void *data, unsigned size)
{
    const uint8_t *bytes = data;
    for (unsigned i = 0; i < size; i++) h = (h ^ bytes[i]) * UINT64_C(1099511628211);
    return h;
}

int main(void)
{
    uint8_t a[N], b[N], out[N];
    uint16_t a16[N], b16[N], out16[N];
    int32_t a32[N]; uint32_t out32[N];
    int64_t a64[N]; uint64_t out64[N];
    const unsigned lengths[] = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, N};
    uint64_t h = UINT64_C(14695981039346656037);
    for (unsigned i = 0; i < N; i++) {
        a[i] = i * 37; b[i] = i * 19 + 127;
        a16[i] = i * 257 + 255; b16[i] = i * 511 + 32768;
        a32[i] = (int32_t)(UINT32_C(0x80000001) >> (i % 32));
        a64[i] = (int64_t)(UINT64_C(0x8000000000000001) >> (i % 64));
        if (i & 1) { a32[i] = ~a32[i]; a64[i] = ~a64[i]; }
    }
    for (unsigned j = 0; j < sizeof(lengths)/sizeof(*lengths); j++) {
        unsigned n = lengths[j];
        memset(out, 0xa5, sizeof(out)); half_add(out, a, b, n);
        h = hash(h, out, sizeof(out));
        memset(out, 0xa5, sizeof(out)); signed_half((int8_t *)out, (int8_t *)a, (int8_t *)b, n);
        h = hash(h, out, sizeof(out));
        memset(out, 0xa5, sizeof(out)); narrow_add(out, a16, b16, n);
        h = hash(h, out, sizeof(out));
        memset(out, 0xa5, sizeof(out)); narrow_sub(out, a16, b16, n);
        h = hash(h, out, sizeof(out));
        memset(out16, 0xa5, sizeof(out16)); absolute_long(out16, (int8_t *)a, (int8_t *)b, n);
        h = hash(h, out16, sizeof(out16));
        memset(out32, 0xa5, sizeof(out32)); sign_count(out32, a32, n);
        h = hash(h, out32, sizeof(out32));
        memset(out64, 0xa5, sizeof(out64)); sign_count64(out64, a64, n);
        h = hash(h, out64, sizeof(out64));
    }
    printf("compiler vector loops: %016llx\n", (unsigned long long)h);
    return 0;
}
