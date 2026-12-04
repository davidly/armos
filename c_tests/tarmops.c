// Regression tests for scalar moves/rounding, pairwise min/max, and unsigned widening multiply.
// Inputs and expected floating results are bit patterns so -Ofast cannot change the oracle.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits>

static unsigned checks;
static void check( const char * name, const void * actual, const void * expected )
{
    if ( memcmp( actual, expected, 16 ) )
    {
        fprintf( stderr, "%s failed at check %u\n", name, checks );
        exit( 1 );
    }
    checks++;
}

#define ROUND_OP( TYPE, DEST ) \
    asm volatile( "ldr q0, [%0]\n\t" \
                  "movi v1.16b, #255\n\t" \
                  "frintn " #TYPE #DEST ", " #TYPE "0\n\t" \
                  "str q" #DEST ", [%1]" \
                  : : "r"( input ), "r"( actual ) : "v0", "v1", "memory" )

struct RoundCase { uint64_t input, expected; };
static const RoundCase double_cases[] = {
    { UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x8000000000000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x3fd0000000000000), UINT64_C(0x0) },
    { UINT64_C(0xbfd0000000000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x3fe0000000000000), UINT64_C(0x0) },
    { UINT64_C(0xbfe0000000000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x3ff8000000000000), UINT64_C(0x4000000000000000) },
    { UINT64_C(0xbff8000000000000), UINT64_C(0xc000000000000000) },
    { UINT64_C(0x4004000000000000), UINT64_C(0x4000000000000000) },
    { UINT64_C(0xc004000000000000), UINT64_C(0xc000000000000000) },
    { UINT64_C(0x400c000000000000), UINT64_C(0x4010000000000000) },
    { UINT64_C(0xc00c000000000000), UINT64_C(0xc010000000000000) },
    { UINT64_C(0x4002000000000000), UINT64_C(0x4000000000000000) },
    { UINT64_C(0xc002000000000000), UINT64_C(0xc000000000000000) },
    { UINT64_C(0x4006000000000000), UINT64_C(0x4008000000000000) },
    { UINT64_C(0xc006000000000000), UINT64_C(0xc008000000000000) },
    { UINT64_C(0x7ff0000000000000), UINT64_C(0x7ff0000000000000) },
    { UINT64_C(0xfff0000000000000), UINT64_C(0xfff0000000000000) },
    { UINT64_C(0x4330000000000001), UINT64_C(0x4330000000000001) },
    { UINT64_C(0x7ff8000000000123), UINT64_C(0x7ff8000000000123) },
};
static const RoundCase float_cases[] = {
    { UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x80000000), UINT64_C(0x80000000) },
    { UINT64_C(0x3e800000), UINT64_C(0x0) },
    { UINT64_C(0xbe800000), UINT64_C(0x80000000) },
    { UINT64_C(0x3f000000), UINT64_C(0x0) },
    { UINT64_C(0xbf000000), UINT64_C(0x80000000) },
    { UINT64_C(0x3fc00000), UINT64_C(0x40000000) },
    { UINT64_C(0xbfc00000), UINT64_C(0xc0000000) },
    { UINT64_C(0x40200000), UINT64_C(0x40000000) },
    { UINT64_C(0xc0200000), UINT64_C(0xc0000000) },
    { UINT64_C(0x40600000), UINT64_C(0x40800000) },
    { UINT64_C(0xc0600000), UINT64_C(0xc0800000) },
    { UINT64_C(0x40100000), UINT64_C(0x40000000) },
    { UINT64_C(0xc0100000), UINT64_C(0xc0000000) },
    { UINT64_C(0x40300000), UINT64_C(0x40400000) },
    { UINT64_C(0xc0300000), UINT64_C(0xc0400000) },
    { UINT64_C(0x7f800000), UINT64_C(0x7f800000) },
    { UINT64_C(0xff800000), UINT64_C(0xff800000) },
    { UINT64_C(0x4b000001), UINT64_C(0x4b000001) },
    { UINT64_C(0x7fc00123), UINT64_C(0x7fc00123) },
};

static void test_round()
{
    uint64_t original;
    asm volatile( "mrs %0, fpcr" : "=r"( original ) );
    for ( unsigned mode = 0; mode < 4; mode++ )
    {
        uint64_t fpcr = ( original & ~( UINT64_C(3) << 22 ) ) | ( (uint64_t) mode << 22 );
        asm volatile( "msr fpcr, %0" : : "r"( fpcr ) );
        for ( unsigned precision = 0; precision < 2; precision++ )
        {
            const RoundCase * cases = precision ? double_cases : float_cases;
            unsigned count = precision ? sizeof(double_cases)/sizeof(*double_cases) : sizeof(float_cases)/sizeof(*float_cases);
            unsigned width = precision ? 8 : 4;
            for ( unsigned c = 0; c < count; c++ )
                for ( unsigned alias = 0; alias < 2; alias++ )
                {
                    uint8_t input[16], expected[16] = {}, actual[16];
                    memset( input, 0xa5, 16 );
                    memcpy( input, &cases[c].input, width );
                    memcpy( expected, &cases[c].expected, width );
                    if ( precision )
                    {
                        if ( alias ) { ROUND_OP( d, 0 ); } else { ROUND_OP( d, 1 ); }
                    }
                    else
                    {
                        if ( alias ) { ROUND_OP( s, 0 ); } else { ROUND_OP( s, 1 ); }
                    }
                    check( precision ? "frintn d" : "frintn s", actual, expected );
                }
        }
    }
    asm volatile( "msr fpcr, %0" : : "r"( original ) );
}

#define PAIR_OP( OP, ARR, DEST ) \
    asm volatile( "ldr q0, [%0]\n\tldr q1, [%1]\n\t" \
                  "movi v2.16b, #255\n\t" \
                  #OP " v" #DEST "." #ARR ", v0." #ARR ", v1." #ARR "\n\t" \
                  "str q" #DEST ", [%2]" \
                  : : "r"( lhs ), "r"( rhs ), "r"( actual ) : "v0", "v1", "v2", "memory" )

#define DEFINE_PAIR( NAME, OP, ARR ) \
    static void NAME( const void * lhs, const void * rhs, void * actual, unsigned alias ) \
    { \
        if ( alias == 0 ) { PAIR_OP( OP, ARR, 0 ); } \
        else if ( alias == 1 ) { PAIR_OP( OP, ARR, 1 ); } \
        else { PAIR_OP( OP, ARR, 2 ); } \
    }
DEFINE_PAIR( sminp_8b, sminp, 8b )
DEFINE_PAIR( smaxp_8b, smaxp, 8b )
DEFINE_PAIR( sminp_16b, sminp, 16b )
DEFINE_PAIR( smaxp_16b, smaxp, 16b )
DEFINE_PAIR( sminp_4h, sminp, 4h )
DEFINE_PAIR( smaxp_4h, smaxp, 4h )
DEFINE_PAIR( sminp_8h, sminp, 8h )
DEFINE_PAIR( smaxp_8h, smaxp, 8h )
DEFINE_PAIR( sminp_2s, sminp, 2s )
DEFINE_PAIR( smaxp_2s, smaxp, 2s )
DEFINE_PAIR( sminp_4s, sminp, 4s )
DEFINE_PAIR( smaxp_4s, smaxp, 4s )

template <class T> static void test_pair( const char * name,
    void (*operation)( const void *, const void *, void *, unsigned ), unsigned bytes, bool minimum )
{
    T lhs[16/sizeof(T)], rhs[16/sizeof(T)];
    const T values[] = { std::numeric_limits<T>::min(), std::numeric_limits<T>::max(), -1, 0, 1, -7, 7, -2 };
    for ( unsigned phase = 0; phase < 8; phase++ )
    {
        for ( unsigned e = 0; e < 16/sizeof(T); e++ )
        {
            lhs[e] = values[( e + phase ) % 8];
            rhs[e] = values[( 7 - ( e % 8 ) + phase ) % 8];
        }
        T expected[16/sizeof(T)] = {};
        unsigned elements = bytes/sizeof(T);
        for ( unsigned e = 0; e < elements; e++ )
        {
            const T * source = e < elements/2 ? lhs : rhs;
            unsigned pair = 2 * ( e % ( elements/2 ) );
            // Volatile scalar reads keep the oracle independent of vector min/max codegen.
            volatile T a = source[pair], b = source[pair+1];
            expected[e] = minimum ? ( a < b ? a : b ) : ( a > b ? a : b );
        }
        for ( unsigned alias = 0; alias < 3; alias++ )
        {
            T actual[16/sizeof(T)];
            operation( lhs, rhs, actual, alias );
            check( name, actual, expected );
        }
    }
}

struct ConvertCase { uint64_t input, expected32, expected64; };
static const ConvertCase float_converts[] = {
    { UINT64_C(0x0), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x80000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x3f000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0xbf000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x3fc00000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xbfc00000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x40200000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xc0200000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x40600000), UINT64_C(0x4), UINT64_C(0x4) },
    { UINT64_C(0xc0600000), UINT64_C(0xfffffffc), UINT64_C(0xfffffffffffffffc) },
    { UINT64_C(0x40100000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xc0100000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x40300000), UINT64_C(0x3), UINT64_C(0x3) },
    { UINT64_C(0xc0300000), UINT64_C(0xfffffffd), UINT64_C(0xfffffffffffffffd) },
    { UINT64_C(0x4f000000), UINT64_C(0x7fffffff), UINT64_C(0x80000000) },
    { UINT64_C(0x4f000000), UINT64_C(0x7fffffff), UINT64_C(0x80000000) },
    { UINT64_C(0xcf000000), UINT64_C(0x80000000), UINT64_C(0xffffffff80000000) },
    { UINT64_C(0xcf000000), UINT64_C(0x80000000), UINT64_C(0xffffffff80000000) },
    { UINT64_C(0x5f000000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0x5f000000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xdf000000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0xdf000000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x5f800000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xdf800000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x7f800000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xff800000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x7fc00000), UINT64_C(0x0), UINT64_C(0x0) },
};
static const ConvertCase double_converts[] = {
    { UINT64_C(0x0), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x8000000000000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x3fe0000000000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0xbfe0000000000000), UINT64_C(0x0), UINT64_C(0x0) },
    { UINT64_C(0x3ff8000000000000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xbff8000000000000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x4004000000000000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xc004000000000000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x400c000000000000), UINT64_C(0x4), UINT64_C(0x4) },
    { UINT64_C(0xc00c000000000000), UINT64_C(0xfffffffc), UINT64_C(0xfffffffffffffffc) },
    { UINT64_C(0x4002000000000000), UINT64_C(0x2), UINT64_C(0x2) },
    { UINT64_C(0xc002000000000000), UINT64_C(0xfffffffe), UINT64_C(0xfffffffffffffffe) },
    { UINT64_C(0x4006000000000000), UINT64_C(0x3), UINT64_C(0x3) },
    { UINT64_C(0xc006000000000000), UINT64_C(0xfffffffd), UINT64_C(0xfffffffffffffffd) },
    { UINT64_C(0x41dfffffffc00000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffff) },
    { UINT64_C(0x41e0000000000000), UINT64_C(0x7fffffff), UINT64_C(0x80000000) },
    { UINT64_C(0xc1e0000000000000), UINT64_C(0x80000000), UINT64_C(0xffffffff80000000) },
    { UINT64_C(0xc1e0000000200000), UINT64_C(0x80000000), UINT64_C(0xffffffff7fffffff) },
    { UINT64_C(0x43dfffffffffffff), UINT64_C(0x7fffffff), UINT64_C(0x7ffffffffffffc00) },
    { UINT64_C(0x43e0000000000000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xc3e0000000000000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0xc3e0000000000001), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x43f0000000000000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xc3f0000000000000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x7ff0000000000000), UINT64_C(0x7fffffff), UINT64_C(0x7fffffffffffffff) },
    { UINT64_C(0xfff0000000000000), UINT64_C(0x80000000), UINT64_C(0x8000000000000000) },
    { UINT64_C(0x7ff8000000000000), UINT64_C(0x0), UINT64_C(0x0) },
};

#define CONVERT_OP( TYPE, WIDTH ) \
    asm volatile( "ldr q0, [%1]\n\tmov x1, #-1\n\t" \
                  "fcvtns " #WIDTH "1, " #TYPE "0\n\tmov %0, x1" \
                  : "=r"( actual ) : "r"( &cases[c].input ) : "x1", "v0", "memory" )
#define CONVERT_ZR( TYPE, WIDTH ) \
    asm volatile( "ldr q0, [%2]\n\tmov %0, sp\n\t" \
                  "fcvtns " #WIDTH "zr, " #TYPE "0\n\tmov %1, sp" \
                  : "=&r"( before ), "=&r"( after ) : "r"( &cases[c].input ) : "v0", "memory" )

static void test_convert()
{
    uint64_t original;
    asm volatile( "mrs %0, fpcr" : "=r"( original ) );
    for ( unsigned mode = 0; mode < 4; mode++ )
    {
        uint64_t fpcr = ( original & ~( UINT64_C(3) << 22 ) ) | ( (uint64_t) mode << 22 );
        asm volatile( "msr fpcr, %0" : : "r"( fpcr ) );
        for ( unsigned precision = 0; precision < 2; precision++ )
        {
            const ConvertCase * cases = precision ? double_converts : float_converts;
            unsigned count = precision ? sizeof(double_converts)/sizeof(*double_converts) : sizeof(float_converts)/sizeof(*float_converts);
            for ( unsigned c = 0; c < count; c++ )
                for ( unsigned wide = 0; wide < 2; wide++ )
                {
                    uint64_t actual, before, after;
                    if ( precision )
                    {
                        if ( wide ) { CONVERT_OP( d, x ); CONVERT_ZR( d, x ); }
                        else { CONVERT_OP( d, w ); CONVERT_ZR( d, w ); }
                    }
                    else
                    {
                        if ( wide ) { CONVERT_OP( s, x ); CONVERT_ZR( s, x ); }
                        else { CONVERT_OP( s, w ); CONVERT_ZR( s, w ); }
                    }
                    uint64_t expected = wide ? cases[c].expected64 : cases[c].expected32;
                    if ( actual != expected || before != after )
                    {
                        fprintf( stderr, "fcvtns failed: precision %u, wide %u, case %u\n", precision, wide, c );
                        exit( 1 );
                    }
                    checks++;
                }
        }
    }
    asm volatile( "msr fpcr, %0" : : "r"( original ) );
}


// Widening multiplication always produces 128 bits, using the low or high source half.
#define UMULL_OP( OP, DST_ARR, SRC_ARR, DEST ) \
    asm volatile( "ldr q0, [%0]\n\tldr q1, [%1]\n\t" \
                  "movi v2.16b, #255\n\t" \
                  #OP " v" #DEST "." #DST_ARR ", v0." #SRC_ARR ", v1." #SRC_ARR "\n\t" \
                  "str q" #DEST ", [%2]" \
                  : : "r"( lhs ), "r"( rhs ), "r"( actual ) : "v0", "v1", "v2", "memory" )
#define DEFINE_UMULL( NAME, OP, DST_ARR, SRC_ARR ) \
    static void NAME( const void * lhs, const void * rhs, void * actual, unsigned alias ) \
    { \
        if ( alias == 0 ) { UMULL_OP( OP, DST_ARR, SRC_ARR, 0 ); } \
        else if ( alias == 1 ) { UMULL_OP( OP, DST_ARR, SRC_ARR, 1 ); } \
        else { UMULL_OP( OP, DST_ARR, SRC_ARR, 2 ); } \
    }
DEFINE_UMULL( umull_8, umull, 8h, 8b )
DEFINE_UMULL( umull2_8, umull2, 8h, 16b )
DEFINE_UMULL( umull_16, umull, 4s, 4h )
DEFINE_UMULL( umull2_16, umull2, 4s, 8h )
DEFINE_UMULL( umull_32, umull, 2d, 2s )
DEFINE_UMULL( umull2_32, umull2, 2d, 4s )

template <class T, class Wide> static void test_umull( const char * name,
    void (*operation)( const void *, const void *, void *, unsigned ), bool high )
{
    T lhs[16/sizeof(T)], rhs[16/sizeof(T)];
    const T values[] = { 0, 1, std::numeric_limits<T>::max(),
        (T) ( UINT64_C(1) << ( 8*sizeof(T)-1 ) ), (T) 0x4ec4ec4f, (T) 0xffff, 7, 26 };
    for ( unsigned phase = 0; phase < 8; phase++ )
    {
        for ( unsigned e = 0; e < 16/sizeof(T); e++ )
        {
            lhs[e] = values[( e + phase ) % 8];
            rhs[e] = values[( 7 - ( e % 8 ) + phase ) % 8];
        }
        Wide expected[16/sizeof(Wide)];
        unsigned elements = 8/sizeof(T);
        for ( unsigned e = 0; e < elements; e++ )
        {
            unsigned source = ( high ? elements : 0 ) + e;
            // Scalar volatile operands prevent the compiler from using the instruction under test.
            volatile uint64_t a = lhs[source], b = rhs[source];
            expected[e] = (Wide) ( a * b );
        }
        for ( unsigned alias = 0; alias < 3; alias++ )
        {
            Wide actual[16/sizeof(Wide)];
            operation( lhs, rhs, actual, alias );
            check( name, actual, expected );
        }
    }
}

// Scalar FMOV clears the unused vector lanes, even when source == destination.
// GCC uses an S-register self-move before a vector tail reduction in -Ofast mm.
#define FMOV_SCALAR( OPCODE ) \
    asm volatile( "ldr q0, [%0]\n\tldr q1, [%0]\n\t" \
                  ".inst %c2\n\tstr q0, [%1]" \
                  : : "r"( input ), "r"( actual ), "i"( OPCODE ) : "v0", "v1", "memory" )

static void test_scalar_fmov()
{
    const uint64_t patterns[] = {
        0, UINT64_MAX, UINT64_C(0x8000000080008000),
        UINT64_C(0x7ff800007fc07e01), UINT64_C(0x7ff000007f807c01),
        UINT64_C(0x3ff000003f803c00), UINT64_C(0x0123456789abcdef),
        UINT64_C(0xfedcba9876543210)
    };
    for ( unsigned width = 2; width <= 8; width *= 2 )
        for ( unsigned pattern = 0; pattern < sizeof(patterns)/sizeof(*patterns); pattern++ )
            for ( unsigned alias = 0; alias < 2; alias++ )
            {
                uint64_t input[2] = { patterns[pattern], UINT64_C(0x8877665544332211) };
                uint64_t actual[2], expected[2] = { 0, 0 };
                memcpy( expected, input, width );
                // Raw encodings let the half-precision move be tested with the
                // suite's ARMv8-A assembler settings as well as on native M3.
                if ( width == 2 )
                {
                    if ( alias ) { FMOV_SCALAR( 0x1ee04000 ); }
                    else { FMOV_SCALAR( 0x1ee04020 ); }
                }
                else if ( width == 4 )
                {
                    if ( alias ) { FMOV_SCALAR( 0x1e204000 ); }
                    else { FMOV_SCALAR( 0x1e204020 ); }
                }
                else
                {
                    if ( alias ) { FMOV_SCALAR( 0x1e604000 ); }
                    else { FMOV_SCALAR( 0x1e604020 ); }
                }
                check( "scalar fmov", actual, expected );
            }
}

int main()
{
    test_scalar_fmov();
    test_round();
    test_convert();
    test_pair<int8_t>( "sminp 8b", sminp_8b, 8, true );
    test_pair<int8_t>( "smaxp 8b", smaxp_8b, 8, false );
    test_pair<int8_t>( "sminp 16b", sminp_16b, 16, true );
    test_pair<int8_t>( "smaxp 16b", smaxp_16b, 16, false );
    test_pair<int16_t>( "sminp 4h", sminp_4h, 8, true );
    test_pair<int16_t>( "smaxp 4h", smaxp_4h, 8, false );
    test_pair<int16_t>( "sminp 8h", sminp_8h, 16, true );
    test_pair<int16_t>( "smaxp 8h", smaxp_8h, 16, false );
    test_pair<int32_t>( "sminp 2s", sminp_2s, 8, true );
    test_pair<int32_t>( "smaxp 2s", smaxp_2s, 8, false );
    test_pair<int32_t>( "sminp 4s", sminp_4s, 16, true );
    test_pair<int32_t>( "smaxp 4s", smaxp_4s, 16, false );
    test_umull<uint8_t, uint16_t>( "umull_8", umull_8, false );
    test_umull<uint8_t, uint16_t>( "umull2_8", umull2_8, true );
    test_umull<uint16_t, uint32_t>( "umull_16", umull_16, false );
    test_umull<uint16_t, uint32_t>( "umull2_16", umull2_16, true );
    test_umull<uint32_t, uint64_t>( "umull_32", umull_32, false );
    test_umull<uint32_t, uint64_t>( "umull2_32", umull2_32, true );
    printf( "ARM instruction regression: %u checks passed\n", checks );
    return 0;
}
