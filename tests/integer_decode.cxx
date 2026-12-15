// Check scalar bit operations, every valid logical mask, and unsigned bitfield ranges.
#include "arm64.cxx"
CDJLTrace tracer;
struct RejectedInstruction {};
static bool expect_rejection = false;
void emulator_invoke_svc( Arm64 & cpu ) { cpu.end_emulation(); }
const char * emulator_symbol_lookup( uint64_t, uint64_t & offset ) { offset = 0; return ""; }
void emulator_hard_termination( Arm64 &, const char * message, uint64_t value )
{
    if ( expect_rejection && 0 == strcmp( message, "opcode not handled:" ) ) throw RejectedInstruction();
    fprintf( stderr, "%s %llx\n", message, (unsigned long long) value ); exit( 1 );
}
static void check( bool ok ) { if ( !ok ) { fputs( "integer decode mismatch\n", stderr ); exit( 1 ); } }
static void put( std::vector<uint8_t> & mem, size_t offset, uint32_t instruction )
{ for ( unsigned b = 0; b < 4; b++ ) mem[offset+b] = (uint8_t) (instruction >> (8*b)); }
int main()
{
    unsigned masks = 0, fields = 0;
    for ( unsigned width = 32; width <= 64; width += 32 )
        for ( unsigned size = 2; size <= width; size *= 2 )
            for ( unsigned ones = 1; ones < size; ones++ )
                for ( unsigned rotation = 0; rotation < 64; rotation++ )
                {
                    uint64_t expected = 0;
                    for ( unsigned bit = 0; bit < width; bit++ )
                        if ( (bit + rotation) % size < ones ) expected |= 1ull << bit;
                    unsigned encoding = (size == 64 ? 4096 : 0) | (rotation << 6) | (((0u - 2*size) | (ones-1)) & 63);
                    check( decode_logical_immediate( encoding, width ) == expected );
                    masks++;
                }
    std::vector<uint8_t> memory(4096);
    put( memory, 4, 0xd4000001 ); // svc: return after the tested instruction
    Arm64 cpu( memory, 0, 0, 1024, 4096 );
    const uint64_t values[] = { 0, ~0ull, 1, 1ull << 63, 0x123456789abcdef0ull, 0xaaaaaaaa55555555ull };
    for ( unsigned width = 32; width <= 64; width += 32 )
        for ( unsigned r = 0; r < width; r++ )
            for ( unsigned s = 0; s < width; s++ )
                for ( uint64_t value : values )
                    for ( unsigned mode = 0; mode < 4; mode++ )
                    {
                        unsigned n = mode == 2 ? 31 : 1, d = mode == 3 ? 31 : mode == 1 ? 1 : 0;
                        put( memory, 0, (width == 64 ? 0xd3400000u : 0x53000000u) | (r << 16) | (s << 10) | (n << 5) | d );
                        cpu.pc = 0; cpu.regs[0] = 0xfeedfacecafebeefull; cpu.regs[1] = value; cpu.regs[31] = 4096;
                        cpu.fN = true; cpu.fZ = false; cpu.fC = true; cpu.fV = true;
                        uint64_t source = n == 31 ? 0 : value, expected = 0;
                        // Bit-by-bit model, independent of the implementation's shifts and masks.
                        for ( unsigned bit = 0; bit < width; bit++ )
                        {
                            unsigned source_bit = (bit + r) % width;
                            bool in_field = s >= r ? bit <= s-r : bit >= width-r && bit <= width-r+s;
                            if ( in_field && ((source >> source_bit) & 1) ) expected |= 1ull << bit;
                        }
                        check( cpu.run() == 2 );
                        check( cpu.regs[d] == (d == 31 ? 4096 : expected) );
                        check( cpu.fN && !cpu.fZ && cpu.fC && cpu.fV );
                        fields++;
                    }
    std::vector<uint64_t> scalar_values( values, values + 6 );
    for ( unsigned bit = 0; bit < 64; bit++ )
    {
        scalar_values.push_back( 1ull << bit );
        scalar_values.push_back( ~( 1ull << bit ) );
    }
    uint64_t random = 0x123456789abcdef0ull;
    for ( unsigned i = 0; i < 256; i++ )
    {
        random ^= random << 13; random ^= random >> 7; random ^= random << 17;
        scalar_values.push_back( random );
    }
    unsigned scalar_cases = 0;
    for ( unsigned width = 32; width <= 64; width += 32 )
        for ( unsigned kind = 0; kind < 6; kind++ )
            for ( uint64_t value : scalar_values )
                for ( unsigned mode = 0; mode < 4; mode++ )
                {
                    if ( width == 32 && kind == 3 ) continue; // REV64 has no 32-bit form
                    unsigned n = mode == 2 ? 31 : 1, d = mode == 3 ? 31 : mode == 1 ? 1 : 0;
                    put( memory, 0, 0x5ac00000u | (width == 64 ? 0x80000000u : 0) | (kind << 10) | (n << 5) | d );
                    cpu.pc = 0; cpu.regs[0] = ~0ull; cpu.regs[1] = value; cpu.regs[31] = 4096;
                    cpu.fN = true; cpu.fZ = false; cpu.fC = true; cpu.fV = true;
                    uint64_t source = n == 31 ? 0 : value, expected = 0;
                    if ( kind == 0 ) // RBIT: construct each output bit independently
                    {
                        for ( unsigned bit = 0; bit < width; bit++ )
                            if ( (source >> bit) & 1 ) expected |= 1ull << (width - 1 - bit);
                    }
                    else if ( kind == 5 ) // CLS: compare each leading bit to the sign bit
                    {
                        const bool sign = ( 0 != ( source & ( 1ull << (width-1) ) ) );
                        for ( unsigned bit = width-1; bit && ( ( 0 != ( source & (1ull << (bit-1)) ) ) == sign ); bit-- ) expected++;
                    }
                    else if ( kind == 4 ) // CLZ: count from the most significant bit
                    {
                        for ( unsigned bit = width; bit && !(source & (1ull << (bit-1))); bit-- ) expected++;
                    }
                    else // REV16/REV32/REV64: reverse bytes within each container
                    {
                        unsigned container = 1u << kind;
                        for ( unsigned byte = 0; byte < width/8; byte++ )
                        {
                            unsigned from = (byte / container)*container + container - 1 - byte%container;
                            expected |= ((source >> (from*8)) & 255) << (byte*8);
                        }
                    }
                    check( cpu.run() == 2 );
                    check( cpu.regs[d] == (d == 31 ? 4096 : expected) );
                    check( cpu.fN && !cpu.fZ && cpu.fC && cpu.fV );
                    scalar_cases++;
                }
    printf( "%u scalar bit/count/reverse cases passed\n", scalar_cases );
    const uint32_t reserved[] = {
        0x0ee20420, 0x2ee22420, 0x0ee21420, // halving: no 64-bit elements
        0x0ee24020, 0x2ee26020,             // narrowing: no 128-bit sources
        0x0ee27020, 0x2ee25020, 0x0ee22020, // widening: no 64-bit sources
        0x0ee04820, 0x2ee04820,             // vector CLS/CLZ: no 64-bit elements
        0x7f0b5420, 0x7f0d4420,             // scalar inserts: only D registers
        0x2f435420, 0x2f7d4420,             // vector inserts: 1D is reserved
        0x68410440                          // non-temporal LDPSW is reserved
    };
    for ( uint32_t instruction : reserved )
    {
        put( memory, 0, instruction );
        const std::vector<uint8_t> before = memory;
        cpu.pc = 0; cpu.regs[31] = 4096; cpu.fpsr = 1ull << 27;
        cpu.fN = true; cpu.fZ = false; cpu.fC = true; cpu.fV = true;
        for ( unsigned r = 0; r < 32; r++ )
        {
            cpu.vregs[r].set64( 0, 0x123456789abcdef0ull + r );
            cpu.vregs[r].set64( 1, 0xfedcba9876543210ull - r );
        }
        bool rejected = false;
        expect_rejection = true;
        try { cpu.run(); } catch ( RejectedInstruction & ) { rejected = true; }
        expect_rejection = false;
        check( rejected && memory == before && cpu.pc == 0 && cpu.regs[31] == 4096 );
        check( cpu.fN && !cpu.fZ && cpu.fC && cpu.fV && cpu.fpsr == (1ull << 27) );
        for ( unsigned r = 0; r < 32; r++ )
            check( cpu.vregs[r].get64( 0 ) == 0x123456789abcdef0ull + r &&
                   cpu.vregs[r].get64( 1 ) == 0xfedcba9876543210ull - r );
    }
    puts( "15 reserved compiler instruction encodings rejected" );
    for ( size_t size : { 1, 2, 4, 8, 16 } )
        for ( size_t source_offset = 0; source_offset < 16; source_offset++ )
            for ( size_t destination_offset = 0; destination_offset < 16; destination_offset++ )
            {
                uint8_t source[32], actual[32], expected[32];
                for ( unsigned i = 0; i < 32; i++ ) source[i] = (uint8_t) ( i * 7 );
                memset( actual, 0xa5, sizeof(actual) );
                memset( expected, 0xa5, sizeof(expected) );
                for ( size_t i = 0; i < size; i++ ) expected[destination_offset+i] = source[source_offset+i];
                mcpy( actual+destination_offset, source+source_offset, size );
                check( 0 == memcmp( actual, expected, sizeof(actual) ) );
            }
    printf( "%u logical masks and %u unsigned bitfield cases passed\n", masks, fields );
}
