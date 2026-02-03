#pragma once

#include <bit>
#include <iostream>

// Helper function to print bits in a byte
// Example usage: PrintByte(0xA5) outputs: 10100101
inline void PrintByte(unsigned char byte, const char* label)
{
    std::cout << label << ": ";
    for (int i = 7; i >= 0; i--) {
        std::cout << ((byte >> i) & 1);
    }
    std::cout << std::endl;
}

inline void PrintByte(unsigned char byte)
{
    for (int i = 7; i >= 0; i--) {
        std::cout << ((byte >> i) & 1);
    }
}

inline void PrintBytes(unsigned char* bytes, size_t size, const char* label = "")
{
    std::cout << label << ": ";
    for (size_t i = 0; i < size; i++) {
        PrintByte(bytes[i]);
        if (i < size - 1) {
            std::cout << " ";
        }
    }
    std::cout << std::endl;
}

// Helper function to print bits in a 32-bit word, with spaces between bytes
// Example usage: PrintWord(0x12345678) outputs: 00010010 00110100 01010110 01111000
template<typename T>
inline void PrintWord(T word, const char* label = "")
{
    static_assert(sizeof(T) == 4, "Input must be 32 bits");

    // Reinterpret bits as unsigned int without changing them
    unsigned int as_uint = std::bit_cast<unsigned int>(word);

    std::cout << label << ": ";
    for (int byte = 3; byte >= 0; byte--) {
        unsigned char current_byte = (word >> (byte * 8)) & 0xFF;
        PrintByte(current_byte);
        if (byte > 0) {
            std::cout << " ";
        }
    }
    std::cout << std::endl;
}

// Extract 8 quantized values from the packed bytes
// 6 bits * 8 quantized values = 48 bits, packed into 6 bytes
// IN: 01100111 11000110 01100111 10100111 01110011 01010001 11111111
// OUT: 01100100 11110000 01100100 10100100 01110000 11010100 00011100 11111100
// | x | ByteOffset | BitOffset |
// |---|------------|-----------|
// 0: ByteOffset: 0, BitOffset: 0
// 1: ByteOffset: 0, BitOffset: 6
// 2: ByteOffset: 1, BitOffset: 4
// 3: ByteOffset: 2, BitOffset: 2
// 4: ByteOffset: 3, BitOffset: 0
// 5: ByteOffset: 3, BitOffset: 6
// 6: ByteOffset: 4, BitOffset: 4
// 7: ByteOffset: 5, BitOffset: 2

template<int Exponent, int Mantissa>
unsigned char Extract_X_Bits_To_A_Byte(unsigned char* Bytes, int ByteOffset, int BitOffset)
{
    // Ensure we're on a 32-bit system or architecture where int is 4 bytes
    assert(sizeof(unsigned int) == 4);

    // Initialize a 32-bit word to store our working data
    unsigned int tmp_int32_word = 0;

    // Create a byte pointer to access individual bytes of our 32-bit word
    // This allows us to write bytes directly into specific positions
    unsigned char* uchar_ptr = reinterpret_cast<unsigned char*>(&tmp_int32_word);

    // Copy two consecutive bytes from input into the most significant bytes of our 32-bit word
    // This handles cases where our desired bits span across byte boundaries
    uchar_ptr[3] = Bytes[ByteOffset + 0];  // Most significant byte
    uchar_ptr[2] = Bytes[ByteOffset + 1];  // Second most significant byte

    // Shift left by BitOffset to align our desired bits
    // This positions the bits we want to extract at the start of the word
    tmp_int32_word = tmp_int32_word << BitOffset;

    // Create a mask to isolate our desired bits
    // Start with 0x80000000 (1 followed by 31 zeros)
    signed int mask = 0x80000000;
    // Right shift by (Exponent+Mantissa) to create a mask of appropriate width
    // The mask will have 1's in positions corresponding to our desired bits
    mask = mask >> (Exponent + Mantissa);
    // Apply mask to isolate just the bits we want
    tmp_int32_word &= mask;

    // Extract the final byte containing our desired bits
    // Since we worked with the most significant bytes, our result is in uchar_ptr[3]
    unsigned char out = uchar_ptr[3];
    return out;
}

