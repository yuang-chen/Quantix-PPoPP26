// Author: Zhen Zheng
// To be used in the future as a tool to generating the FP6 matrix from the FP16 matrix.

#include "common/config.h"
#include <iostream>

void cast_fp16_to_fp3(const uint16_t* input_fp16, uint8_t* output_packed)
{
    // FP16 format: 1 sign bit, 5 exponent bits, 10 mantissa bits
    // FP3 format:  3 bits integer representation

    // Process 8 FP16 values at once (8 * 3 bits = 24 bits, fits in 3 bytes)
    uint8_t fp3_vals[8];
#pragma omp parallel for
    for (int i = 0; i < 8; i++) {
        uint16_t fp16_val = input_fp16[i];
        // Convert FP16 to nearest integer that can be represented by 3 bits
        fp3_vals[i] = static_cast<uint8_t>(__half2float(*reinterpret_cast<half*>(&fp16_val))) & 0x7;
    }
    // Pack 3-bit values continuously
    /*
    fp3_vals[0] = [a2 a1 a0]  (a2 = MSB, a0 = LSB)
    fp3_vals[1] = [b2 b1 b0]  (b2 = MSB, b0 = LSB)
    fp3_vals[2] = [c2 c1 c0]  (c2 = MSB, c0 = LSB)
    fp3_vals[3] = [d2 d1 d0]  (d2 = MSB, d0 = LSB)
    fp3_vals[4] = [e2 e1 e0]  (e2 = MSB, e0 = LSB)
    fp3_vals[5] = [f2 f1 f0]  (f2 = MSB, f0 = LSB)
    fp3_vals[6] = [g2 g1 g0]  (g2 = MSB, g0 = LSB)
    fp3_vals[7] = [h2 h1 h0]  (h2 = MSB, h0 = LSB)

    output_packed[0] = [a2 a1 a0 b2 b1 b0 c2 c1]  (a2 = MSB, c1 = LSB)
    output_packed[1] = [c0 d2 d1 d0 e2 e1 e0 f2]  (c0 = MSB, f2 = LSB)
    output_packed[2] = [f1 f0 g2 g1 g0 h2 h1 h0]  (f1 = MSB, h0 = LSB)
    */
    output_packed[0] = (fp3_vals[0] << 5) | (fp3_vals[1] << 2) | (fp3_vals[2] >> 1);
    output_packed[1] = ((fp3_vals[2] & 0x1) << 7) | (fp3_vals[3] << 4) | (fp3_vals[4] << 1) | (fp3_vals[5] >> 2);
    output_packed[2] = ((fp3_vals[5] & 0x3) << 6) | (fp3_vals[6] << 3) | fp3_vals[7];
}

static int global_counter = 0;
// packing 4 FP16 values into 3 FP6 values
void cast_fp16_to_fp3_in_fp6(const uint16_t* FP16x4, uint8_t* FP6x4)
{
    int fp6_temp[4];

    for (int i = 0; i < 4; ++i) {
        uint16_t source = FP16x4[i];

        float fp6_value = std::abs(__half2float(*((half*)(&source))));

        fp6_temp[i] = (static_cast<int>(fp6_value) & 0x7) << 3;
        /**
        00011100 |
        01100000 |
        01000011 |
        00000100 |
        01110000 |
        10000100 |
        00000100 |
        01010000 |
         */
        if (global_counter < 8) {
            printf("fp6_temp[%d] = %d\n", i, fp6_temp[i]);
            printf("fp6_temp[%d] in binary = %c%c%c%c%c%c\n",
                   i,
                   (fp6_temp[i] & 0x20) ? '1' : '0',
                   (fp6_temp[i] & 0x10) ? '1' : '0',
                   (fp6_temp[i] & 0x08) ? '1' : '0',
                   (fp6_temp[i] & 0x04) ? '1' : '0',
                   (fp6_temp[i] & 0x02) ? '1' : '0',
                   (fp6_temp[i] & 0x01) ? '1' : '0');
            global_counter++;
        }
    }
    // Pack the values
    FP6x4[0] = fp6_temp[0] << 2 | (fp6_temp[1] >> 4);
    FP6x4[1] = (fp6_temp[1] & 0x0F) << 4 | (fp6_temp[2] >> 2);
    FP6x4[2] = (fp6_temp[2] & 0x03) << 6 | fp6_temp[3];

    if (global_counter < 8) {
        printf("FP6x4[0] in binary = %c%c%c%c%c%c%c%c\n",
               (FP6x4[0] & 0x80) ? '1' : '0',
               (FP6x4[0] & 0x40) ? '1' : '0',
               (FP6x4[0] & 0x20) ? '1' : '0',
               (FP6x4[0] & 0x10) ? '1' : '0',
               (FP6x4[0] & 0x08) ? '1' : '0',
               (FP6x4[0] & 0x04) ? '1' : '0',
               (FP6x4[0] & 0x02) ? '1' : '0',
               (FP6x4[0] & 0x01) ? '1' : '0');
        printf("FP6x4[1] in binary = %c%c%c%c%c%c%c%c\n",
               (FP6x4[1] & 0x80) ? '1' : '0',
               (FP6x4[1] & 0x40) ? '1' : '0',
               (FP6x4[1] & 0x20) ? '1' : '0',
               (FP6x4[1] & 0x10) ? '1' : '0',
               (FP6x4[1] & 0x08) ? '1' : '0',
               (FP6x4[1] & 0x04) ? '1' : '0',
               (FP6x4[1] & 0x02) ? '1' : '0',
               (FP6x4[1] & 0x01) ? '1' : '0');
        printf("FP6x4[2] in binary = %c%c%c%c%c%c%c%c\n",
               (FP6x4[2] & 0x80) ? '1' : '0',
               (FP6x4[2] & 0x40) ? '1' : '0',
               (FP6x4[2] & 0x20) ? '1' : '0',
               (FP6x4[2] & 0x10) ? '1' : '0',
               (FP6x4[2] & 0x08) ? '1' : '0',
               (FP6x4[2] & 0x04) ? '1' : '0',
               (FP6x4[2] & 0x02) ? '1' : '0',
               (FP6x4[2] & 0x01) ? '1' : '0');
    }
    /**
    fp6_temp[0] = [a5 a4 a3 a2 a1 a0]  (a5 = MSB, a0 = LSB)
    fp6_temp[1] = [b5 b4 b3 b2 b1 b0]  (b5 = MSB, b0 = LSB)
    fp6_temp[2] = [c5 c4 c3 c2 c1 c0]  (c5 = MSB, c0 = LSB)
    fp6_temp[3] = [d5 d4 d3 d2 d1 d0]  (d5 = MSB, d0 = LSB)

    FP6x4[0] = [a5 a4 a3 a2 a1 a0 b5 b4]  (a5 = MSB, b4 = LSB)
    FP6x4[1] = [b3 b2 b1 b0 c5 c4 c3 c2]  (b3 = MSB, c2 = LSB)
    FP6x4[2] = [c1 c0 d5 d4 d3 d2 d1 d0]  (c1 = MSB, d0 = LSB)
     */
}

/*
 * Convert FP16 weights to packed FP3 format
 * Parameters:
 *    weight_16bit: input weight in FP16, size M*K
 *    weight_3bit: output weight in packed FP3, size M*K*3/8
 *    M, K: shape of weight matrix
 */
void quantix_quantize_fp16_to_fp3(const uint16_t* weight_16bit, uint8_t* weight_6bit_packed, size_t M, size_t K)
{
    // Every four 16-bit elements are packed into three 6-bit values (4*6bit == 3*8bit).
    if (K * 3 % PACK_SIZE != 0) {
        throw std::invalid_argument("(K * 3 % 8) should be 0");
    }
    size_t K_fp6_packed = K * 3 / PACK_SIZE;
    // #pragma omp parallel for
    for (auto m = 0; m < M; m++) {
        uint8_t*        ptr_6bit  = weight_6bit_packed + m * K_fp6_packed;
        const uint16_t* ptr_16bit = weight_16bit + m * K;
        for (auto k = 0; k < K; k += 8) {
            cast_fp16_to_fp3(ptr_16bit, ptr_6bit);
            ptr_16bit += 8;
            ptr_6bit += 3;
        }
    }
}
void check_lookup_table_fp16(
    half* output_val, const half* input_idx, const half* center_val, size_t M_Global, size_t K_Global, int NUM_CENTERS)
{
#pragma omp parallel for
    for (size_t i = 0; i < M_Global; i++) {
        for (size_t j = 0; j < K_Global; j++) {
            int idx                      = static_cast<int>(__half2float(input_idx[i * K_Global + j]));
            output_val[i * K_Global + j] = center_val[i * NUM_CENTERS + idx];
        }
    }
}