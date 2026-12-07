#pragma once
#include <stdlib.h>
#include <stdint.h>
#include <immintrin.h>
#include <vector>

// Helper Classes

union rastertile
{
    struct
    {
        uint64_t mask;
        uint32_t coord;
        uint32_t triindex;
    };

    __m128i alias;
};

union rastervertex
{
    struct
    {
        int x;
        int y;
        float z;
        int index;
    };

    __m128i alias;
};

struct ringbuffer {
    std::vector<__m128i> data_{};
    alignas(64) size_t read_index = 0 ;
    alignas(64) size_t write_index_cached = 0;
    alignas(64) size_t write_index = 0;
    alignas(64) size_t read_index_cached = 0;

    ringbuffer(size_t capacity) : data_(capacity, _mm_setzero_si128()) {};

    __forceinline bool push(__m128i val)
    {
        auto const writeIdx = write_index;
        auto nextWriteIdx = writeIdx + 1;

        if (nextWriteIdx == data_.size()) 
        {
            nextWriteIdx = 0;
        }
        if (nextWriteIdx == read_index_cached) 
        {
            read_index_cached = read_index;

            if (nextWriteIdx == read_index_cached) 
            {
                return false;
            }
        }

        data_[writeIdx] = val;
        write_index = nextWriteIdx;

        return true;
    }

    __forceinline bool pop(__m128i& val)
    {
        auto const readIdx = read_index;

        if (readIdx == write_index_cached)
        {
            write_index_cached = write_index;

            if (readIdx == write_index_cached)
            {
                return false;
            }
        }

        val = data_[readIdx];
        auto nextReadIdx = readIdx + 1;

        if (nextReadIdx == data_.size()) 
        {
            nextReadIdx = 0;
        }

        read_index = nextReadIdx;

        return true;
    }

    __forceinline bool empty()
    {
        auto const readIdx = read_index;

        if (readIdx == write_index_cached)
        {
            write_index_cached = write_index;

            if (readIdx == write_index_cached)
            {
                return true;
            }
        }

        return false;
    }

    __forceinline void clear()
    {
        read_index = 0;
        write_index_cached = 0;
        write_index = 0;
        read_index_cached = 0;
    }
};

// Helper Functions

__forceinline void transpose256(__m256& A, __m256& B, __m256& C, __m256& D)
{
    __m256 _Tmp3, _Tmp2, _Tmp1, _Tmp0;
    _Tmp0 = _mm256_shuffle_ps(A, B, 0x44);
    _Tmp2 = _mm256_shuffle_ps(A, B, 0xEE);
    _Tmp1 = _mm256_shuffle_ps(C, D, 0x44);
    _Tmp3 = _mm256_shuffle_ps(C, D, 0xEE);

    A = _mm256_shuffle_ps(_Tmp0, _Tmp1, 0x88);
    B = _mm256_shuffle_ps(_Tmp0, _Tmp1, 0xDD);
    C = _mm256_shuffle_ps(_Tmp2, _Tmp3, 0x88);
    D = _mm256_shuffle_ps(_Tmp2, _Tmp3, 0xDD);
}

__forceinline void transpose256(__m256 A, __m256 B, __m256 C, __m256 D, __m128 out[8])
{
    __m256 _Tmp3, _Tmp2, _Tmp1, _Tmp0;
    _Tmp0 = _mm256_shuffle_ps(A, B, 0x44);
    _Tmp2 = _mm256_shuffle_ps(A, B, 0xEE);
    _Tmp1 = _mm256_shuffle_ps(C, D, 0x44);
    _Tmp3 = _mm256_shuffle_ps(C, D, 0xEE);

    A = _mm256_shuffle_ps(_Tmp0, _Tmp1, 0x88);
    B = _mm256_shuffle_ps(_Tmp0, _Tmp1, 0xDD);
    C = _mm256_shuffle_ps(_Tmp2, _Tmp3, 0x88);
    D = _mm256_shuffle_ps(_Tmp2, _Tmp3, 0xDD);

    _mm256_store_ps(reinterpret_cast<float*>(out + 0), A);
    _mm256_store_ps(reinterpret_cast<float*>(out + 2), B);
    _mm256_store_ps(reinterpret_cast<float*>(out + 4), C);
    _mm256_store_ps(reinterpret_cast<float*>(out + 6), D);
}

__forceinline void transpose256i(__m256i A, __m256i B, __m256i C, __m256i D, __m128i out[8])
{
    __m256i _Tmp3, _Tmp2, _Tmp1, _Tmp0;
    _Tmp0 = _mm256_unpacklo_epi32(A, B);
    _Tmp1 = _mm256_unpacklo_epi32(C, D);
    _Tmp2 = _mm256_unpackhi_epi32(A, B);
    _Tmp3 = _mm256_unpackhi_epi32(C, D);
    A = _mm256_unpacklo_epi64(_Tmp0, _Tmp1);
    B = _mm256_unpackhi_epi64(_Tmp0, _Tmp1);
    C = _mm256_unpacklo_epi64(_Tmp2, _Tmp3);
    D = _mm256_unpackhi_epi64(_Tmp2, _Tmp3);

    _mm256_store_si256(reinterpret_cast<__m256i*>(out + 0), A);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + 2), B);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + 4), C);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + 6), D);
}

__forceinline __m256i offsetmad256(__m256i A, __m256i B, __m256i C, __m256i D)
{
    const __m256i evnmask = _mm256_set_epi32(0, -1, 0, -1, 0, -1, 0, -1);

    __m256i _A = _mm256_srli_epi64(A, 32);
    __m256i _B = _mm256_srli_epi64(B, 32);
    __m256i _C = _mm256_srli_epi64(C, 32);
    __m256i _D = _mm256_srli_epi64(D, 32);

    __m256i _tmp0 = _mm256_and_si256(_mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(A, B), _mm256_mul_epi32(C, D)), 4), evnmask);
    __m256i _tmp1 = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(_A, _B), _mm256_mul_epi32(_C, _D)), 4);

    return  _mm256_or_si256(_tmp0, _mm256_slli_epi64(_tmp1, 32));
};

void preprocess_indexbuffer(int* indbuffer, int count)
{
    for (int i = 0; i < count; i++)
    {
        int searchcount = i % (256 * 3);
        int searchstart = i - searchcount;
        int currentindex = -(indbuffer[i] + 1);

        bool unique = true;
        int uniquecount = 0;

        // Search if there is another index of the same vallue in the 256 block
        for (int j = 0; j < searchcount; j++)
        {
            int index = indbuffer[searchstart + j];

            if (index == currentindex)
            {
                unique = false;

                break;
            }

            uniquecount += (index < 0);
        }

        if (unique)
        {
            indbuffer[i] = currentindex; // Set the highest bit to true to flag for reuse, will be shifted away when scaled
        }
        else
        {
            indbuffer[i] = uniquecount;
        }
    }
};

void precompute_coverage_table(uint64_t* table)
{
    const int slopeResolution = 32;
    const int offsetResolution = 32;

    uint64_t count = 0;

    for (int i = 0; i <= slopeResolution; i++)
    {
        // Slopes have 5 bit precision, we only need to store half of it
        int nx = i;
        int ny = slopeResolution - i;

        for (int offset = 0; offset < offsetResolution; offset++)
        {
            uint64_t mask = 1;
            uint64_t block = 0;

            for (int x = 0; x < 16; x += 2)
            {
                for (int y = 0; y < 16; y += 2)
                {
                    int edgeDistance = (x - 7) * nx + (y - 7) * ny - (offset << 3);

                    if (edgeDistance >= 0)
                    {
                        block |= mask;
                    }

                    mask = mask << 1;
                }
            }

            table[count++] = block;
        }
    }
};

// Const Values
const int32_t m_width = 1024;
const int32_t m_height = 1024;

void rescale_matrix(float* matrix)
{

    __m128 mat0 = _mm_loadu_ps(matrix + 0);
    __m128 mat1 = _mm_loadu_ps(matrix + 4);
    __m128 mat2 = _mm_loadu_ps(matrix + 8);
    __m128 mat3 = _mm_loadu_ps(matrix + 12);

    _MM_TRANSPOSE4_PS(mat0, mat1, mat2, mat3);

    // Store rows
    //_mm_storeu_ps(m_modelViewProjectionRaw + 0, mat0);
    //_mm_storeu_ps(m_modelViewProjectionRaw + 4, mat1);
    //_mm_storeu_ps(m_modelViewProjectionRaw + 8, mat2);
    //_mm_storeu_ps(m_modelViewProjectionRaw + 12, mat3);

    // Bake viewport transform into matrix and 6shift by half a block
    mat0 = _mm_mul_ps(mat0, _mm_set1_ps(m_width * 0.5f * 16.0f));
    mat1 = _mm_mul_ps(mat1, _mm_set1_ps(m_height * 0.5f * 16.0f));

    _MM_TRANSPOSE4_PS(mat0, mat1, mat2, mat3);

    // Store prebaked cols
    _mm_storeu_ps(matrix + 0, mat0);
    _mm_storeu_ps(matrix + 4, mat1);
    _mm_storeu_ps(matrix + 8, mat2);
    _mm_storeu_ps(matrix + 12, mat3);
}

const int32_t m_blocksize = 8;
const int32_t m_blockswidth = m_width / m_blocksize;
const int32_t m_blocksheight = m_height / m_blocksize;

int* m_activetiles;
uint64_t m_coveragetable[1056];
uint64_t* m_tilecoverage;
int* m_tileframebuffer;
rastertile* m_tileoutput[2];



alignas(64) rastervertex m_tiangleoutput[1024 * 3];
alignas(64) volatile uint32_t m_rasterstate = 3; // 0 - Exit, 1 - Start, 2 - Raster Done, 3 - Blit Done
alignas(64) volatile int32_t m_activetilecount = 0;
alignas(64) volatile int32_t m_blitcount = 0;
int32_t m_trianglecount = 0;
int32_t m_tilecount[2] = { 0, 0 };
volatile int32_t m_mergecount = 1;
volatile int32_t m_mergeind = 0;

void clear()
{
    const __m256 zero = _mm256_castsi256_ps(_mm256_setzero_si256());

    for (int i = 0; i < m_blockswidth * m_blocksheight; i++)
    {
        m_tilecoverage[i] = 0;
        int* clearptr = m_tileframebuffer + i * 64;

        _mm256_store_ps((float*)clearptr, zero);
        _mm256_store_ps((float*)clearptr + 8, zero);
        _mm256_store_ps((float*)clearptr + 16, zero);
        _mm256_store_ps((float*)clearptr + 24, zero);
        _mm256_store_ps((float*)clearptr + 32, zero);
        _mm256_store_ps((float*)clearptr + 40, zero);
        _mm256_store_ps((float*)clearptr + 48, zero);
        _mm256_store_ps((float*)clearptr + 56, zero);
    };
};


void blit_to_screen(int* colorbuffer, int pitch)
{
    for (int y = 0; y < m_blocksheight; y++)
    {
        for (int x = 0; x < m_blocksheight; x++)
        {
            int index = ((y * m_blockswidth) + x) * 64;

            int* outputptr = colorbuffer + (x * m_blocksize) + (y * m_blocksize * (pitch >> 2));
            int* inputptr = m_tileframebuffer + index;

            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 8)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 16)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 24)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 32)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 40)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 48)));
            (char*&)outputptr += pitch;
            _mm256_store_ps((float*)outputptr, _mm256_load_ps((float*)(inputptr + 56)));
        }
    }
};

// Main Functions
void raster_main(int* index_buffer, float* vertex_buffer, int triangle_count, float* matrix, int* colorbuffer, int pitch)
{
    int packedindices[256 * 3] = {};
    int lookupindices[256 * 3] = {};
    float transformedcache[256 * 3 * 4] = {};

    while (m_rasterstate)
    {
        while (m_rasterstate && (m_rasterstate == 1) && (m_tilecount[0] >= 0))
        {
            int processedcount = 0;
            int* indexbuffer = index_buffer;

            while (processedcount < triangle_count)
            {
                int batchsize = ((triangle_count - processedcount) < 256) ? (triangle_count - processedcount) : 256;
                int indexcount = batchsize * 3;
                processedcount += batchsize;

                int packedcount = 0;

                // Pack unique indices and create local indices for transform cache
                for (int i = 0; i < indexcount; i += 8)
                {
                    // Load 8 indices at once
                    __m256i indices = _mm256_load_si256((__m256i*)(indexbuffer + i));
                    __m256i indices_mask = _mm256_srai_epi32(indices, 32);

                    uint32_t mask = _mm256_movemask_ps(_mm256_castsi256_ps(indices_mask));
                    uint32_t mask_count = _mm_popcnt_u64(mask);

                    uint64_t expanded_mask = _pdep_u64(mask, 0x0101010101010101);
                    expanded_mask *= 0xff;

                    const uint64_t identitiy_indices = 0x0706050403020100;
                    uint64_t wanted_indices = _pext_u64(identitiy_indices, expanded_mask);
                    uint64_t shuf_indices = _pdep_u64(identitiy_indices, expanded_mask);

                    __m256i shuf_mask = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(wanted_indices));
                    __m256i new_ind = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(shuf_indices));

                    __m256i sum_offset = _mm256_add_epi32(new_ind, _mm256_set1_epi32(packedcount));
                    __m256i cache_indices = _mm256_blendv_epi8(indices, sum_offset, indices_mask);

                    indices = _mm256_abs_epi32(_mm256_permutevar8x32_epi32(indices, shuf_mask));

                    _mm256_store_si256((__m256i*)(lookupindices + i), cache_indices);
                    _mm256_storeu_si256((__m256i*)(packedindices + packedcount), indices);

                    packedcount += mask_count;
                }

                // Transform packed vertices, 8 at a time
                // Load matrix into avx register
                __m256 mat0 = _mm256_castps128_ps256(_mm_loadu_ps(matrix));
                __m256 mat1 = _mm256_castps128_ps256(_mm_loadu_ps(matrix + 4));
                __m256 mat2 = _mm256_castps128_ps256(_mm_loadu_ps(matrix + 8));
                __m256 mat3 = _mm256_castps128_ps256(_mm_loadu_ps(matrix + 12));

                mat0 = _mm256_permute2f128_ps(mat0, mat0, 0x0);
                mat1 = _mm256_permute2f128_ps(mat1, mat1, 0x0);
                mat2 = _mm256_permute2f128_ps(mat2, mat2, 0x0);
                mat3 = _mm256_permute2f128_ps(mat3, mat3, 0x0);

                __m128* lptr = (__m128*)vertex_buffer - 1;

                // Transform packed vertices
                for (int j = 0; j < packedcount; j += 8)
                {
                    // Unique vertex indices start at 1 so we subtract 1 element from our starting ptr

                    __m256 vertex01 = _mm256_loadu2_m128((float*)(lptr + packedindices[j + 1]), (float*)(lptr + packedindices[j + 0]));
                    __m256 vertex23 = _mm256_loadu2_m128((float*)(lptr + packedindices[j + 3]), (float*)(lptr + packedindices[j + 2]));
                    __m256 vertex45 = _mm256_loadu2_m128((float*)(lptr + packedindices[j + 5]), (float*)(lptr + packedindices[j + 4]));
                    __m256 vertex67 = _mm256_loadu2_m128((float*)(lptr + packedindices[j + 7]), (float*)(lptr + packedindices[j + 6]));

                    // 0, 1, 2, 3
                    // 4, 5, 6, 7

                    // 0, 2, 4, 6
                    // 1, 3, 5, 7

                    // Load the indices so we can append them to verticies
                    __m128i index0 = _mm_load_si128((__m128i*)(&packedindices[j]));
                    __m128i index1 = _mm_load_si128((__m128i*)(&packedindices[j + 4]));

                    __m128i _tmp0 = _mm_shuffle_epi32(index0, 0xd8);
                    __m128i _tmp1 = _mm_shuffle_epi32(index1, 0xd8);
                    index0 = _mm_unpackhi_epi64(_tmp0, _tmp1);
                    index1 = _mm_unpacklo_epi64(_tmp0, _tmp1);

                    // Convert indicies back to 0-start
                    const __m128i neg1 = _mm_cmpeq_epi32(_mm_setzero_si128(), _mm_setzero_si128());
                    index0 = _mm_add_epi32(index0, neg1);
                    index1 = _mm_add_epi32(index1, neg1);

                    __m256 indices = _mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(index1), index0, 1));

                    // Transform our verticies
                    vertex01 = _mm256_fmadd_ps(mat0, _mm256_shuffle_ps(vertex01, vertex01, 0x0), _mm256_fmadd_ps(mat1, _mm256_shuffle_ps(vertex01, vertex01, 0x55), _mm256_fmadd_ps(mat2, _mm256_shuffle_ps(vertex01, vertex01, 0xAA), mat3)));
                    vertex23 = _mm256_fmadd_ps(mat0, _mm256_shuffle_ps(vertex23, vertex23, 0x0), _mm256_fmadd_ps(mat1, _mm256_shuffle_ps(vertex23, vertex23, 0x55), _mm256_fmadd_ps(mat2, _mm256_shuffle_ps(vertex23, vertex23, 0xAA), mat3)));
                    vertex45 = _mm256_fmadd_ps(mat0, _mm256_shuffle_ps(vertex45, vertex45, 0x0), _mm256_fmadd_ps(mat1, _mm256_shuffle_ps(vertex45, vertex45, 0x55), _mm256_fmadd_ps(mat2, _mm256_shuffle_ps(vertex45, vertex45, 0xAA), mat3)));
                    vertex67 = _mm256_fmadd_ps(mat0, _mm256_shuffle_ps(vertex67, vertex67, 0x0), _mm256_fmadd_ps(mat1, _mm256_shuffle_ps(vertex67, vertex67, 0x55), _mm256_fmadd_ps(mat2, _mm256_shuffle_ps(vertex67, vertex67, 0xAA), mat3)));

                    // Blend indices into the third slot
                    vertex01 = _mm256_blend_ps(vertex01, _mm256_permute_ps(indices, 0x00), 0x44);
                    vertex23 = _mm256_blend_ps(vertex23, _mm256_permute_ps(indices, 0x10), 0x44);
                    vertex45 = _mm256_blend_ps(vertex45, _mm256_permute_ps(indices, 0x20), 0x44);
                    vertex67 = _mm256_blend_ps(vertex67, _mm256_permute_ps(indices, 0x30), 0x44);

                    _mm256_store_ps(transformedcache + j * 4, vertex01);
                    _mm256_store_ps(transformedcache + j * 4 + 8, vertex23);
                    _mm256_store_ps(transformedcache + j * 4 + 16, vertex45);
                    _mm256_store_ps(transformedcache + j * 4 + 24, vertex67);
                }

                // Rasterize triangles
                for (int k = 0; k < batchsize; k += 8)
                {
                    __m256 v04 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3] * 4, transformedcache + lookupindices[k * 3 + 12] * 4);
                    __m256 v15 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 3] * 4, transformedcache + lookupindices[k * 3 + 15] * 4);
                    __m256 v26 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 6] * 4, transformedcache + lookupindices[k * 3 + 18] * 4);
                    __m256 v37 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 9] * 4, transformedcache + lookupindices[k * 3 + 21] * 4);

                    transpose256(v04, v15, v26, v37);

                    __m256 x0 = v04;
                    __m256 y0 = v15;
                    __m256 z0 = v37;
                    __m256 i0 = v26;

                    v04 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 1] * 4, transformedcache + lookupindices[k * 3 + 13] * 4);
                    v15 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 4] * 4, transformedcache + lookupindices[k * 3 + 16] * 4);
                    v26 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 7] * 4, transformedcache + lookupindices[k * 3 + 19] * 4);
                    v37 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 10] * 4, transformedcache + lookupindices[k * 3 + 22] * 4);

                    transpose256(v04, v15, v26, v37);

                    __m256 x1 = v04;
                    __m256 y1 = v15;
                    __m256 z1 = v37;
                    __m256 i1 = v26;

                    v04 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 2] * 4, transformedcache + lookupindices[k * 3 + 14] * 4);
                    v15 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 5] * 4, transformedcache + lookupindices[k * 3 + 17] * 4);
                    v26 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 8] * 4, transformedcache + lookupindices[k * 3 + 20] * 4);
                    v37 = _mm256_loadu2_m128(transformedcache + lookupindices[k * 3 + 11] * 4, transformedcache + lookupindices[k * 3 + 23] * 4);

                    transpose256(v04, v15, v26, v37);

                    __m256 x2 = v04;
                    __m256 y2 = v15;
                    __m256 z2 = v37;
                    __m256 i2 = v26;

                    const __m256 onefp = _mm256_set1_ps(1.0);
                    __m256 invz0 = _mm256_div_ps(onefp, z0);
                    __m256 invz1 = _mm256_div_ps(onefp, z1);
                    __m256 invz2 = _mm256_div_ps(onefp, z2);

                    // Round to integer coordinate (20 : 4)
                    __m256i ix0 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(x0, invz0), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    __m256i iy0 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(y0, invz0), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

                    __m256i ix1 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(x1, invz1), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    __m256i iy1 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(y1, invz1), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

                    __m256i ix2 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(x2, invz2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    __m256i iy2 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(y2, invz2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));


                    __m128i vertex0[8], vertex1[8], vertex2[8];
                    transpose256i(ix0, iy0, _mm256_castps_si256(z0), _mm256_castps_si256(i0), vertex0);
                    transpose256i(ix1, iy1, _mm256_castps_si256(z1), _mm256_castps_si256(i1), vertex1);
                    transpose256i(ix2, iy2, _mm256_castps_si256(z2), _mm256_castps_si256(i2), vertex2);

                    //Get bounding box of vertices
                    __m256i iminx = _mm256_min_epi32(ix0, _mm256_min_epi32(ix1, ix2));
                    __m256i iminy = _mm256_min_epi32(iy0, _mm256_min_epi32(iy1, iy2));

                    __m256i imaxx = _mm256_max_epi32(ix0, _mm256_max_epi32(ix1, ix2));
                    __m256i imaxy = _mm256_max_epi32(iy0, _mm256_max_epi32(iy1, iy2));

                    const __m256i screenminx = _mm256_set1_epi32(-m_width << 3);
                    const __m256i screenmaxx = _mm256_set1_epi32(m_width << 3);

                    const __m256i screenminy = _mm256_set1_epi32(-m_height << 3);
                    const __m256i screenmaxy = _mm256_set1_epi32(m_height << 3);

                    iminx = _mm256_min_epi32(_mm256_max_epi32(iminx, screenminx), screenmaxx);
                    iminy = _mm256_min_epi32(_mm256_max_epi32(iminy, screenminy), screenmaxy);
                    imaxx = _mm256_min_epi32(_mm256_max_epi32(imaxx, screenminx), screenmaxx);
                    imaxy = _mm256_min_epi32(_mm256_max_epi32(imaxy, screenminy), screenmaxy);

                    // Cull zero area and out of frustum triangles
                    __m256i validprimitive = _mm256_and_si256(_mm256_cmpgt_epi32(imaxx, iminx), _mm256_cmpgt_epi32(imaxy, iminy));

                    // Calculate edge function
                    __m256i iedgex0 = _mm256_sub_epi32(iy0, iy1);
                    __m256i iedgex1 = _mm256_sub_epi32(iy1, iy2);
                    __m256i iedgex2 = _mm256_sub_epi32(iy2, iy0);

                    __m256i iedgey0 = _mm256_sub_epi32(ix1, ix0);
                    __m256i iedgey1 = _mm256_sub_epi32(ix2, ix1);
                    __m256i iedgey2 = _mm256_sub_epi32(ix0, ix2);

                    // Calculate triangle area; used for backface culling 
                    // Perform backface test.
                    __m256i triSign0 = _mm256_cmpgt_epi64(_mm256_sub_epi64(_mm256_mul_epi32(_mm256_srli_epi64(iedgex1, 32), _mm256_srli_epi64(iedgey0, 32)), _mm256_mul_epi32(_mm256_srli_epi64(iedgex0, 32), _mm256_srli_epi64(iedgey1, 32))), _mm256_setzero_si256());
                    __m256i triSign1 = _mm256_cmpgt_epi64(_mm256_sub_epi64(_mm256_mul_epi32(iedgex1, iedgey0), _mm256_mul_epi32(iedgex0, iedgey1)), _mm256_setzero_si256());
                    __m256i triSign = _mm256_blend_epi32(triSign0, triSign1, 0x55);

                    validprimitive = _mm256_and_si256(validprimitive, triSign);

                    // If all primitives have 0 area or is backfacing we early exit
                    if (_mm256_testz_si256(validprimitive, validprimitive))
                    {
                        continue;
                    }

                    const __m256i alignblock = _mm256_set1_epi32(-(m_blocksize << 4));
                    const __m256i offsetblock = _mm256_set1_epi32(m_blocksize << 3);

                    // Align to 8x8 block, add offset to start in middle of 8x8 block
                    iminx = _mm256_add_epi32(_mm256_and_epi32(alignblock, iminx), offsetblock);
                    iminy = _mm256_add_epi32(_mm256_and_epi32(alignblock, iminy), offsetblock);

                    int32_t xstart[8], ystart[8], xstop[8], ystop[8];
                    _mm256_storeu_epi32(xstart, iminx);
                    _mm256_storeu_epi32(ystart, iminy);
                    _mm256_storeu_epi32(xstop, imaxx);
                    _mm256_storeu_epi32(ystop, imaxy);

                    __m256i blockx0 = _mm256_slli_epi32(iedgex0, 3);
                    __m256i blockx1 = _mm256_slli_epi32(iedgex1, 3);
                    __m256i blockx2 = _mm256_slli_epi32(iedgex2, 3);

                    __m256i blocky0 = _mm256_slli_epi32(iedgey0, 3);
                    __m256i blocky1 = _mm256_slli_epi32(iedgey1, 3);
                    __m256i blocky2 = _mm256_slli_epi32(iedgey2, 3);


                    // Store transposed step values
                    __m128i blockstepx[8], blockstepy[8];
                    transpose256i(blockx0, blockx1, blockx2, _mm256_setzero_si256(), blockstepx);
                    transpose256i(blocky0, blocky1, blocky2, _mm256_setzero_si256(), blockstepy);


                    // Normalize edge equations
                    __m256i iedgel0 = _mm256_add_epi32(_mm256_abs_epi32(iedgex0), _mm256_abs_epi32(iedgey0));
                    __m256i iedgel1 = _mm256_add_epi32(_mm256_abs_epi32(iedgex1), _mm256_abs_epi32(iedgey1));
                    __m256i iedgel2 = _mm256_add_epi32(_mm256_abs_epi32(iedgex2), _mm256_abs_epi32(iedgey2));

                    __m256 edgel0 = _mm256_cvtepi32_ps(iedgel0);
                    __m256 edgel1 = _mm256_cvtepi32_ps(iedgel1);
                    __m256 edgel2 = _mm256_cvtepi32_ps(iedgel2);

                    __m256 edgenorm0 = _mm256_mul_ps(edgel0, _mm256_set1_ps(0.125f));
                    __m256 edgenorm1 = _mm256_mul_ps(edgel1, _mm256_set1_ps(0.125f));
                    __m256 edgenorm2 = _mm256_mul_ps(edgel2, _mm256_set1_ps(0.125f));

                    __m128 edgeinv[8];
                    transpose256(edgenorm0, edgenorm1, edgenorm2, _mm256_set1_ps(1.0f), edgeinv);


                    // Calculate slope for lookup; use x when abs(x) <= 0.5 and y if not.
                    // Test result is stored in the highest bit to trigger mask transpose.
                    __m256i slopei0 = iedgex0;
                    __m256i slopei1 = iedgex1;
                    __m256i slopei2 = iedgex2;


                    slopei0 = _mm256_abs_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_div_ps(_mm256_cvtepi32_ps(slopei0), edgel0), _mm256_set1_ps(32.0f))));
                    slopei1 = _mm256_abs_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_div_ps(_mm256_cvtepi32_ps(slopei1), edgel1), _mm256_set1_ps(32.0f))));
                    slopei2 = _mm256_abs_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_div_ps(_mm256_cvtepi32_ps(slopei2), edgel2), _mm256_set1_ps(32.0f))));

                    // Store transposed values for lookup
                    __m128i edgeslope[8];
                    transpose256i(slopei0, slopei1, slopei2, _mm256_setzero_si256(), edgeslope);


                    __m256i ioffsetx0 = _mm256_sub_epi32(iminx, ix0);
                    __m256i ioffsetx1 = _mm256_sub_epi32(iminx, ix1);
                    __m256i ioffsetx2 = _mm256_sub_epi32(iminx, ix2);

                    __m256i ioffsety0 = _mm256_sub_epi32(iminy, iy0);
                    __m256i ioffsety1 = _mm256_sub_epi32(iminy, iy1);
                    __m256i ioffsety2 = _mm256_sub_epi32(iminy, iy2);

                    // Calculate offset from minimum x and y tiles
                    __m256i ioffset0 = offsetmad256(ioffsetx0, iedgex0, ioffsety0, iedgey0);
                    __m256i ioffset1 = offsetmad256(ioffsetx1, iedgex1, ioffsety1, iedgey1);
                    __m256i ioffset2 = offsetmad256(ioffsetx2, iedgex2, ioffsety2, iedgey2);

                    __m128i edgeoffset[8];
                    transpose256i(ioffset0, ioffset1, ioffset2, _mm256_setzero_si256(), edgeoffset);


                    // Loop through only valid primitives
                    uint32_t validmask = _mm256_movemask_ps(_mm256_castsi256_ps(validprimitive));
                    uint64_t* masktable = m_coveragetable;

                    unsigned long index;
                    while (_BitScanForward(&index, validmask))
                    {
                        validmask &= validmask - 1;

                        uint32_t indextransposed = ((index << 1) & 7) | (index >> 2);

                        // Offset and edge values
                        __m128i slope = edgeslope[indextransposed];
                        __m128i stepx = blockstepx[indextransposed];
                        __m128i stepy = blockstepy[indextransposed];
                        __m128i blockrow = edgeoffset[indextransposed];


                        __m128 blockinv = edgeinv[indextransposed]; // Edge vector length

                        // Convert from 20:4 to 20:0
                        int _minx = xstart[index] >> 4;
                        int _miny = ystart[index] >> 4;
                        int _maxx = (xstop[index] + 0xf) >> 4;
                        int _maxy = (ystop[index] + 0xf) >> 4;

                        // Align to 8x8 block
                        _minx -= m_blocksize >> 1;
                        _miny -= m_blocksize >> 1;

                        // Store control masks
                        __m128i xsign = _mm_cmplt_epi32(_mm_setzero_si128(), stepx);
                        __m128i ysign = _mm_cmplt_epi32(_mm_setzero_si128(), stepy);

                        slope = _mm_slli_epi32(slope, 5); // Shift slope to make space for offset

                        // Trivial test setup
                        __m128i trivialedge = _mm_add_epi32(_mm_abs_epi32(stepx), _mm_abs_epi32(stepy));
                        trivialedge = _mm_srai_epi32(trivialedge, 1);

                        // Calculate tile top-left coordinate
                        int _x = ((_minx + (m_width >> 1)) >> 3);
                        int _y = ((_miny + (m_height >> 1)) >> 3);

                        int coordrow = (_y << 16) + _x;

                        // Store triangle verticies
                        //_mm_store_si128(&m_tiangleoutput[m_trianglecount * 3].alias, vertex0[indextransposed]);
                        //_mm_store_si128(&m_tiangleoutput[m_trianglecount * 3 + 1].alias, vertex1[indextransposed]);
                        //_mm_store_si128(&m_tiangleoutput[m_trianglecount * 3 + 2].alias, vertex2[indextransposed]);

                        int validcount = 0; // Count how many tiles are valid

                        for (int y = _miny; y < _maxy; y += m_blocksize)
                        {
                            int coord = coordrow;
                            __m128i block = blockrow;

                            for (int x = _minx; x < _maxx; x += m_blocksize)
                            {
                                int outputind = ((coord >> 16) ^ coord) & 0x1;
                                int* tilecount = m_tilecount + outputind;
                                rastertile* outputptr = m_tileoutput[outputind];

                                const __m128i maxoff = _mm_set1_epi32(31);

                                __m128i output = _mm_set_epi32(m_trianglecount, coord, ~0, ~0);

                                __m128i trivialrej = _mm_cmplt_epi32(_mm_setzero_si128(), _mm_sub_epi32(block, trivialedge));
                                __m128i trivialacc = _mm_cmplt_epi32(_mm_setzero_si128(), _mm_add_epi32(block, trivialedge));

                                if (_mm_testz_si128(trivialrej, trivialrej))
                                {
                                    if (!_mm_testz_si128(trivialacc, trivialacc))
                                    {
                                        // Swap x and y sign based on component
                                        __m128i offsign = _mm_cmplt_epi32(block, _mm_setzero_si128());
                                        __m128 blockf = _mm_div_ps(_mm_cvtepi32_ps(block), blockinv);
                                        __m256i xflip = _mm256_cvtepi32_epi64(_mm_xor_epi32(xsign, offsign));
                                        __m256i yflip = _mm256_cvtepi32_epi64(_mm_xor_epi32(ysign, offsign));

                                        // Fit mask bits based on sign
                                        __m256i sflip = _mm256_cvtepi32_epi64(offsign);

                                        __m128i lookup = _mm_min_epi32(_mm_abs_epi32(_mm_cvttps_epi32(blockf)), maxoff);
                                        __m256i mask = _mm256_i32gather_epi64((int64_t*)masktable, _mm_or_epi32(slope, lookup), 8);

                                        // Flip on the x axis based on if the x sign is positive
                                        const __m256i nibblemask = _mm256_set1_epi8(0x0F);
                                        const __m256i swapnibble = _mm256_setr_epi64x(0x0e060a020c040800, 0x0f070b030d050901, 0x0e060a020c040800, 0x0f070b030d050901);
                                        __m256i lowernibble = _mm256_shuffle_epi8(swapnibble, _mm256_and_si256(mask, nibblemask));
                                        __m256i uppernibble = _mm256_shuffle_epi8(swapnibble, _mm256_and_si256(_mm256_srli_epi16(mask, 4), nibblemask));
                                        __m256i bitswap = _mm256_or_si256(uppernibble, _mm256_slli_epi16(lowernibble, 4));
                                        mask = _mm256_blendv_epi8(bitswap, mask, yflip); // Swap x sign based on component


                                        // Flip on the y axis based on if the y sign is positive
                                        const __m256i swapbyte = _mm256_setr_epi64x(0x0001020304050607, 0x08090a0b0c0d0e0f, 0x0001020304050607, 0x08090a0b0c0d0e0f);
                                        mask = _mm256_blendv_epi8(mask, _mm256_shuffle_epi8(mask, swapbyte), xflip);  // Swap y sign based on component

                                        // Bitwise not mask if the offset is negative
                                        mask = _mm256_xor_si256(mask, sflip);

                                        __m128i mask0 = _mm256_castsi256_si128(mask);
                                        __m128i mask2 = _mm256_extractf128_si256(mask, 1);
                                        mask2 = _mm_and_si128(_mm_srli_si128(mask0, 8), mask2);
                                        mask2 = _mm_and_si128(mask2, mask0);

                                        output = _mm_blend_epi32(output, mask2, 0x03);
                                    }

                                    _mm_store_si128(&outputptr[*tilecount].alias, output);

                                    // Only increase count when coverage mask is not empty
                                    __m128i emptymask = _mm_blend_epi32(_mm_setzero_si128(), output, 0x03);
                                    bool valid = !_mm_testz_si128(emptymask, emptymask);

                                    *tilecount += valid;
                                    validcount += valid;
                                }

                                block = _mm_add_epi32(block, stepx);
                                coord++;
                            }

                            blockrow = _mm_add_epi32(blockrow, stepy);
                            coordrow += (1 << 16);
                        }

                        m_trianglecount += (validcount > 0); // Increment only if there is a valid tile
                    }

                }

                indexbuffer += indexcount;
            }

            m_tilecount[0] = -m_tilecount[0];
            m_tilecount[1] = -m_tilecount[1];
            //m_mergecount = 2;
        }

        while (m_rasterstate && (m_rasterstate == 2))
        {
            int prevbatchcount = 0;
            int batchsize = 0;

            while (prevbatchcount < m_activetilecount)
            {
                prevbatchcount = InterlockedAdd((volatile long*)&m_blitcount, 256) - 256;
                batchsize = ((m_activetilecount - prevbatchcount) < 256) ? (m_activetilecount - prevbatchcount) : 256;

                int* offsetptr = m_activetiles + prevbatchcount;

                for (int i = 0; i < batchsize; i++)
                {
                    int index = offsetptr[i];
                    int _x = index & 0xff;
                    int _y = index >> 16;

                    index = (_y * m_blockswidth) + _x;
                    uint64_t mask = m_tilecoverage[index];

                    int* outputptr = m_tileframebuffer + (_x + (_y * m_blockswidth)) * 64;

                    const __m256 zero = _mm256_castsi256_ps(_mm256_setzero_si256());
                    const __m256 one = _mm256_castsi256_ps(_mm256_set1_epi32(0x007F0000));

                    __m256i transposemask = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mask)), 24);

                    _mm256_store_ps((float*)outputptr, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(transposemask)));
                    _mm256_store_ps((float*)outputptr + 8, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 1))));
                    _mm256_store_ps((float*)outputptr + 16, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 2))));
                    _mm256_store_ps((float*)outputptr + 24, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 3))));
                    _mm256_store_ps((float*)outputptr + 32, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 4))));
                    _mm256_store_ps((float*)outputptr + 40, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 5))));
                    _mm256_store_ps((float*)outputptr + 48, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 6))));
                    _mm256_store_ps((float*)outputptr + 56, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 7))));
                }
            }

            //We were the last to finish so handle cleanup
            if ((m_activetilecount - prevbatchcount) <= 0)
            {
                m_blitcount = 0;
                m_activetilecount = 0;
                InterlockedCompareExchange(&m_rasterstate, 3, 2);
            }
            else
            {
                break;
            }
        }
    }

    return;
};

void blit_main(int* colorbuffer, int pitch)
{
    int tileind = 0;
    int processedtiles[2] = { 0, 0 };

    
    while (m_rasterstate && (m_rasterstate == 1))
    {
        int cachedtilecount = m_tilecount[tileind];
        int cachedprocessedtiles = processedtiles[tileind];

        rastertile* inputind = m_tileoutput[tileind];

        while (cachedprocessedtiles < abs(cachedtilecount))
        {
            rastertile tile = inputind[cachedprocessedtiles++];

            uint64_t mask = tile.mask;

            int index = tile.coord;
            int _x = index & 0xff;
            int _y = index >> 16;
            index = (_y * m_blockswidth) + _x;

            uint64_t currentcoverage = m_tilecoverage[index];

            m_activetiles[m_activetilecount] = tile.coord;
            m_activetilecount += (currentcoverage == 0);

            m_tilecoverage[index] = currentcoverage | tile.mask;
        }

        processedtiles[tileind] = abs(cachedprocessedtiles);
        tileind = (tileind + m_mergecount) & 0x1;

        // Chech if the raster has stopped outputting tiles
        if (cachedtilecount < 0)
        {
            if (m_mergecount == 1)
            { 
                m_mergecount = 2;
            }
            else
            {
                m_mergecount = 1;
                m_tilecount[0] = 0;
                m_tilecount[1] = 0;

                m_trianglecount = 0;
                InterlockedCompareExchange(&m_rasterstate, 2, 1); // Needed so we don't overwrite when renderstate == 0

                break;
            }
        };
    }
/*
    while (m_rasterstate && (m_rasterstate == 1))
    {
        cachedtilecount = m_tilecount;

        while (processedtiles < abs(cachedtilecount))
        {
            rastertile tile = m_tileoutput[processedtiles++];

            uint64_t mask = tile.mask;

            int index = tile.coord;
            int _x = index & 0xff;
            int _y = index >> 16;
            index = (_y * m_blockswidth) + _x;

            uint64_t currentcoverage = m_tilecoverage[index];

            m_activetiles[m_activetilecount] = tile.coord;
            m_activetilecount += (currentcoverage == 0);

            m_tilecoverage[index] = currentcoverage | tile.mask;
        }

        // Chech if the raster has stopped outputting tiles
        if (cachedtilecount < 0)
        {
            m_tilecount = 0;
            m_trianglecount = 0;
            InterlockedCompareExchange(&m_rasterstate, 2, 1); // Needed so we don't overwrite when renderstate == 0
        };
    }
  */  

    while (m_rasterstate && (m_rasterstate == 2))
    {
        int prevbatchcount = 0;
        int batchsize = 0;

        while(prevbatchcount < m_activetilecount)
        {
            prevbatchcount = InterlockedAdd((volatile long*)&m_blitcount, 256) - 256;
            batchsize = ((m_activetilecount - prevbatchcount) < 256) ? (m_activetilecount - prevbatchcount) : 256;

            int* offsetptr = m_activetiles + prevbatchcount;

            for (int i = 0; i < batchsize; i++)
            {
                int index = offsetptr[i];
                int _x = index & 0xff;
                int _y = index >> 16;

                index = (_y * m_blockswidth) + _x;
                uint64_t mask = m_tilecoverage[index];

                int* outputptr = m_tileframebuffer + (_x + (_y * m_blockswidth)) * 64;

                const __m256 zero = _mm256_castsi256_ps(_mm256_setzero_si256());
                const __m256 one = _mm256_castsi256_ps(_mm256_set1_epi32(0x007F0000));

                __m256i transposemask = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mask)), 24);

                _mm256_store_ps((float*)outputptr, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(transposemask)));
                _mm256_store_ps((float*)outputptr + 8, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 1))));
                _mm256_store_ps((float*)outputptr + 16, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 2))));
                _mm256_store_ps((float*)outputptr + 24, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 3))));
                _mm256_store_ps((float*)outputptr + 32, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 4))));
                _mm256_store_ps((float*)outputptr + 40, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 5))));
                _mm256_store_ps((float*)outputptr + 48, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 6))));
                _mm256_store_ps((float*)outputptr + 56, _mm256_blendv_ps(zero, one, _mm256_castsi256_ps(_mm256_slli_epi32(transposemask, 7))));
            }
        }

        //We were the last to finish so handle cleanup
        if ((m_activetilecount - prevbatchcount) > -256)
        {
            m_mergecount = 1;
            m_blitcount = 0;
            m_activetilecount = 0;
            InterlockedCompareExchange(&m_rasterstate, 3, 2);
        }
        else
        {
            break;
        }
    }
};