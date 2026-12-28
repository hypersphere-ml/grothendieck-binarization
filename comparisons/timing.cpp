// Table 6. The build in comparisons/README.md targets x86 with AVX2 and POPCNT.
// Generate the reference data with python -m comparisons.fixture.
// Pass "check" after the fixture path to verify all four methods without timing.
#ifdef NDEBUG
#error "Integer and output checks are required"
#endif

#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

constexpr int kWidth = 768;
constexpr int kBlocks = 6;
constexpr int kSignCount = kWidth * kBlocks;
constexpr int kSignWords = kSignCount / 64;
constexpr int kPackedRowBytes = kWidth * 6 / 8;
constexpr int kSamples = 64;
constexpr int kCalls = 256;
constexpr int kWarmupRounds = 3;
constexpr int kRounds = 25;
static_assert(kSignWords * sizeof(uint64_t) == kPackedRowBytes);

// RotatedByte stores the same six-bit codes as Rotated, one per byte.
// The CSV labels must match the saved results read by comparisons.report.
enum Method { Hadamard, Plain, Rotated, RotatedByte };
constexpr const char* kLabels[] = {"sign", "plain6", "rot6", "rot8"};

// The field order and native dtypes match the binary stream in fixture.py.
// Scalar codes are odd integers in [-63, 63]. Their scales are half a grid step.
struct ScalarReference {
    int8_t weights[kWidth][kWidth];
    float weight_scale[kWidth];
    int8_t inputs[kSamples][kWidth];
    float input_scale[kSamples];
    float output[kSamples][kWidth];
};

struct Fixture {
    float inputs[kSamples][kWidth];
    float bias[kWidth];
    float diagonals[kBlocks][kWidth];
    float hadamard12[12][12];
    int8_t weight_signs[kWidth][kSignCount];
    float weight_norm[kWidth];
    float binary_output[kSamples][kWidth];
    ScalarReference scalar[2]; // Plain, then rotated.
    float grid[8];
    int8_t input_signs[kSamples][kSignCount];
};

static_assert(sizeof(Fixture) == 5930080, "Unexpected fixture layout");
Fixture fixture;
alignas(64) float sine_lookup[kSignCount + 1];

struct alignas(64) Input {
    uint64_t signs[kSignWords];
    int8_t codes[kWidth];
    float scale;
    int code_sum;
};

// Keep the same function boundaries when timing a stage alone or in the full layer.
#define NOINLINE __attribute__((noinline))

// Integer products

static inline __m256i load(const void* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

static inline int horizontal_sum(__m256i v) {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4e));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xb1));
    return _mm_cvtsi128_si32(sum);
}

static inline __m256i pair_products(__m256i weights, __m256i inputs) {
    // The absolute sum of two products is at most 2 * 63^2, so maddubs cannot saturate.
    return _mm256_maddubs_epi16(weights, inputs);
}

// Each 128-code group has four vectors of 32 codes. For a packed group the
// three stored bytes at each lane carry the fourth code in their high bits.
//     byte 0    d[1:0] | a[5:0]
//     byte 1    d[3:2] | b[5:0]
//     byte 2    d[5:4] | c[5:0]
template <bool packed>
static inline int scalar_dot(const uint8_t* weights, const int8_t* inputs, int input_sum) {
    [[maybe_unused]] const __m256i mask = _mm256_set1_epi8(63);
    __m256i sum = _mm256_setzero_si256();
    for (int k = 0; k < kWidth; k += 128, weights += packed ? 96 : 128) {
        __m256i a = load(weights);
        __m256i b = load(weights + 32);
        __m256i c = load(weights + 64);
        __m256i d;
        if constexpr (packed) {
            auto low_four = _mm256_or_si256(_mm256_srli_epi16(_mm256_andnot_si256(mask, a), 6),
                                            _mm256_srli_epi16(_mm256_andnot_si256(mask, b), 4));
            d = _mm256_or_si256(low_four, _mm256_srli_epi16(_mm256_andnot_si256(mask, c), 2));
            a = _mm256_and_si256(a, mask);
            b = _mm256_and_si256(b, mask);
            c = _mm256_and_si256(c, mask);
        } else {
            d = load(weights + 96);
        }

        auto ab = _mm256_add_epi16(pair_products(a, load(inputs + k)),
                                   pair_products(b, load(inputs + k + 32)));
        auto cd = _mm256_add_epi16(pair_products(c, load(inputs + k + 64)),
                                   pair_products(d, load(inputs + k + 96)));
        // Four pairs fit in 16 bits (8 * 63^2 = 31752). Widen before accumulating.
        auto partial = _mm256_madd_epi16(_mm256_add_epi16(ab, cd), _mm256_set1_epi16(1));
        sum = _mm256_add_epi32(sum, partial);
    }
    // The stored unsigned weight u represents the signed odd code 2*u - 63.
    return 2 * horizontal_sum(sum) - 63 * input_sum;
}

static inline int hamming_distance(const uint64_t* weights, const uint64_t* inputs) {
    // Each 128-bit half of a shuffle needs its own table of four-bit popcounts.
    const auto table = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2,
                                        1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const auto mask = _mm256_set1_epi8(15);
    auto counts = _mm256_setzero_si256();
    static_assert(kSignWords == 72); // At most 18 * 8 set bits per byte counter.
    for (int k = 0; k < kSignWords; k += 4) {
        auto bits = _mm256_xor_si256(load(weights + k), load(inputs + k));
        auto low = _mm256_and_si256(bits, mask);
        auto high = _mm256_and_si256(_mm256_srli_epi16(bits, 4), mask);
        auto popcounts =
            _mm256_add_epi8(_mm256_shuffle_epi8(table, low), _mm256_shuffle_epi8(table, high));
        counts = _mm256_add_epi8(counts, popcounts);
    }
    auto sums = _mm256_sad_epu8(counts, _mm256_setzero_si256());
    auto halves = _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    return _mm_cvtsi128_si64(halves) + _mm_extract_epi64(halves, 1);
}

// Signed Hadamard transform. Apply the order-64 transform within each of 12
// rows, then the order-12 transform down each column. Both methods use the
// same unnormalized transform with the same fixed accumulation order.
NOINLINE void transform(const float* x, int block, float* output) {
    alignas(32) float rows[kWidth];
    alignas(32) float pairs[12][64];

    // First three butterfly stages within each vector. XOR with -0 flips
    // the sign bit on lanes where the butterfly needs a subtraction.
    for (int j = 0; j < kWidth; j += 8) {
        auto v =
            _mm256_mul_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(fixture.diagonals[block] + j));
        auto left = _mm256_permute_ps(v, 0xA0);
        auto right = _mm256_permute_ps(v, 0xF5);
        v = _mm256_addsub_ps(left, _mm256_xor_ps(right, _mm256_set1_ps(-0.f)));

        left = _mm256_permute_ps(v, 0x44);
        right = _mm256_permute_ps(v, 0xEE);
        auto flip_pairs = _mm256_setr_ps(0.f, 0.f, -0.f, -0.f, 0.f, 0.f, -0.f, -0.f);
        v = _mm256_add_ps(left, _mm256_xor_ps(right, flip_pairs));

        left = _mm256_permute2f128_ps(v, v, 0x00);
        right = _mm256_permute2f128_ps(v, v, 0x11);
        auto flip_half = _mm256_setr_ps(0.f, 0.f, 0.f, 0.f, -0.f, -0.f, -0.f, -0.f);
        v = _mm256_add_ps(left, _mm256_xor_ps(right, flip_half));
        _mm256_store_ps(rows + j, v);
    }

    // The remaining butterflies combine vectors 8, 16 and 32 entries apart.
    for (int stride = 8; stride < 64; stride *= 2) {
        for (int j = 0; j < kWidth; j += 2 * stride) {
            for (int k = 0; k < stride; k += 8) {
                auto left = _mm256_load_ps(rows + j + k);
                auto right = _mm256_load_ps(rows + j + k + stride);
                _mm256_store_ps(rows + j + k, _mm256_add_ps(left, right));
                _mm256_store_ps(rows + j + k + stride, _mm256_sub_ps(left, right));
            }
        }
    }

    // Reuse the sum and difference of each row pair across all 12 outputs.
    for (int row = 0; row < 12; row += 2) {
        for (int k = 0; k < 64; k += 8) {
            auto even = _mm256_load_ps(rows + row * 64 + k);
            auto odd = _mm256_load_ps(rows + (row + 1) * 64 + k);
            _mm256_store_ps(pairs[row] + k, _mm256_add_ps(even, odd));
            _mm256_store_ps(pairs[row + 1] + k, _mm256_sub_ps(even, odd));
        }
    }

    for (int row = 0; row < 12; ++row) {
        const float* terms[6];
        __m256 flips[6];
        for (int j = 0; j < 6; ++j) {
            // Equal coefficients select the sum. The first coefficient gives the sign.
            float first = fixture.hadamard12[row][2 * j];
            flips[j] = _mm256_set1_ps(first < 0 ? -0.f : 0.f);
            terms[j] = pairs[2 * j + (first != fixture.hadamard12[row][2 * j + 1])];
        }
        for (int k = 0; k < 64; k += 8) {
            auto sum = _mm256_xor_ps(flips[0], _mm256_load_ps(terms[0] + k));
            for (int j = 1; j < 6; ++j) {
                auto term = _mm256_xor_ps(flips[j], _mm256_load_ps(terms[j] + k));
                sum = _mm256_add_ps(sum, term);
            }
            _mm256_storeu_ps(output + 64 * row + k, sum);
        }
    }
}

// Scalar input quantization

static inline float max_abs(const float* x) {
    const auto magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 peaks[4];
    for (auto& peak : peaks) {
        peak = _mm256_setzero_ps();
    }
    for (int j = 0; j < kWidth; j += 32) {
        for (int k = 0; k < 4; ++k) {
            auto values = _mm256_and_ps(magnitude, _mm256_loadu_ps(x + j + 8 * k));
            peaks[k] = _mm256_max_ps(peaks[k], values);
        }
    }
    float lanes[8];
    _mm256_storeu_ps(
        lanes, _mm256_max_ps(_mm256_max_ps(peaks[0], peaks[1]), _mm256_max_ps(peaks[2], peaks[3])));
    return *std::max_element(lanes, lanes + 8);
}

static inline float sum_squares(const float* x) {
    __m256 sums[4];
    for (auto& sum : sums) {
        sum = _mm256_setzero_ps();
    }
    for (int j = 0; j < kWidth; j += 32) {
        for (int k = 0; k < 4; ++k) {
            auto values = _mm256_loadu_ps(x + j + 8 * k);
            sums[k] = _mm256_add_ps(sums[k], _mm256_mul_ps(values, values));
        }
    }
    float lanes[8];
    _mm256_storeu_ps(
        lanes, _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3])));
    return std::accumulate(lanes, lanes + 8, 0.f);
}

// A six-bit midrise grid has levels (2 * index + 1) * spacing / 2.
static inline __m256 odd_codes(__m256 x, __m256 inverse_spacing) {
    auto index = _mm256_floor_ps(_mm256_mul_ps(x, inverse_spacing));
    index = _mm256_min_ps(_mm256_max_ps(index, _mm256_set1_ps(-32)), _mm256_set1_ps(31));
    return _mm256_add_ps(_mm256_add_ps(index, index), _mm256_set1_ps(1));
}

NOINLINE void search(const float* x, Input& out) {
    float peak = std::max(1e-9f, max_abs(x));
    float best_error = INFINITY;
    for (float fraction : fixture.grid) {
        float spacing = peak * fraction / 32;
        const auto inverse = _mm256_set1_ps(1 / spacing);
        const auto half = _mm256_set1_ps(spacing * .5f);
        __m256 errors[4];
        for (auto& error : errors) {
            error = _mm256_setzero_ps();
        }
        for (int j = 0; j < kWidth; j += 32) {
            for (int k = 0; k < 4; ++k) {
                auto values = _mm256_loadu_ps(x + j + 8 * k);
                auto rounded = _mm256_mul_ps(odd_codes(values, inverse), half);
                auto diff = _mm256_sub_ps(values, rounded);
                errors[k] = _mm256_add_ps(errors[k], _mm256_mul_ps(diff, diff));
            }
        }
        auto totals =
            _mm256_add_ps(_mm256_add_ps(errors[0], errors[1]), _mm256_add_ps(errors[2], errors[3]));
        float lanes[8];
        _mm256_storeu_ps(lanes, totals);
        float error = std::accumulate(lanes, lanes + 8, 0.f);
        if (error < best_error) {
            best_error = error;
            out.scale = .5f * spacing;
        }
    }

    // Encode at the winning spacing. Keep the sum for the weight offset in scalar_dot.
    const auto inverse = _mm256_set1_ps(1 / (2 * out.scale));
    auto total = _mm256_setzero_si256();
    for (int j = 0; j < kWidth; j += 32) {
        __m256i codes[4];
        for (int k = 0; k < 4; ++k) {
            auto values = _mm256_loadu_ps(x + j + 8 * k);
            codes[k] = _mm256_cvttps_epi32(odd_codes(values, inverse));
            total = _mm256_add_epi32(total, codes[k]);
        }
        // AVX2 packs each 128-bit half separately. Restore the original coordinate order.
        auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(codes[0], codes[1]),
                                        _mm256_packs_epi32(codes[2], codes[3]));
        auto ordered =
            _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.codes + j), ordered);
    }
    out.code_sum = horizontal_sum(total);
}

// The three timed stages

template <Method method> NOINLINE void prepare(const float* x, Input& input) {
    alignas(32) float projected[kWidth];
    if constexpr (method == Hadamard) {
        input.scale = std::sqrt(sum_squares(x));
        for (int block = 0; block < kBlocks; ++block) {
            transform(x, block, projected);
            for (int j = 0; j < kWidth; j += 64) {
                uint64_t bits = 0;
                for (int k = 0; k < 64; k += 8) {
                    auto values = _mm256_load_ps(projected + j + k);
                    bits |= uint64_t(_mm256_movemask_ps(values)) << k;
                }
                input.signs[(kWidth * block + j) / 64] = bits;
            }
        }
    } else if constexpr (method == Plain) {
        search(x, input);
    } else {
        transform(x, 0, projected);
        search(projected, input);
        input.scale *= 1 / std::sqrt(float(kWidth));
    }
}

template <Method method>
NOINLINE void product(const uint8_t* weights, const Input& input, int* accumulators) {
    for (int row = 0; row < kWidth; ++row) {
        if constexpr (method == Hadamard) {
            auto signs = reinterpret_cast<const uint64_t*>(weights) + row * kSignWords;
            accumulators[row] = hamming_distance(signs, input.signs);
        } else {
            constexpr bool packed = method != RotatedByte;
            constexpr int bytes = packed ? kPackedRowBytes : kWidth;
            accumulators[row] =
                scalar_dot<packed>(weights + row * bytes, input.codes, input.code_sum);
        }
    }
}

template <Method method> NOINLINE void post(const int* accumulators, float scale, float* output) {
    for (int row = 0; row < kWidth; ++row) {
        if constexpr (method == Hadamard) {
            output[row] = scale * fixture.weight_norm[row] * sine_lookup[accumulators[row]] +
                          fixture.bias[row];
        } else {
            const auto& ref = fixture.scalar[method != Plain];
            output[row] = scale * ref.weight_scale[row] * accumulators[row] + fixture.bias[row];
        }
    }
}

// Offline weight packing and correctness checks

struct Bank {
    uint64_t* weights;
    size_t stride_words;
    Input inputs[kSamples];

    const uint8_t* at(int copy) const {
        return reinterpret_cast<const uint8_t*>(weights + copy * stride_words);
    }
};

Bank banks[4];

template <Method method> void pack_weights() {
    auto& bank = banks[method];
    constexpr size_t row_bytes = method == RotatedByte ? kWidth : kPackedRowBytes;
    constexpr size_t matrix_bytes = kWidth * row_bytes;
    bank.stride_words = matrix_bytes / sizeof(uint64_t);
    bank.weights = static_cast<uint64_t*>(std::aligned_alloc(64, matrix_bytes * kCalls));
    assert(bank.weights);
    std::memset(bank.weights, 0, matrix_bytes * kCalls);

    auto* bytes = reinterpret_cast<uint8_t*>(bank.weights);
    const auto& ref = fixture.scalar[method != Plain];
    if constexpr (method == Hadamard) {
        for (int i = 0; i < kWidth; ++i) {
            for (int j = 0; j < kSignCount; ++j) {
                assert(fixture.weight_signs[i][j] != 0);
                if (fixture.weight_signs[i][j] < 0) {
                    bank.weights[i * kSignWords + j / 64] |= uint64_t(1) << (j % 64);
                }
            }
        }
    } else if constexpr (method == RotatedByte) {
        for (int i = 0; i < kWidth; ++i) {
            for (int j = 0; j < kWidth; ++j) {
                bytes[i * kWidth + j] = (int(ref.weights[i][j]) + 63) / 2;
            }
        }
    } else {
        // Pack four 32-code vectors into 96 bytes. See the diagram above scalar_dot.
        for (int i = 0; i < kWidth; ++i) {
            for (int j = 0; j < kWidth; j += 128, bytes += 96) {
                for (int lane = 0; lane < 32; ++lane) {
                    int fourth = (int(ref.weights[i][j + 96 + lane]) + 63) / 2;
                    for (int part = 0; part < 3; ++part) {
                        int offset = part * 32 + lane;
                        int code = (int(ref.weights[i][j + offset]) + 63) / 2;
                        int high_bits = (fourth >> (2 * part)) & 3;
                        bytes[offset] = code | (high_bits << 6);
                    }
                }
            }
        }
    }

    // Only the addresses change when cycling through the copies.
    for (int copy = 1; copy < kCalls; ++copy) {
        std::memcpy(bank.weights + copy * bank.stride_words, bank.weights, matrix_bytes);
    }
}

static inline bool negative(const Input& input, int bit) {
    return (input.signs[bit / 64] >> (bit % 64)) & 1;
}

template <Method method> void verify() {
    auto& bank = banks[method];
    const auto& ref = fixture.scalar[method != Plain];
    double squared_error = 0;
    double target_energy = 0;
    double max_error = 0;
    int differences = 0;

    for (int sample = 0; sample < kSamples; ++sample) {
        // Retain these encoded inputs for the product-only and output-only timings.
        auto& input = bank.inputs[sample];
        prepare<method>(fixture.inputs[sample], input);
        int accumulators[kWidth];
        float output[kWidth];
        product<method>(bank.at(0), input, accumulators);
        post<method>(accumulators, input.scale, output);

        if constexpr (method == Hadamard) {
            for (int j = 0; j < kSignCount; ++j) {
                differences += negative(input, j) != (fixture.input_signs[sample][j] < 0);
            }
        } else {
            for (int j = 0; j < kWidth; ++j) {
                differences += input.codes[j] != ref.inputs[sample][j];
            }
        }

        // Check every SIMD accumulator against the unpacked scalar calculation.
        for (int row = 0; row < kWidth; ++row) {
            int expected = 0;
            if constexpr (method == Hadamard) {
                for (int j = 0; j < kSignCount; ++j) {
                    expected += negative(input, j) != (fixture.weight_signs[row][j] < 0);
                }
            } else {
                for (int j = 0; j < kWidth; ++j) {
                    expected += int(input.codes[j]) * ref.weights[row][j];
                }
            }
            assert(accumulators[row] == expected);

            double target =
                method == Hadamard ? fixture.binary_output[sample][row] : ref.output[sample][row];
            squared_error += std::pow(output[row] - target, 2);
            target_energy += target * target;
            max_error = std::max(max_error, std::abs(output[row] - target));
        }
    }

    double relative_rms = std::sqrt(squared_error / target_energy);
    std::fprintf(stderr,
                 "%s exact integer checks passed, input code differences %d, "
                 "relative RMS %.9g max abs %.9g\n",
                 kLabels[method], differences, relative_rms, max_error);
    assert(differences == 0 && relative_rms < 1e-5);
}

// Timing protocol

enum Stage { Full, Product, Prepare, Output, Search };
constexpr const char* kStages[] = {"full", "product", "input", "output", "search"};
alignas(64) float rotated_inputs[kSamples][kWidth];

template <Method method, Stage stage> double run(bool cycle_weights) {
    const auto& bank = banks[method];
    alignas(64) int accumulators[kWidth];
    alignas(64) float result[kWidth];
    Input input{};

    // The output-only measurement starts with precomputed products.
    alignas(64) static int saved[kSamples][kWidth];
    if constexpr (stage == Output) {
        for (int k = 0; k < kSamples; ++k) {
            product<method>(bank.at(0), bank.inputs[k], saved[k]);
        }
    }

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < kCalls; ++i) {
        int k = i % kSamples;
        [[maybe_unused]] const auto* weights = bank.at(cycle_weights ? i : 0);
        if constexpr (stage == Full || stage == Prepare) {
            prepare<method>(fixture.inputs[k], input);
        }
        if constexpr (stage == Full || stage == Product) {
            product<method>(weights, stage == Product ? bank.inputs[k] : input, accumulators);
        }
        if constexpr (stage == Full || stage == Output) {
            post<method>(stage == Output ? saved[k] : accumulators,
                         stage == Output ? bank.inputs[k].scale : input.scale, result);
        }
        if constexpr (stage == Search) {
            // Search alone uses normalized rotated inputs. The full path
            // folds normalization into the selected scale after the search.
            search(rotated_inputs[k], input);
        }
        // Make each call's outputs observable to the compiler without timing a checksum.
        asm volatile("" : : "r"(&input), "r"(accumulators), "r"(result) : "memory");
    }
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / kCalls;
}

struct Task {
    Method method;
    Stage stage;
    bool cycle_weights;
    double (*measure)(bool);
};

template <Method method> void add_tasks(std::vector<Task>& tasks) {
    // Only the full layer and the product read weights during the timed region.
    for (bool cycle : {false, true}) {
        tasks.push_back({method, Full, cycle, run<method, Full>});
        tasks.push_back({method, Product, cycle, run<method, Product>});
    }
    tasks.push_back({method, Prepare, false, run<method, Prepare>});
    tasks.push_back({method, Output, false, run<method, Output>});
    if constexpr (method == Rotated) {
        tasks.push_back({method, Search, false, run<method, Search>});
    }
}

void benchmark() {
    std::vector<Task> tasks;
    add_tasks<Hadamard>(tasks);
    add_tasks<Plain>(tasks);
    add_tasks<Rotated>(tasks);
    add_tasks<RotatedByte>(tasks);

    std::mt19937 rng(917);
    std::puts("round,method,component,sweep,us_per_call");
    for (int round = -kWarmupRounds; round < kRounds; ++round) {
        std::shuffle(tasks.begin(), tasks.end(), rng);
        for (const auto& task : tasks) {
            // Sweep 0 primes the same matrix with one extra batch of 256 calls.
            // Sweep 1 visits a different copy on each call and skips that batch.
            if (!task.cycle_weights) {
                task.measure(false);
            }
            double us = task.measure(task.cycle_weights);
            if (round >= 0) {
                std::printf("%d,%s,%s,%d,%.7f\n", round, kLabels[task.method], kStages[task.stage],
                            task.cycle_weights, us);
            }
        }
    }
}

int main(int argc, char** argv) {
    assert(argc == 2 || (argc == 3 && std::strcmp(argv[2], "check") == 0));
    std::ifstream input(argv[1], std::ios::binary);
    input.read(reinterpret_cast<char*>(&fixture), sizeof(fixture));
    assert(input && input.peek() == EOF);

    // A mismatch count d gives a signed dot product of kSignCount - 2*d.
    for (int d = 0; d <= kSignCount; ++d) {
        sine_lookup[d] = std::sin((kSignCount - 2 * d) * M_PI / (2 * kSignCount));
    }
    for (int k = 0; k < kSamples; ++k) {
        transform(fixture.inputs[k], 0, rotated_inputs[k]);
        for (float& value : rotated_inputs[k]) {
            value *= 1 / std::sqrt(float(kWidth));
        }
    }

    pack_weights<Hadamard>();
    verify<Hadamard>();
    pack_weights<Plain>();
    verify<Plain>();
    pack_weights<Rotated>();
    verify<Rotated>();
    pack_weights<RotatedByte>();
    verify<RotatedByte>();

    if (argc == 2) {
        benchmark();
    }
    for (auto& bank : banks) {
        std::free(bank.weights);
    }
}
