#include <cmath>
#include <cfloat>
#include <vector>
#include <random>
#include <cstdio>
#include <omp.h>

// same kernel as attention_template_cpu.py
void attention_forward(const float* Q, const float* K, const float* V,
                       float* O, int S, int D) {
    float scale = 1.0f / std::sqrt((float)D);

    #pragma omp parallel
    {
        std::vector<float> scores(S);

        #pragma omp for schedule(static)
        for (int i = 0; i < S; i++) {
            const float* qi = Q + i * D;

            float max_score = -FLT_MAX;
            for (int j = 0; j < S; j++) {
                const float* kj = K + j * D;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < D; d++)
                    dot += qi[d] * kj[d];
                scores[j] = dot * scale;
                if (scores[j] > max_score) max_score = scores[j];
            }

            float sum_exp = 0.0f;
            for (int j = 0; j < S; j++) {
                scores[j] = std::exp(scores[j] - max_score);
                sum_exp += scores[j];
            }
            for (int j = 0; j < S; j++) scores[j] /= sum_exp;

            float* oi = O + i * D;
            for (int d = 0; d < D; d++) oi[d] = 0.0f;
            for (int j = 0; j < S; j++) {
                const float* vj = V + j * D;
                float w = scores[j];
                #pragma omp simd
                for (int d = 0; d < D; d++)
                    oi[d] += w * vj[d];
            }
        }
    }
}

int main() {
    const int S = 512, D = 64;
    const int WARMUP = 5, REPS = 200;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> Q(S*D), K(S*D), V(S*D), O(S*D);
    for (auto& x : Q) x = dist(rng);
    for (auto& x : K) x = dist(rng);
    for (auto& x : V) x = dist(rng);

    printf("Warming up...\n");
    for (int i = 0; i < WARMUP; i++)
        attention_forward(Q.data(), K.data(), V.data(), O.data(), S, D);

    printf("Running %d iterations (S=%d D=%d)...\n", REPS, S, D);
    for (int i = 0; i < REPS; i++)
        attention_forward(Q.data(), K.data(), V.data(), O.data(), S, D);

    // print one value so the compiler can't eliminate the computation
    printf("Done. O[0]=%f\n", O[0]);
    return 0;
}
