/* Шаг ансамбля на C: та же арифметика, что в шаговом ONNX-графе, одним вызовом на строку.

   Зачем: в ORT каждый узел графа стоит ~0.8 мкс накладных расходов независимо от арифметики,
   и тройка упирается в лимит времени узлами, а не FLOPs (docs/results/latency.md).

   Участники (раскладку весов пишет src/cexport.py, порядок чтения здесь — тот же):
     1 — residual LSTM, 2 — residual GRU (src/models/residual.py): (кодировщик входа) → d, L блоков
         [x += proj(RNN(norm1 x)); (x += внимание по окну); x += down(value · silu(gate)),
          (value, gate) = up(norm2 x)] → голова;
     3 — MLP на [x, отклонения от EMA, EMA-волатильность] (src/models/mlp.py): нормировка → Linear+ReLU × 2
         → голова;
     4 — обычный стек LSTM, 5 — GRU (src/models/recurrent.py): L слоёв → голова по h последнего.
   Голова — свёрнутая распределительная (FusedDistHead): по таргету softmax(W z + b)·values.

   Матрицы лежат упакованными (`pack` в cexport.py): блоками по 64 выхода, внутри блока — вход за
   входом, 64 веса подряд. Тогда y = W x — это 8 векторных аккумуляторов в регистрах и по одному
   FMA на загрузку, без горизонтальных сумм. Векторы — расширения GCC (vector_size): под
   -march=native это AVX2/AVX-512, под x86-64-v2 — пары SSE, код один.

   Интерфейс для ctypes: cinit(план, веса, смешивание, состояние) один раз, creset() на новой посл.,
   cstep(x, out) на строку; out[2] = Σ blend_i · прогноз_i. Порядок операций фиксирован —
   результат побитово повторяется при той же сборке.
*/
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAXM 16
#define PLAN 12   /* целых на участника в плане */
#define SCR 4096
#define BLK 64    /* выходов в блоке упакованной матрицы */

typedef float v8 __attribute__((vector_size(32)));
typedef int v8i __attribute__((vector_size(32)));

static inline v8 ld(const float *p) { v8 r; memcpy(&r, p, sizeof r); return r; }
static inline void st(float *p, v8 v) { memcpy(p, &v, sizeof v); }
static inline v8 bc(float x) { return (v8){x, x, x, x, x, x, x, x}; }
/* Выбор по маске сравнения (в C у векторов нет «?:»): маска — все единицы или нули в дорожке. */
static inline v8 sel(v8i mask, v8 a, v8 b) { return (v8)(((v8i)a & mask) | ((v8i)b & ~mask)); }

/* exp по 8: 2^n · P(r), r = x − n·ln2, |r| ≤ ln2/2; полином Cephes, отн. ошибка ~1e-7. */
static inline v8 vexp(v8 x) {
    x = sel(x < bc(88.0f), x, bc(88.0f));
    x = sel(x > bc(-88.0f), x, bc(-88.0f));
    /* n = floor(x·log2e + 0.5) без трюка «+ 1.5·2^23 − 1.5·2^23»: под -ffast-math его сокращают. */
    v8 t = x * bc(1.44269504088896341f) + bc(0.5f);
    v8i ti = __builtin_convertvector(t, v8i);                  /* к нулю */
    ti += (v8i)(__builtin_convertvector(ti, v8) > t);           /* −1 там, где отрицательное округлилось вверх */
    v8 n = __builtin_convertvector(ti, v8);
    v8 r = x - n * bc(0.693359375f) + n * bc(2.12194440e-4f);
    v8 p = bc(1.9875691500e-4f);
    p = p * r + bc(1.3981999507e-3f);
    p = p * r + bc(8.3334519073e-3f);
    p = p * r + bc(4.1665795894e-2f);
    p = p * r + bc(1.6666665459e-1f);
    p = p * r + bc(5.0000001201e-1f);
    p = p * r * r + r + bc(1.0f);
    v8i e = (ti + 127) << 23;
    return p * (v8)e;
}
static inline v8 vsigm(v8 x) { return bc(1.0f) / (bc(1.0f) + vexp(-x)); }
static inline v8 vtanh(v8 x) { return bc(2.0f) / (bc(1.0f) + vexp(x * bc(-2.0f))) - bc(1.0f); }

static inline float sexp(float x) { v8 v = vexp(bc(x)); return v[0]; }
static inline float ssigm(float x) { return 1.f / (1.f + sexp(-x)); }
static inline float stanh(float x) { return 2.f / (1.f + sexp(-2.f * x)) - 1.f; }

/* Поэлементно по массиву: f = 0 — сигмоида, 1 — tanh. */
static void apply(float *a, int n, int f) {
    int i = 0;
    for (; i + 8 <= n; i += 8) st(a + i, f ? vtanh(ld(a + i)) : vsigm(ld(a + i)));
    for (; i < n; i++) a[i] = f ? stanh(a[i]) : ssigm(a[i]);
}

/* y = W x + b (b может быть NULL), W упакована по BLK выходов. */
static void gemv(const float *W, const float *b, const float *x, float *y, int out, int in) {
    int o0 = 0;
    for (; o0 + BLK <= out; o0 += BLK) {
        const float *w = W + (long)o0 * in;
        v8 a0, a1, a2, a3, a4, a5, a6, a7;
        if (b) { a0 = ld(b + o0); a1 = ld(b + o0 + 8); a2 = ld(b + o0 + 16); a3 = ld(b + o0 + 24);
                 a4 = ld(b + o0 + 32); a5 = ld(b + o0 + 40); a6 = ld(b + o0 + 48); a7 = ld(b + o0 + 56); }
        else { a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = bc(0.f); }
        for (int i = 0; i < in; i++, w += BLK) {
            v8 xi = bc(x[i]);
            a0 += ld(w) * xi; a1 += ld(w + 8) * xi; a2 += ld(w + 16) * xi; a3 += ld(w + 24) * xi;
            a4 += ld(w + 32) * xi; a5 += ld(w + 40) * xi; a6 += ld(w + 48) * xi; a7 += ld(w + 56) * xi;
        }
        st(y + o0, a0); st(y + o0 + 8, a1); st(y + o0 + 16, a2); st(y + o0 + 24, a3);
        st(y + o0 + 32, a4); st(y + o0 + 40, a5); st(y + o0 + 48, a6); st(y + o0 + 56, a7);
    }
    const int rest = out - o0;                   /* хвост: блок шириной rest, по 8 векторно */
    if (rest) {
        const float *w = W + (long)o0 * in;
        const int nv = rest / 8, r0 = nv * 8;
        v8 acc[BLK / 8];
        float tail[8];
        for (int j = 0; j < nv; j++) acc[j] = b ? ld(b + o0 + 8 * j) : bc(0.f);
        for (int k = r0; k < rest; k++) tail[k - r0] = b ? b[o0 + k] : 0.f;
        for (int i = 0; i < in; i++, w += rest) {
            const float xi = x[i];
            v8 xv = bc(xi);
            for (int j = 0; j < nv; j++) acc[j] += ld(w + 8 * j) * xv;
            for (int k = r0; k < rest; k++) tail[k - r0] += w[k] * xi;
        }
        for (int j = 0; j < nv; j++) st(y + o0 + 8 * j, acc[j]);
        for (int k = r0; k < rest; k++) y[o0 + k] = tail[k - r0];
    }
}

/* 8 × int8 → 8 × float. Под AVX2 — vpmovsxbd + vcvtdq2ps; прямое convertvector(char → float)
   gcc разворачивает в поштучные vcvtsi2ss (в 10 раз медленнее, проверено). */
#ifdef __AVX2__
#include <immintrin.h>
static inline v8 ldq(const signed char *p) {
    return (v8)_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)p)));
}
#else
typedef signed char v8c __attribute__((vector_size(8)));
static inline v8 ldq(const signed char *p) {
    v8c c; memcpy(&c, p, sizeof c);
    return __builtin_convertvector(__builtin_convertvector(c, v8i), v8);
}
#endif

/* y = scale ⊙ (Q x) + b: веса int8 с масштабом на выход, упакованы так же, по BLK выходов. */
static void gemv_q8(const signed char *Q, const float *scale, const float *b, const float *x, float *y,
                    int out, int in) {
    int o0 = 0;
    for (; o0 + BLK <= out; o0 += BLK) {
        const signed char *w = Q + (long)o0 * in;
        v8 a0 = bc(0.f), a1 = bc(0.f), a2 = bc(0.f), a3 = bc(0.f), a4 = bc(0.f), a5 = bc(0.f), a6 = bc(0.f), a7 = bc(0.f);
        for (int i = 0; i < in; i++, w += BLK) {
            v8 xi = bc(x[i]);
            a0 += ldq(w) * xi; a1 += ldq(w + 8) * xi; a2 += ldq(w + 16) * xi; a3 += ldq(w + 24) * xi;
            a4 += ldq(w + 32) * xi; a5 += ldq(w + 40) * xi; a6 += ldq(w + 48) * xi; a7 += ldq(w + 56) * xi;
        }
        const float *sc = scale + o0, *bb = b + o0;
        float *yy = y + o0;
        st(yy, a0 * ld(sc) + ld(bb)); st(yy + 8, a1 * ld(sc + 8) + ld(bb + 8));
        st(yy + 16, a2 * ld(sc + 16) + ld(bb + 16)); st(yy + 24, a3 * ld(sc + 24) + ld(bb + 24));
        st(yy + 32, a4 * ld(sc + 32) + ld(bb + 32)); st(yy + 40, a5 * ld(sc + 40) + ld(bb + 40));
        st(yy + 48, a6 * ld(sc + 48) + ld(bb + 48)); st(yy + 56, a7 * ld(sc + 56) + ld(bb + 56));
    }
    const int rest = out - o0;                   /* хвост: по 8 векторно, остаток поштучно */
    if (rest) {
        const signed char *w = Q + (long)o0 * in;
        const int nv = rest / 8, r0 = nv * 8;
        v8 acc[BLK / 8];
        float tail[8] = {0.f};
        for (int j = 0; j < nv; j++) acc[j] = bc(0.f);
        for (int i = 0; i < in; i++, w += rest) {
            const float xi = x[i];
            v8 xv = bc(xi);
            for (int j = 0; j < nv; j++) acc[j] += ldq(w + 8 * j) * xv;
            for (int k = r0; k < rest; k++) tail[k - r0] += (float)w[k] * xi;
        }
        for (int j = 0; j < nv; j++) st(y + o0 + 8 * j, acc[j] * ld(scale + o0 + 8 * j) + ld(b + o0 + 8 * j));
        for (int k = r0; k < rest; k++) y[o0 + k] = tail[k - r0] * scale[o0 + k] + b[o0 + k];
    }
}

/* Режим 2: целочисленное умножение. Вход квантуется в u8 по своему min/max: x ≈ lo + s·xq, xq ∈ [0, 255];
   W x ≈ scale ⊙ (s · Σ q·xq + lo · Σ q) — Σ q (сумма строки) лежит в весах. Суммы Σ q·xq точные в int32
   на любом пути, поэтому VNNI, AVX2 и скалярная сборка дают побитово одно и то же.
   Раскладка весов — pack_i8 в cexport.py: блоки по 16 выходов, в блоке — группы по 4 входа, 64 байта на группу
   (выход за выходом, его 4 входа подряд = одна 32-битная дорожка vpdpbusd). */
static uint8_t XQ[SCR + 64];
static int32_t ACC[SCR + 16];

static void sums_i8(int32_t *acc, const signed char *W, const uint8_t *xq, int ng, int gp) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /* vpdpbusd: u8 × s8 по четыре в дорожке сразу в int32; четыре аккумулятора прячут задержку цепочки. */
    for (int ib = 0; ib < gp / 16; ib++) {
        const signed char *w = W + (long)ib * ng * 64;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        int g = 0;
        for (; g + 4 <= ng; g += 4) {
            int32_t x0, x1, x2, x3;
            memcpy(&x0, xq + 4 * g, 4); memcpy(&x1, xq + 4 * g + 4, 4);
            memcpy(&x2, xq + 4 * g + 8, 4); memcpy(&x3, xq + 4 * g + 12, 4);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(x0), _mm512_loadu_si512((const void *)(w + (long)g * 64)));
            a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32(x1), _mm512_loadu_si512((const void *)(w + (long)g * 64 + 64)));
            a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32(x2), _mm512_loadu_si512((const void *)(w + (long)g * 64 + 128)));
            a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32(x3), _mm512_loadu_si512((const void *)(w + (long)g * 64 + 192)));
        }
        for (; g < ng; g++) {
            int32_t x0;
            memcpy(&x0, xq + 4 * g, 4);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(x0), _mm512_loadu_si512((const void *)(w + (long)g * 64)));
        }
        _mm512_storeu_si512((void *)(acc + 16 * ib), _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3)));
    }
#elif defined(__AVX2__)
    /* Без VNNI: pmaddubsw насыщает пары u8 × s8 (255·127·2 > 32767), поэтому обе стороны — в int16 и pmaddwd:
       16 байт группы = 4 выхода × 4 входа → 8 сумм пар в int32; пары складываются в конце блока. */
    for (int ib = 0; ib < gp / 16; ib++) {
        const signed char *w = W + (long)ib * ng * 64;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        for (int g = 0; g < ng; g++) {
            int32_t x4;
            memcpy(&x4, xq + 4 * g, 4);
            const __m128i x16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(x4));
            const __m256i xv = _mm256_set1_epi64x(_mm_cvtsi128_si64(x16));
            const signed char *r = w + (long)g * 64;
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)r)), xv));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(r + 16))), xv));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(r + 32))), xv));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(r + 48))), xv));
        }
        int32_t t[32];
        _mm256_storeu_si256((__m256i *)t, s0); _mm256_storeu_si256((__m256i *)(t + 8), s1);
        _mm256_storeu_si256((__m256i *)(t + 16), s2); _mm256_storeu_si256((__m256i *)(t + 24), s3);
        for (int o = 0; o < 16; o++) acc[16 * ib + o] = t[2 * o] + t[2 * o + 1];
    }
#else
    for (int ib = 0; ib < gp / 16; ib++) {
        const signed char *w = W + (long)ib * ng * 64;
        for (int o = 0; o < 16; o++) {
            int32_t a = 0;
            for (int g = 0; g < ng; g++)
                for (int k = 0; k < 4; k++) a += (int32_t)w[(long)g * 64 + 4 * o + k] * (int32_t)xq[4 * g + k];
            acc[16 * ib + o] = a;
        }
    }
#endif
}

static void gemv_i8(const signed char *Q, const float *scale, const float *rsum, const float *b, const float *x,
                    float *y, int out, int in) {
    float lo = x[0], hi = x[0];
    for (int i = 1; i < in; i++) { lo = x[i] < lo ? x[i] : lo; hi = x[i] > hi ? x[i] : hi; }
    const float s = hi > lo ? (hi - lo) / 255.f : 1.f, inv = 1.f / s;
    const int ng = (in + 3) / 4, gp = (out + 15) / 16 * 16;
    for (int i = 0; i < in; i++) {
        float t = (x[i] - lo) * inv + 0.5f;
        t = t < 255.f ? t : 255.f;
        XQ[i] = (uint8_t)(int)t;
    }
    for (int i = in; i < 4 * ng; i++) XQ[i] = 0;
    sums_i8(ACC, Q, XQ, ng, gp);
    for (int o = 0; o < out; o++) y[o] = scale[o] * (s * (float)ACC[o] + lo * rsum[o]) + b[o];
}

/* Округление float32 до ближайшего float16 (к чётному), обратно во float32 — как torch .half().float().
   Train хранится во float16, сервер даёт float32: PLE считается по одинаково округлённому входу.
   Переполнение float16 (|x| ≥ 65520) не обрабатывается: признаки много меньше. */
static inline float round_half(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return f;
    if (a < 0x38800000u) return rintf(f * 16777216.0f) / 16777216.0f;   /* субнормали float16: шаг 2^-24 */
    u += 0x00000fffu + ((u >> 13) & 1u);
    u &= 0xffffe000u;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* Режим весов текущего участника: 0 — fp32, 1 — int8 с масштабом на выход, 2 — int8 и u8-вход (gemv_i8). */
static int QMODE;

/* Линейный слой из потока весов p: fp32 — [W упак. (out·in), b (out)]; int8 — [Q упак., добитый до
   кратного 4 байт, (out·in + 3)/4 float-слотов; scale (out); b (out)]. Возвращает p за слоем. */
static const float *lin(const float *p, const float *x, float *y, int out, int in) {
    if (!QMODE) {
        gemv(p, p + (long)out * in, x, y, out, in);
        return p + (long)out * in + out;
    }
    if (QMODE == 2) {                            /* [байты (16·⌈out/16⌉·⌈in/4⌉ слотов), scale, Σ q, b] */
        const long slots = (long)((out + 15) / 16 * 16) * ((in + 3) / 4);
        const float *scale = p + slots, *rsum = scale + out, *b = rsum + out;
        gemv_i8((const signed char *)p, scale, rsum, b, x, y, out, in);
        return b + out;
    }
    const long slots = ((long)out * in + 3) / 4;
    const float *scale = p + slots, *b = scale + out;
    gemv_q8((const signed char *)p, scale, b, x, y, out, in);
    return b + out;
}

/* w1, w2 — у MLP ширины слоёв, у residual — окно и размерность внимания (0 — без внимания).
   nvol — у MLP число шкал EMA-волатильности (в плане — на месте d, у MLP иначе пустом).
   t — шагов с начала посл.: по нему кольцо окна внимания знает, где текущий слот. */
typedef struct {
    int type, in, d, h, ffn, v, layers, w1, w2, nscale, nvol, q;
    const float *w;
    float *s;
    float blend;
    long t;
} Member;

static Member M[MAXM];
static int NM;
static float *STATE;
static long NSTATE;

static int rnn_state_size(const Member *m) {
    if (m->type == 1 || m->type == 4) return m->layers * 2 * m->h;
    return m->layers * m->h;
}

/* У residual nscale — биты: 1 — поток на входе (состояние ещё 112 чисел прошлой строки после колец внимания),
   2 — кодировщик входа (PLE и входной MLP; параметры — заголовком в весах, состояния нет). */
static int state_size(const Member *m) {
    if (m->type == 1 || m->type == 2)
        return rnn_state_size(m) + m->layers * m->w1 * 2 * m->w2 + 112 * (m->nscale & 1);
    if (m->type == 4 || m->type == 5) return rnn_state_size(m);
    return 112 * (m->nscale + m->nvol);
}

/* plan: NM, затем по PLAN целых на участника: type in d h ffn v layers w1 w2 nscale w_off (в float) q.
   У residual w1, w2 — окно и размерность внимания (0, 0 — без него); у MLP d — число шкал волатильности. */
int cinit(const int *plan, const float *weights, const float *blend, float *state) {
    NM = plan[0];
    if (NM < 1 || NM > MAXM) return -1;
    long off = 0;
    for (int i = 0; i < NM; i++) {
        const int *p = plan + 1 + i * PLAN;
        Member *m = &M[i];
        m->type = p[0]; m->in = p[1]; m->d = p[2]; m->h = p[3]; m->ffn = p[4]; m->v = p[5];
        m->layers = p[6]; m->w1 = p[7]; m->w2 = p[8]; m->nscale = p[9];
        m->nvol = m->type == 3 ? m->d : 0;
        m->w = weights + p[10];
        m->q = p[11];
        m->s = state + off;
        m->blend = blend[i];
        m->t = 0;
        off += state_size(m);
        if (m->d + m->h > SCR / 2 || m->in + m->h > SCR / 2 || m->h * 4 > SCR || m->ffn > SCR || m->w1 > SCR || m->v > SCR
            || 112 * (1 + m->nscale + m->nvol) > SCR || 4 * m->w2 > SCR)
            return -2;
    }
    STATE = state; NSTATE = off;
    return (int)off;
}

void creset(void) {
    memset(STATE, 0, sizeof(float) * NSTATE);
    for (int i = 0; i < NM; i++) M[i].t = 0;
}

static void rmsnorm(const float *x, const float *g, float *y, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.f / sqrtf(s / n + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = x[i] * r * g[i];
}

/* Голова: values (v), затем 2 × линейный слой d → v. */
static void head(const float *p, const float *z, int d, int v, float *out, float *scr) {
    const int mode = QMODE;
    if (QMODE == 2) QMODE = 1;                   /* голова и в режиме 2 — int8-веса на fp32-входе (cexport._head) */
    const float *vals = p;
    p += v;
    for (int k = 0; k < 2; k++) {
        p = lin(p, z, scr, v, d);
        float m = scr[0];
        for (int i = 1; i < v; i++) if (scr[i] > m) m = scr[i];
        for (int i = 0; i < v; i++) scr[i] -= m;
        int i = 0;
        for (; i + 8 <= v; i += 8) st(scr + i, vexp(ld(scr + i)));
        for (; i < v; i++) scr[i] = sexp(scr[i]);
        float num = 0.f, den = 0.f;
        for (i = 0; i < v; i++) { num += scr[i] * vals[i]; den += scr[i]; }
        out[k] = num / den;
    }
    QMODE = mode;
}

/* Один слой RNN на входе xin (n чисел), состояние s: LSTM — [h, c], GRU — [h]. zh — буфер ≥ n + h,
   g, t — ≥ 4h. Возвращает указатель на веса за слоем; новое h — в s. */
static const float *rnn_layer(int lstm, const float *p, const float *xin, int n, int h, float *s,
                              float *zh, float *g, float *t) {
    float *hs = s;
    if (lstm) {
        /* Одна матрица [Wih | Whh] на вход [x, h], смещение bih + bhh; гейты i, f, g, o. */
        float *cs = s + h;
        if (zh != xin) memcpy(zh, xin, sizeof(float) * n);
        memcpy(zh + n, hs, sizeof(float) * h);
        p = lin(p, zh, g, 4 * h, n + h);
        apply(g, 2 * h, 0);                          /* i, f */
        apply(g + 2 * h, h, 1);                      /* g */
        apply(g + 3 * h, h, 0);                      /* o */
        for (int i = 0; i < h; i++) cs[i] = g[h + i] * cs[i] + g[i] * g[2 * h + i];
        memcpy(t, cs, sizeof(float) * h);
        apply(t, h, 1);
        for (int i = 0; i < h; i++) hs[i] = g[3 * h + i] * t[i];
    } else {
        /* GRU: r, z — по сумме; n = tanh(Win x + bin + r ⊙ (Whn h + bhn)). */
        p = lin(p, xin, g, 3 * h, n);
        p = lin(p, hs, t, 3 * h, h);
        for (int i = 0; i < 2 * h; i++) g[i] += t[i];
        apply(g, 2 * h, 0);
        for (int i = 0; i < h; i++) g[2 * h + i] += g[i] * t[2 * h + i];
        apply(g + 2 * h, h, 1);
        for (int i = 0; i < h; i++) hs[i] = (1.f - g[h + i]) * g[2 * h + i] + g[h + i] * hs[i];
    }
    return p;
}

/* Внимание по окну W последних шагов (WindowAttention в src/models/residual.py): x += out(Σ π_i v_i),
   π = softmax(k_i·q + lag_i), позиция окна i: 0 — старейший шаг, W − 1 — текущий.
   Окно — кольцо на W слотов: текущий шаг пишется в слот cur = t mod W поверх старейшего, позиция i ↔
   слот cur + 1 + i. Ключи лежат по измерениям, K[j·W + слот], — логиты всех слотов считаются векторно
   по окну без горизонтальных сумм; значения — по слотам, V[слот·dim + j]. Нулевое кольцо в начале
   посл. — те же нулевые пары, что в torch: логит = lag, вклад ноль. Масштаб dim^−½ вшит в запрос.
   Буферы: z — ≥ d, q — ≥ 4·dim, lg — ≥ W. */
static const float *attention(const float *p, float *x, int d, int W, int dim, float *ring, long t,
                              float *z, float *q, float *lg) {
    float *K = ring, *V = ring + (long)W * dim;
    rmsnorm(x, p, z, d); p += d;
    const float *lag = p; p += W;
    p = lin(p, z, q, dim, d);
    float *kv = q + dim, *mixed = q + 3 * dim;
    p = lin(p, z, kv, 2 * dim, d);
    const int cur = (int)(t % W), older = W - 1 - cur;   /* слотов после cur — позиции 0 … older − 1 */
    for (int j = 0; j < dim; j++) K[(long)j * W + cur] = kv[j];
    memcpy(V + (long)cur * dim, kv + dim, sizeof(float) * dim);
    memcpy(lg + cur + 1, lag, sizeof(float) * older);
    memcpy(lg, lag + older, sizeof(float) * (cur + 1));
    for (int j = 0; j < dim; j++) {
        const float *kj = K + (long)j * W;
        const v8 qj = bc(q[j]);
        int s = 0;
        for (; s + 8 <= W; s += 8) st(lg + s, ld(lg + s) + ld(kj + s) * qj);
        for (; s < W; s++) lg[s] += kj[s] * q[j];
    }
    float m = lg[0];
    for (int s = 1; s < W; s++) if (lg[s] > m) m = lg[s];
    int s = 0;
    for (; s + 8 <= W; s += 8) st(lg + s, vexp(ld(lg + s) - bc(m)));
    for (; s < W; s++) lg[s] = sexp(lg[s] - m);
    float den = 0.f;
    for (s = 0; s < W; s++) den += lg[s];
    const float inv = 1.f / den;
    for (int j = 0; j < dim; j++) mixed[j] = 0.f;
    for (s = 0; s < W; s++) {
        const float *v = V + (long)s * dim, w = lg[s] * inv;
        for (int j = 0; j < dim; j++) mixed[j] += w * v[j];
    }
    p = lin(p, mixed, z, d, dim);
    for (int j = 0; j < d; j++) x[j] += z[j];
    return p;
}

static void step_res(const Member *m, const float *x, float *out) {
    float xs[SCR / 4], zh[SCR / 2], g[SCR], t[SCR];
    const int d = m->d, h = m->h, lstm = m->type == 1, W = m->w1, dim = m->w2;
    const float *p = m->w;
    int n = 112;
    for (int j = 0; j < 112; j++) t[j] = x[j];
    if (m->nscale & 1) {                             /* вход [x, x − prev], prev ← x */
        float *prev = m->s + rnn_state_size(m) + (long)m->layers * W * 2 * dim;
        for (int j = 0; j < 112; j++) { t[112 + j] = x[j] - prev[j]; prev[j] = x[j]; }
        n = 224;
    }
    if (m->nscale & 2) {                             /* [вход, PLE − μ], затем [это, MLP(этого)] */
        const int K = (int)p[0], C = (int)p[1], m1 = (int)p[2], m2 = (int)p[3];
        p += 4;
        const float *lo = p, *iw = p + C * K, *mu = p + 2 * C * K;
        p += 3 * C * K;
        for (int c = 0; c < C; c++) {
            const float z = round_half(x[c]);
            for (int k = 0; k < K; k++) {
                float e = (z - lo[c * K + k]) * iw[c * K + k];
                e = e < 0.f ? 0.f : (e > 1.f ? 1.f : e);
                t[n++] = e - mu[c * K + k];
            }
        }
        if (m1) {
            p = lin(p, t, g, m1, n);
            for (int i = 0; i < m1; i++) g[i] = g[i] > 0.f ? g[i] : 0.f;
            const float *last = g;
            int width = m1;
            if (m2) {
                p = lin(p, g, zh, m2, m1);
                for (int i = 0; i < m2; i++) zh[i] = zh[i] > 0.f ? zh[i] : 0.f;
                last = zh; width = m2;
            }
            memcpy(t + n, last, sizeof(float) * width);
            n += width;
        }
    }
    p = lin(p, t, xs, d, n);
    float *s = m->s, *ring = m->s + rnn_state_size(m);
    for (int l = 0; l < m->layers; l++) {
        rmsnorm(xs, p, zh, d); p += d;
        p = rnn_layer(lstm, p, zh, d, h, s, zh, g, t);
        p = lin(p, s, t, d, h);
        s += lstm ? 2 * h : h;
        for (int i = 0; i < d; i++) xs[i] += t[i];
        if (W) {
            p = attention(p, xs, d, W, dim, ring, m->t, zh, t, g);
            ring += (long)W * 2 * dim;
        }
        rmsnorm(xs, p, zh, d); p += d;
        const int half = m->ffn / 2;
        p = lin(p, zh, g, m->ffn, d);
        memcpy(t, g + half, sizeof(float) * half);
        apply(t, half, 0);
        for (int i = 0; i < half; i++) t[i] = g[i] * g[half + i] * t[i];   /* value · silu(gate) */
        p = lin(p, t, zh, d, half);
        for (int i = 0; i < d; i++) xs[i] += zh[i];
    }
    head(p, xs, d, m->v, out, g);
}

/* Обычный стек RNN (src/models/recurrent.py): вход → L слоёв → голова по h последнего. */
static void step_plain(const Member *m, const float *x, float *out) {
    float zh[SCR / 2], g[SCR], t[SCR];
    const int h = m->h, lstm = m->type == 4;
    const float *p = m->w, *xin = x;
    int n = m->in;
    float *s = m->s;
    for (int l = 0; l < m->layers; l++) {
        p = rnn_layer(lstm, p, xin, n, h, s, zh, g, t);
        xin = s; n = h;
        s += lstm ? 2 * h : h;
    }
    head(p, xin, h, m->v, out, g);
}

static void step_mlp(const Member *m, const float *x, float *out) {
    float in[SCR], a[SCR], b[SCR];
    const int S = m->nscale, V = m->nvol, width = 112 * (1 + S + V);
    const float *p = m->w;
    const float *keep = p; p += S;
    const float *vkeep = p; p += V;
    const float *shift = p; p += width;
    const float *scale = p; p += width;
    float *ema = m->s, *vol = m->s + 112 * S;
    for (int j = 0; j < 112; j++) in[j] = x[j];
    for (int k = 0; k < S; k++)
        for (int j = 0; j < 112; j++) {              /* dev = (x − ema)·keep, ema' = x − dev */
            float dev = (x[j] - ema[k * 112 + j]) * keep[k];
            ema[k * 112 + j] = x[j] - dev;
            in[112 * (1 + k) + j] = dev;
        }
    for (int k = 0; k < V; k++)                      /* EMA |dev| первой шкалы: vol' = a − (a − vol)·keep */
        for (int j = 0; j < 112; j++) {
            const float a = fabsf(in[112 + j]);
            const float v = a - (a - vol[k * 112 + j]) * vkeep[k];
            vol[k * 112 + j] = v;
            in[112 * (1 + S + k) + j] = v;
        }
    for (int j = 0; j < width; j++) in[j] = (in[j] - shift[j]) * scale[j];
    p = lin(p, in, a, m->w1, width);
    for (int i = 0; i < m->w1; i++) a[i] = a[i] > 0.f ? a[i] : 0.f;
    p = lin(p, a, b, m->w2, m->w1);
    for (int i = 0; i < m->w2; i++) b[i] = b[i] > 0.f ? b[i] : 0.f;
    head(p, b, m->w2, m->v, out, a);
}

static void run(Member *m, const float *x, float *out) {
    QMODE = m->q;
    if (m->type == 3) step_mlp(m, x, out);
    else if (m->type >= 4) step_plain(m, x, out);
    else step_res(m, x, out);
    m->t++;
}

void cstep(const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f, o[2];
    for (int i = 0; i < NM; i++) {
        Member *m = &M[i];
        run(m, x, o);
        acc0 += m->blend * o[0];
        acc1 += m->blend * o[1];
    }
    out[0] = acc0;
    out[1] = acc1;
}

/* Один участник отдельно — для тестов эквивалентности. */
void cstep_member(int i, const float *x, float *out) {
    run(&M[i], x, out);
}
