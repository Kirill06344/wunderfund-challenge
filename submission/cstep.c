/* Шаг ансамбля на C: та же арифметика, что в шаговом ONNX-графе, одним вызовом на строку.

   Зачем: в ORT каждый узел графа стоит ~0.8 мкс накладных расходов независимо от арифметики,
   и тройка упирается в лимит времени узлами, а не FLOPs (docs/results/latency.md).

   Участники (раскладку весов пишет src/cexport.py, порядок чтения здесь — тот же):
     1 — residual LSTM, 2 — residual GRU (src/models/residual.py): вход → d, L блоков
         [x += proj(RNN(norm1 x)); x += down(value · silu(gate)), (value, gate) = up(norm2 x)] → голова;
     3 — MLP на [x, отклонения от EMA] (src/models/mlp.py): нормировка → Linear+ReLU × 2 → голова;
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
    const int rest = out - o0;                   /* хвост: блок шириной rest, вход за входом */
    if (rest) {
        const float *w = W + (long)o0 * in;
        float acc[BLK];
        for (int k = 0; k < rest; k++) acc[k] = b ? b[o0 + k] : 0.f;
        for (int i = 0; i < in; i++, w += rest) {
            const float xi = x[i];
            for (int k = 0; k < rest; k++) acc[k] += w[k] * xi;
        }
        memcpy(y + o0, acc, sizeof(float) * rest);
    }
}

typedef struct {
    int type, in, d, h, ffn, v, layers, w1, w2, nscale;
    const float *w;
    float *s;
    float blend;
} Member;

static Member M[MAXM];
static int NM;
static float *STATE;
static long NSTATE;

static int state_size(const Member *m) {
    if (m->type == 1 || m->type == 4) return m->layers * 2 * m->h;
    if (m->type == 2 || m->type == 5) return m->layers * m->h;
    return 112 * m->nscale;
}

/* plan: NM, затем по PLAN целых на участника: type in d h ffn v layers w1 w2 nscale w_off (в float), —. */
int cinit(const int *plan, const float *weights, const float *blend, float *state) {
    NM = plan[0];
    if (NM < 1 || NM > MAXM) return -1;
    long off = 0;
    for (int i = 0; i < NM; i++) {
        const int *p = plan + 1 + i * PLAN;
        Member *m = &M[i];
        m->type = p[0]; m->in = p[1]; m->d = p[2]; m->h = p[3]; m->ffn = p[4]; m->v = p[5];
        m->layers = p[6]; m->w1 = p[7]; m->w2 = p[8]; m->nscale = p[9];
        m->w = weights + p[10];
        m->s = state + off;
        m->blend = blend[i];
        off += state_size(m);
        if (m->d + m->h > SCR / 2 || m->in + m->h > SCR / 2 || m->h * 4 > SCR || m->ffn > SCR || m->w1 > SCR || m->v > SCR
            || 112 * (1 + m->nscale) > SCR)
            return -2;
    }
    STATE = state; NSTATE = off;
    return (int)off;
}

void creset(void) { memset(STATE, 0, sizeof(float) * NSTATE); }

static void rmsnorm(const float *x, const float *g, float *y, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.f / sqrtf(s / n + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = x[i] * r * g[i];
}

/* Голова: 2 × [W (v×d) упак., b (v)], затем values (v). */
static void head(const float *p, const float *z, int d, int v, float *out, float *scr) {
    const float *vals = p + 2 * (v * d + v);
    for (int k = 0; k < 2; k++) {
        gemv(p, p + v * d, z, scr, v, d);
        p += v * d + v;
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
        gemv(p, p + 4 * h * (n + h), zh, g, 4 * h, n + h);
        p += 4 * h * (n + h) + 4 * h;
        apply(g, 2 * h, 0);                          /* i, f */
        apply(g + 2 * h, h, 1);                      /* g */
        apply(g + 3 * h, h, 0);                      /* o */
        for (int i = 0; i < h; i++) cs[i] = g[h + i] * cs[i] + g[i] * g[2 * h + i];
        memcpy(t, cs, sizeof(float) * h);
        apply(t, h, 1);
        for (int i = 0; i < h; i++) hs[i] = g[3 * h + i] * t[i];
    } else {
        /* GRU: r, z — по сумме; n = tanh(Win x + bin + r ⊙ (Whn h + bhn)). */
        gemv(p, p + 3 * h * n, xin, g, 3 * h, n);
        p += 3 * h * n + 3 * h;
        gemv(p, p + 3 * h * h, hs, t, 3 * h, h);
        p += 3 * h * h + 3 * h;
        for (int i = 0; i < 2 * h; i++) g[i] += t[i];
        apply(g, 2 * h, 0);
        for (int i = 0; i < h; i++) g[2 * h + i] += g[i] * t[2 * h + i];
        apply(g + 2 * h, h, 1);
        for (int i = 0; i < h; i++) hs[i] = (1.f - g[h + i]) * g[2 * h + i] + g[h + i] * hs[i];
    }
    return p;
}

static void step_res(const Member *m, const float *x, float *out) {
    float xs[SCR / 4], zh[SCR / 2], g[SCR], t[SCR];
    const int d = m->d, h = m->h, lstm = m->type == 1;
    const float *p = m->w;
    gemv(p, p + d * m->in, x, xs, d, m->in);
    p += d * m->in + d;
    float *s = m->s;
    for (int l = 0; l < m->layers; l++) {
        rmsnorm(xs, p, zh, d); p += d;
        p = rnn_layer(lstm, p, zh, d, h, s, zh, g, t);
        gemv(p, p + d * h, s, t, d, h);
        p += d * h + d;
        s += lstm ? 2 * h : h;
        for (int i = 0; i < d; i++) xs[i] += t[i];
        rmsnorm(xs, p, zh, d); p += d;
        const int half = m->ffn / 2;
        gemv(p, p + m->ffn * d, zh, g, m->ffn, d);
        p += m->ffn * d + m->ffn;
        memcpy(t, g + half, sizeof(float) * half);
        apply(t, half, 0);
        for (int i = 0; i < half; i++) t[i] = g[i] * g[half + i] * t[i];   /* value · silu(gate) */
        gemv(p, p + d * half, t, zh, d, half);
        p += d * half + d;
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
    const int S = m->nscale, width = 112 * (1 + S);
    const float *p = m->w;
    const float *keep = p; p += S;
    const float *shift = p; p += width;
    const float *scale = p; p += width;
    float *ema = m->s;
    for (int j = 0; j < 112; j++) in[j] = x[j];
    for (int k = 0; k < S; k++)
        for (int j = 0; j < 112; j++) {              /* dev = (x − ema)·keep, ema' = x − dev */
            float dev = (x[j] - ema[k * 112 + j]) * keep[k];
            ema[k * 112 + j] = x[j] - dev;
            in[112 * (1 + k) + j] = dev;
        }
    for (int j = 0; j < width; j++) in[j] = (in[j] - shift[j]) * scale[j];
    gemv(p, p + m->w1 * width, in, a, m->w1, width);
    p += m->w1 * width + m->w1;
    for (int i = 0; i < m->w1; i++) a[i] = a[i] > 0.f ? a[i] : 0.f;
    gemv(p, p + m->w2 * m->w1, a, b, m->w2, m->w1);
    p += m->w2 * m->w1 + m->w2;
    for (int i = 0; i < m->w2; i++) b[i] = b[i] > 0.f ? b[i] : 0.f;
    head(p, b, m->w2, m->v, out, a);
}

static void run(const Member *m, const float *x, float *out) {
    if (m->type == 3) step_mlp(m, x, out);
    else if (m->type >= 4) step_plain(m, x, out);
    else step_res(m, x, out);
}

void cstep(const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f, o[2];
    for (int i = 0; i < NM; i++) {
        const Member *m = &M[i];
        run(m, x, o);
        acc0 += m->blend * o[0];
        acc1 += m->blend * o[1];
    }
    out[0] = acc0;
    out[1] = acc1;
}

/* Один участник отдельно — для тестов эквивалентности. */
void cstep_member(int i, const float *x, float *out) {
    const Member *m = &M[i];
    run(m, x, out);
}
