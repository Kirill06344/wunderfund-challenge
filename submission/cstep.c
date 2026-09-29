/* Шаг ансамбля на C: та же арифметика, что в шаговом ONNX-графе, одним вызовом на строку.

   Зачем: в ORT каждый узел графа стоит ~0.8 мкс накладных расходов независимо от арифметики,
   и тройка упирается в лимит времени узлами, а не FLOPs (docs/results/latency.md). Здесь
   накладных расходов нет: R — ~12 мкс против ~29 в ORT int8.

   Участники (раскладку весов пишет src/cexport.py, порядок чтения здесь — тот же):
     1 — residual LSTM, 2 — residual GRU (src/models/residual.py): вход → d, L блоков
         [x += proj(RNN(norm1 x)); x += down(value · silu(gate)), (value, gate) = up(norm2 x)] → голова;
     3 — MLP на [x, отклонения от EMA] (src/models/mlp.py): нормировка → Linear+ReLU × 2 → голова.
   Голова — свёрнутая распределительная (FusedDistHead): по таргету softmax(W z + b)·values.

   Интерфейс для ctypes: cinit(план, веса, состояние) один раз, creset() на новой посл.,
   cstep(x, out) на строку; out[2] = Σ blend_i · прогноз_i. Порядок суммирования фиксирован —
   результат побитово повторяется при той же сборке.
*/
#include <math.h>
#include <string.h>

#define MAXM 16
#define PLAN 12   /* целых на участника в плане */
#define SCR 4096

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
    if (m->type == 1) return m->layers * 2 * m->h;
    if (m->type == 2) return m->layers * m->h;
    return 112 * m->nscale;
}

/* plan: NM, затем по PLAN целых на участника: type in d h ffn v layers w1 w2 nscale w_off (в float), —;
   blend — отдельный массив float. */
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
        if (m->d > SCR / 4 || m->h * 4 > SCR || m->ffn > SCR || m->w1 > SCR || 112 * (1 + m->nscale) > SCR)
            return -2;
    }
    STATE = state; NSTATE = off;
    return (int)off;
}

void creset(void) { memset(STATE, 0, sizeof(float) * NSTATE); }

static void linear(const float *W, const float *b, const float *x, float *y, int out, int in) {
    for (int o = 0; o < out; o++) {
        const float *r = W + (long)o * in;
        float s = b[o];
        for (int i = 0; i < in; i++) s += r[i] * x[i];
        y[o] = s;
    }
}

static void matvec_add(const float *W, const float *x, float *y, int out, int in) {
    for (int o = 0; o < out; o++) {
        const float *r = W + (long)o * in;
        float s = 0.f;
        for (int i = 0; i < in; i++) s += r[i] * x[i];
        y[o] += s;
    }
}

static void rmsnorm(const float *x, const float *g, float *y, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.f / sqrtf(s / n + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = x[i] * r * g[i];
}

static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* Голова: 2 × [W (v×d), b (v)], затем values (v). Возвращает указатель за концом. */
static const float *head(const float *p, const float *z, int d, int v, float *out, float *scr) {
    const float *vals = p + 2 * (v * d + v);
    for (int k = 0; k < 2; k++) {
        linear(p, p + v * d, z, scr, v, d);
        p += v * d + v;
        float m = scr[0];
        for (int i = 1; i < v; i++) if (scr[i] > m) m = scr[i];
        float num = 0.f, den = 0.f;
        for (int i = 0; i < v; i++) { float e = expf(scr[i] - m); num += e * vals[i]; den += e; }
        out[k] = num / den;
    }
    return vals + v;
}

static void step_res(const Member *m, const float *x, float *out) {
    float xs[SCR / 4], z[SCR / 4], g[SCR], t[SCR];
    const int d = m->d, h = m->h, G = m->type == 1 ? 4 : 3;
    const float *p = m->w;
    linear(p, p + d * m->in, x, xs, d, m->in);
    p += d * m->in + d;
    float *s = m->s;
    for (int l = 0; l < m->layers; l++) {
        rmsnorm(xs, p, z, d); p += d;
        const float *Wih = p; p += G * h * d;
        const float *Whh = p; p += G * h * h;
        const float *bih = p; p += G * h;
        const float *bhh = p; p += G * h;
        linear(Wih, bih, z, g, G * h, d);            /* g = Wih z + bih */
        if (m->type == 1) {
            float *hs = s, *cs = s + h;
            matvec_add(Whh, hs, g, G * h, h);
            for (int i = 0; i < G * h; i++) g[i] += bhh[i];
            for (int i = 0; i < h; i++) {            /* PyTorch: i, f, g, o */
                float ig = sigm(g[i]), fg = sigm(g[h + i]), gg = tanhf(g[2 * h + i]), og = sigm(g[3 * h + i]);
                cs[i] = fg * cs[i] + ig * gg;
                hs[i] = og * tanhf(cs[i]);
            }
            s += 2 * h;
        } else {
            float *hs = s;
            linear(Whh, bhh, hs, t, G * h, h);       /* t = Whh h + bhh */
            for (int i = 0; i < h; i++) {            /* PyTorch: r, z, n */
                float r = sigm(g[i] + t[i]), u = sigm(g[h + i] + t[h + i]);
                float n = tanhf(g[2 * h + i] + r * t[2 * h + i]);
                hs[i] = (1.f - u) * n + u * hs[i];
            }
            s += h;
        }
        linear(p, p + d * h, s - (m->type == 1 ? 2 * h : h), t, d, h);
        p += d * h + d;
        for (int i = 0; i < d; i++) xs[i] += t[i];
        rmsnorm(xs, p, z, d); p += d;
        const int half = m->ffn / 2;
        linear(p, p + m->ffn * d, z, g, m->ffn, d);
        p += m->ffn * d + m->ffn;
        for (int i = 0; i < half; i++) { float gt = g[half + i]; t[i] = g[i] * gt * sigm(gt); }
        linear(p, p + d * half, t, z, d, half);
        p += d * half + d;
        for (int i = 0; i < d; i++) xs[i] += z[i];
    }
    head(p, xs, d, m->v, out, g);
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
    linear(p, p + m->w1 * width, in, a, m->w1, width);
    p += m->w1 * width + m->w1;
    for (int i = 0; i < m->w1; i++) a[i] = a[i] > 0.f ? a[i] : 0.f;
    linear(p, p + m->w2 * m->w1, a, b, m->w2, m->w1);
    p += m->w2 * m->w1 + m->w2;
    for (int i = 0; i < m->w2; i++) b[i] = b[i] > 0.f ? b[i] : 0.f;
    head(p, b, m->w2, m->v, out, a);
}

void cstep(const float *x, float *out) {
    float acc0 = 0.f, acc1 = 0.f, o[2];
    for (int i = 0; i < NM; i++) {
        const Member *m = &M[i];
        if (m->type == 3) step_mlp(m, x, o); else step_res(m, x, o);
        acc0 += m->blend * o[0];
        acc1 += m->blend * o[1];
    }
    out[0] = acc0;
    out[1] = acc1;
}

/* Один участник отдельно — для тестов эквивалентности. */
void cstep_member(int i, const float *x, float *out) {
    const Member *m = &M[i];
    if (m->type == 3) step_mlp(m, x, out); else step_res(m, x, out);
}
