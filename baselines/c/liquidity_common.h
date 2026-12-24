#ifndef LIQUIDITY_COMMON_H
#define LIQUIDITY_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if !defined(__aarch64__)
#include <time.h>
#endif

#define INPUT_MAGIC  0x31306C695351494CULL /* "LIQSil01" */
#define OUTPUT_MAGIC 0x31306F695351494CULL /* "LIQSio01" */

#define EXIT_BAD_ARGS     10
#define EXIT_IO_ERROR     11
#define EXIT_ALIAS_ERROR  12
#define EXIT_BAD_HEADER   13
#define EXIT_NONFINITE    14
#define EXIT_DOMAIN_ERROR 15
#define EXIT_ZERO_DENOM   16

#define MAX_REG     65536ULL
#define MAX_BANKS   1000000ULL
#define MAX_GRID    1024ULL

#define EXP_MASK_U64 0x7FF0000000000000ULL

/* Exact BCBS LCR30 & NSF30 statutory constants */
static const double L2A_KEEP         = 0.85;
static const double CAP_15_85        = 15.0 / 85.0;
static const double CAP_15_60        = 0.25;          /* 15/60 exact */
static const double CAP_40_60        = 40.0 / 60.0;   /* 2/3 */
static const double INFLOW_CAP_RATIO = 0.75;

static const double ASF_W_95 = 0.95;
static const double ASF_W_90 = 0.90;
static const double ASF_W_50 = 0.50;
static const double RSF_W_50 = 0.50;
static const double RSF_W_65 = 0.65;
static const double RSF_W_85 = 0.85;
static const double LACR_CAP = 100.0;

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(v) : : "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int is_nonfinite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & EXP_MASK_U64) == EXP_MASK_U64;
}

typedef struct {
    uint64_t m;
    uint64_t n;
    uint64_t p;
    uint64_t q;
    const double *l1_unw;
    const double *l2a_unw;
    const double *l2b_unw;
    const double *l2b_keep;
    const double *outflows_w;
    const double *inflows_w;
    const double *maturity_addon;
    const double *asf_100;
    const double *asf_95;
    const double *asf_90;
    const double *asf_50;
    const double *asf_other_w;
    const double *asf_sub_excl;
    const double *rsf_hqla_w;
    const double *rsf_50;
    const double *rsf_65;
    const double *rsf_85;
    const double *rsf_100_other_w;
    const double *runoff_grid;
    const double *haircut_grid;
    const double *bank_asset;
    const double *bank_cash;
    const double *bank_sec_mv;
    const double *bank_unins;
} InputView;

typedef struct {
    double *l2a_post;
    double *l2b_post;
    double *adj_15;
    double *adj_40;
    double *hqla_final;
    double *inflows_capped;
    double *nco;
    double *lcr;
    double *asf;
    double *rsf;
    double *nsfr;
    double *r_star;
    double *lacr;
    double *surviving_count;
    double *failing_count;
    double *agg_shortfall_usd_b;
    double *failing_asset_share;
} OutputView;

static int parse_and_validate_input(const uint8_t *buf, size_t file_size, InputView *iv) {
    if (file_size < 64) return EXIT_BAD_HEADER;
    uint64_t hdr[8];
    memcpy(hdr, buf, 64);

    if (hdr[0] != INPUT_MAGIC) return EXIT_BAD_HEADER;
    uint64_t m = hdr[1];
    uint64_t n = hdr[2];
    uint64_t p = hdr[3];
    uint64_t q = hdr[4];
    uint64_t expected_bytes = hdr[6];

    if (m == 0 || m > MAX_REG) return EXIT_BAD_HEADER;
    if (n == 0 || n > MAX_BANKS) return EXIT_BAD_HEADER;
    if (p == 0 || p > MAX_GRID) return EXIT_BAD_HEADER;
    if (q == 0 || q > MAX_GRID) return EXIT_BAD_HEADER;

    /* Overflow-safe expected byte size check */
    uint64_t total_f64 = 18ULL * m + p + q + 4ULL * n;
    if (total_f64 > (UINT64_MAX - 64ULL) / 8ULL) return EXIT_BAD_HEADER;
    uint64_t computed_bytes = 64ULL + total_f64 * 8ULL;
    if (computed_bytes != expected_bytes || computed_bytes != (uint64_t)file_size) {
        return EXIT_BAD_HEADER;
    }

    const double *base = (const double *)(buf + 64);
    /* Strict finiteness (NaN & +/-Inf) + non-negativity scan across all payload floats */
    for (uint64_t i = 0; i < total_f64; i++) {
        if (is_nonfinite_f64(base[i])) return EXIT_NONFINITE;
        if (base[i] < 0.0) return EXIT_DOMAIN_ERROR;
    }

    iv->m = m;
    iv->n = n;
    iv->p = p;
    iv->q = q;
    const double *ptr = base;
    iv->l1_unw          = ptr; ptr += m;
    iv->l2a_unw         = ptr; ptr += m;
    iv->l2b_unw         = ptr; ptr += m;
    iv->l2b_keep        = ptr; ptr += m;
    iv->outflows_w      = ptr; ptr += m;
    iv->inflows_w       = ptr; ptr += m;
    iv->maturity_addon  = ptr; ptr += m;
    iv->asf_100         = ptr; ptr += m;
    iv->asf_95          = ptr; ptr += m;
    iv->asf_90          = ptr; ptr += m;
    iv->asf_50          = ptr; ptr += m;
    iv->asf_other_w     = ptr; ptr += m;
    iv->asf_sub_excl    = ptr; ptr += m;
    iv->rsf_hqla_w      = ptr; ptr += m;
    iv->rsf_50          = ptr; ptr += m;
    iv->rsf_65          = ptr; ptr += m;
    iv->rsf_85          = ptr; ptr += m;
    iv->rsf_100_other_w = ptr; ptr += m;
    iv->runoff_grid     = ptr; ptr += p;
    iv->haircut_grid    = ptr; ptr += q;
    iv->bank_asset      = ptr; ptr += n;
    iv->bank_cash       = ptr; ptr += n;
    iv->bank_sec_mv     = ptr; ptr += n;
    iv->bank_unins      = ptr; ptr += n;

    /* Domain bounds on factors & shock grids: must lie in [0.0, 1.0] */
    for (uint64_t i = 0; i < m; i++) {
        if (iv->l2b_keep[i] > 1.0) return EXIT_DOMAIN_ERROR;
    }
    for (uint64_t i = 0; i < p; i++) {
        if (iv->runoff_grid[i] > 1.0) return EXIT_DOMAIN_ERROR;
    }
    for (uint64_t i = 0; i < q; i++) {
        if (iv->haircut_grid[i] > 1.0) return EXIT_DOMAIN_ERROR;
    }

    return 0;
}

static void bind_output_view(uint8_t *out_buf, uint64_t m, uint64_t n, uint64_t s, OutputView *ov) {
    double *ptr = (double *)(out_buf + 64);
    ov->l2a_post            = ptr; ptr += m;
    ov->l2b_post            = ptr; ptr += m;
    ov->adj_15              = ptr; ptr += m;
    ov->adj_40              = ptr; ptr += m;
    ov->hqla_final          = ptr; ptr += m;
    ov->inflows_capped      = ptr; ptr += m;
    ov->nco                 = ptr; ptr += m;
    ov->lcr                 = ptr; ptr += m;
    ov->asf                 = ptr; ptr += m;
    ov->rsf                 = ptr; ptr += m;
    ov->nsfr                = ptr; ptr += m;
    ov->r_star              = ptr; ptr += n;
    ov->lacr                = ptr; ptr += n;
    ov->surviving_count     = ptr; ptr += s;
    ov->failing_count       = ptr; ptr += s;
    ov->agg_shortfall_usd_b = ptr; ptr += s;
    ov->failing_asset_share = ptr; ptr += s;
}

static int run_engine_main(
    int argc,
    char **argv,
    int (*compute_fn)(const InputView *iv, OutputView *ov, uint64_t *kernel_ticks, uint64_t *mode2_ticks)
) {
    if (argc != 3) return EXIT_BAD_ARGS;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd_in = open(in_path, O_RDONLY);
    if (fd_in < 0) return EXIT_IO_ERROR;

    struct stat st_in;
    if (fstat(fd_in, &st_in) != 0) {
        close(fd_in);
        return EXIT_IO_ERROR;
    }
    if (st_in.st_size < 64) {
        close(fd_in);
        return EXIT_BAD_HEADER;
    }

    /* Fast-fail aliasing check before compute (fail closed on non-ENOENT stat errors).
     * Keep fd_in open until fd_out is opened without O_TRUNC and verified via fstat(). */
    struct stat st_out_pre;
    if (stat(out_path, &st_out_pre) == 0) {
        if (st_in.st_dev == st_out_pre.st_dev && st_in.st_ino == st_out_pre.st_ino) {
            close(fd_in);
            return EXIT_ALIAS_ERROR;
        }
    } else if (errno != ENOENT) {
        close(fd_in);
        return EXIT_IO_ERROR;
    }

    size_t in_size = (size_t)st_in.st_size;
    void *in_map = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    if (in_map == MAP_FAILED) {
        close(fd_in);
        return EXIT_IO_ERROR;
    }

    InputView iv;
    int rc = parse_and_validate_input((const uint8_t *)in_map, in_size, &iv);
    if (rc != 0) {
        munmap(in_map, in_size);
        close(fd_in);
        return rc;
    }

    uint64_t s = iv.p * iv.q;
    uint64_t out_f64 = 11ULL * iv.m + 2ULL * iv.n + 4ULL * s;
    size_t out_size = 64ULL + (size_t)(out_f64 * 8ULL);
    uint8_t *out_buf = (uint8_t *)malloc(out_size);
    if (!out_buf) {
        munmap(in_map, in_size);
        close(fd_in);
        return EXIT_IO_ERROR;
    }

    OutputView ov;
    bind_output_view(out_buf, iv.m, iv.n, s, &ov);

    uint64_t kernel_ticks = 0;
    uint64_t mode2_ticks = 0;
    rc = compute_fn(&iv, &ov, &kernel_ticks, &mode2_ticks);
    munmap(in_map, in_size);
    if (rc != 0) {
        free(out_buf);
        close(fd_in);
        return rc;
    }

    /* Post-compute finiteness guard across every output float (catches arithmetic overflow to +/-Inf or NaN) */
    const double *out_vals = (const double *)(out_buf + 64);
    for (uint64_t i = 0; i < out_f64; i++) {
        if (is_nonfinite_f64(out_vals[i])) {
            free(out_buf);
            close(fd_in);
            return EXIT_NONFINITE;
        }
    }

    uint64_t out_hdr[8] = {
        OUTPUT_MAGIC,
        iv.m,
        iv.n,
        iv.p,
        iv.q,
        read_cntfrq(),
        kernel_ticks,
        mode2_ticks
    };
    memcpy(out_buf, out_hdr, 64);

    /* TOCTOU-safe output open: open WITHOUT O_TRUNC, fstat(fd_out), compare (st_dev, st_ino)
     * against live open fd_in, and only then ftruncate(fd_out, 0). */
    int fd_out = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (fd_out < 0) {
        free(out_buf);
        close(fd_in);
        return EXIT_IO_ERROR;
    }

    struct stat st_out;
    if (fstat(fd_out, &st_out) != 0) {
        close(fd_out);
        free(out_buf);
        close(fd_in);
        return EXIT_IO_ERROR;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(fd_out);
        free(out_buf);
        close(fd_in);
        return EXIT_ALIAS_ERROR;
    }
    if (ftruncate(fd_out, 0) != 0) {
        close(fd_out);
        free(out_buf);
        close(fd_in);
        return EXIT_IO_ERROR;
    }

    size_t written = 0;
    while (written < out_size) {
        ssize_t nwr = write(fd_out, out_buf + written, out_size - written);
        if (nwr <= 0) {
            close(fd_out);
            free(out_buf);
            close(fd_in);
            return EXIT_IO_ERROR;
        }
        written += (size_t)nwr;
    }
    close(fd_out);
    close(fd_in);
    free(out_buf);
    return 0;
}

#endif /* LIQUIDITY_COMMON_H */
