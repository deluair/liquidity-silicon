/* Matched Scalar-C baseline (2D L1D-blocked 128x25x5 schedule matching NEON-C & ARM64+NEON;
 * compiled with -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off). */

#include "liquidity_common.h"

#define BANK_BLK 128ULL
#define Q_BLK    25ULL

static inline double fmax_d(double a, double b) { return a > b ? a : b; }
static inline double fmin_d(double a, double b) { return a < b ? a : b; }

static int compute_scalar(
    const InputView *iv,
    OutputView *ov,
    uint64_t *kernel_ticks,
    uint64_t *mode2_ticks
) {
    uint64_t t0 = read_cntvct();

    const uint64_t m = iv->m;
    const uint64_t n = iv->n;
    const uint64_t p = iv->p;
    const uint64_t q = iv->q;
    const uint64_t s = p * q;

    /* Mode 1: Exact BCBS LCR30 Waterfall & NSF30 Engine */
    for (uint64_t i = 0; i < m; i++) {
        double l1 = iv->l1_unw[i];
        double l2a = L2A_KEEP * iv->l2a_unw[i];
        double l2b = iv->l2b_keep[i] * iv->l2b_unw[i];

        double lim15_a = CAP_15_85 * (l1 + l2a);
        double lim15_b = CAP_15_60 * l1;
        double adj15 = fmax_d(0.0, fmax_d(l2b - lim15_a, l2b - lim15_b));

        double l2_after15 = (l2a + l2b) - adj15;
        double adj40 = fmax_d(0.0, l2_after15 - CAP_40_60 * l1);

        double hqla = (l1 + l2a + l2b) - adj15 - adj40;

        double outflows = iv->outflows_w[i];
        double inflows_cap = fmin_d(iv->inflows_w[i], INFLOW_CAP_RATIO * outflows);
        double nco = (outflows - inflows_cap) + iv->maturity_addon[i];
        if (nco <= 0.0) return EXIT_ZERO_DENOM;

        double lcr = hqla / nco;

        double asf = iv->asf_100[i]
                   + ASF_W_95 * iv->asf_95[i]
                   + ASF_W_90 * iv->asf_90[i]
                   + ASF_W_50 * iv->asf_50[i]
                   + iv->asf_other_w[i]
                   - iv->asf_sub_excl[i];
        double rsf = iv->rsf_hqla_w[i]
                   + RSF_W_50 * iv->rsf_50[i]
                   + RSF_W_65 * iv->rsf_65[i]
                   + RSF_W_85 * iv->rsf_85[i]
                   + iv->rsf_100_other_w[i];
        if (rsf <= 0.0) return EXIT_ZERO_DENOM;

        double nsfr = asf / rsf;

        ov->l2a_post[i]       = l2a;
        ov->l2b_post[i]       = l2b;
        ov->adj_15[i]         = adj15;
        ov->adj_40[i]         = adj40;
        ov->hqla_final[i]     = hqla;
        ov->inflows_capped[i] = inflows_cap;
        ov->nco[i]            = nco;
        ov->lcr[i]            = lcr;
        ov->asf[i]            = asf;
        ov->rsf[i]            = rsf;
        ov->nsfr[i]           = nsfr;
    }

    /* Mode 2: System-Wide US Commercial Bank Uninsured Deposit Run-Off Reverse Stress Proxy */
    uint64_t t_m2 = read_cntvct();

    const double * restrict bank_asset   = iv->bank_asset;
    const double * restrict bank_cash    = iv->bank_cash;
    const double * restrict bank_sec_mv  = iv->bank_sec_mv;
    const double * restrict bank_unins   = iv->bank_unins;
    const double * restrict runoff_grid  = iv->runoff_grid;
    const double * restrict haircut_grid = iv->haircut_grid;

    double * restrict out_rstar  = ov->r_star;
    double * restrict out_lacr   = ov->lacr;
    double * restrict out_surv   = ov->surviving_count;
    double * restrict out_fail   = ov->failing_count;
    double * restrict out_sf     = ov->agg_shortfall_usd_b;
    double * restrict out_fshare = ov->failing_asset_share;

    double total_assets = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double a = bank_asset[i];
        double buf0 = bank_cash[i] + bank_sec_mv[i];
        double u = bank_unins[i];
        total_assets += a;
        if (u > 0.0) {
            double cov = buf0 / u;
            out_rstar[i] = cov < 1.0 ? cov : 1.0;
            out_lacr[i]  = cov < LACR_CAP ? cov : LACR_CAP;
        } else {
            out_rstar[i] = 1.0;
            out_lacr[i]  = LACR_CAP;
        }
    }
    if (is_nonfinite_f64(total_assets)) return EXIT_NONFINITE;
    if (total_assets <= 0.0) return EXIT_ZERO_DENOM;
    double inv_total_assets = 1.0 / total_assets;

    for (uint64_t idx = 0; idx < s; idx++) {
        out_fail[idx]   = 0.0;
        out_sf[idx]     = 0.0;
        out_fshare[idx] = 0.0;
    }

    /* Matched 2D L1D-blocked (128-bank x 25-haircut x 5-runoff) scalar sweep */
    _Alignas(64) double vb_blk[Q_BLK][BANK_BLK];
    _Alignas(64) double need_blk[5][BANK_BLK];

    for (uint64_t jb = 0; jb < n; jb += BANK_BLK) {
        uint64_t b_cnt = n - jb;
        if (b_cnt > BANK_BLK) b_cnt = BANK_BLK;

        const double * restrict p_c = bank_cash + jb;
        const double * restrict p_s = bank_sec_mv + jb;
        const double * restrict p_u = bank_unins + jb;
        const double * restrict p_a = bank_asset + jb;

        for (uint64_t q0 = 0; q0 < q; q0 += Q_BLK) {
            uint64_t q_cnt = q - q0;
            if (q_cnt > Q_BLK) q_cnt = Q_BLK;

            for (uint64_t ql = 0; ql < q_cnt; ql++) {
                double omh = 1.0 - haircut_grid[q0 + ql];
                double * restrict dst = vb_blk[ql];
                for (uint64_t j = 0; j < b_cnt; j++) {
                    dst[j] = p_c[j] + omh * p_s[j];
                }
            }

            uint64_t ip = 0;
            for (; ip + 5 <= p; ip += 5) {
                double r0 = runoff_grid[ip + 0];
                double r1 = runoff_grid[ip + 1];
                double r2 = runoff_grid[ip + 2];
                double r3 = runoff_grid[ip + 3];
                double r4 = runoff_grid[ip + 4];
                double * restrict n0 = need_blk[0];
                double * restrict n1 = need_blk[1];
                double * restrict n2 = need_blk[2];
                double * restrict n3 = need_blk[3];
                double * restrict n4 = need_blk[4];

                for (uint64_t j = 0; j < b_cnt; j++) {
                    double u = p_u[j];
                    n0[j] = r0 * u;
                    n1[j] = r1 * u;
                    n2[j] = r2 * u;
                    n3[j] = r3 * u;
                    n4[j] = r4 * u;
                }

                for (uint64_t ql = 0; ql < q_cnt; ql++) {
                    const double * restrict p_vb = vb_blk[ql];
                    double sf0 = 0.0, sf1 = 0.0, sf2 = 0.0, sf3 = 0.0, sf4 = 0.0;
                    double fa0 = 0.0, fa1 = 0.0, fa2 = 0.0, fa3 = 0.0, fa4 = 0.0;
                    uint64_t fc0 = 0, fc1 = 0, fc2 = 0, fc3 = 0, fc4 = 0;

                    for (uint64_t j = 0; j < b_cnt; j++) {
                        double vb = p_vb[j];
                        double a  = p_a[j];

                        double d0 = n0[j] - vb;
                        int m0 = d0 > 0.0; fc0 += (uint64_t)m0; sf0 += m0 ? d0 : 0.0; fa0 += m0 ? a : 0.0;
                        double d1 = n1[j] - vb;
                        int m1 = d1 > 0.0; fc1 += (uint64_t)m1; sf1 += m1 ? d1 : 0.0; fa1 += m1 ? a : 0.0;
                        double d2 = n2[j] - vb;
                        int m2 = d2 > 0.0; fc2 += (uint64_t)m2; sf2 += m2 ? d2 : 0.0; fa2 += m2 ? a : 0.0;
                        double d3 = n3[j] - vb;
                        int m3 = d3 > 0.0; fc3 += (uint64_t)m3; sf3 += m3 ? d3 : 0.0; fa3 += m3 ? a : 0.0;
                        double d4 = n4[j] - vb;
                        int m4 = d4 > 0.0; fc4 += (uint64_t)m4; sf4 += m4 ? d4 : 0.0; fa4 += m4 ? a : 0.0;
                    }

                    uint64_t idx = ip * q + (q0 + ql);
                    out_fail[idx] += (double)fc0; out_sf[idx] += sf0; out_fshare[idx] += fa0; idx += q;
                    out_fail[idx] += (double)fc1; out_sf[idx] += sf1; out_fshare[idx] += fa1; idx += q;
                    out_fail[idx] += (double)fc2; out_sf[idx] += sf2; out_fshare[idx] += fa2; idx += q;
                    out_fail[idx] += (double)fc3; out_sf[idx] += sf3; out_fshare[idx] += fa3; idx += q;
                    out_fail[idx] += (double)fc4; out_sf[idx] += sf4; out_fshare[idx] += fa4;
                }
            }

            for (; ip < p; ip++) {
                double r0 = runoff_grid[ip];
                double * restrict n0 = need_blk[0];
                for (uint64_t j = 0; j < b_cnt; j++) {
                    n0[j] = r0 * p_u[j];
                }
                for (uint64_t ql = 0; ql < q_cnt; ql++) {
                    const double * restrict p_vb = vb_blk[ql];
                    double sf0 = 0.0, fa0 = 0.0;
                    uint64_t fc0 = 0;
                    for (uint64_t j = 0; j < b_cnt; j++) {
                        double d0 = n0[j] - p_vb[j];
                        if (d0 > 0.0) { fc0++; sf0 += d0; fa0 += p_a[j]; }
                    }
                    uint64_t idx = ip * q + (q0 + ql);
                    out_fail[idx]   += (double)fc0;
                    out_sf[idx]     += sf0;
                    out_fshare[idx] += fa0;
                }
            }
        }
    }

    for (uint64_t idx = 0; idx < s; idx++) {
        out_surv[idx]    = (double)n - out_fail[idx];
        out_sf[idx]     *= 0.001;
        out_fshare[idx] *= inv_total_assets;
    }

    uint64_t t1 = read_cntvct();
    *kernel_ticks = t1 - t0;
    *mode2_ticks  = t1 - t_m2;
    return 0;
}

int main(int argc, char **argv) {
    return run_engine_main(argc, argv, compute_scalar);
}
