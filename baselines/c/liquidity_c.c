/* Matched Scalar-C baseline (compiled with -O3 -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off). */

#include "liquidity_common.h"

static inline double fmax_d(double a, double b) { return a > b ? a : b; }
static inline double fmin_d(double a, double b) { return a < b ? a : b; }

static int compute_scalar(
    const InputView *iv,
    OutputView *ov,
    uint64_t *kernel_ticks,
    uint64_t *mode2_ticks
) {
    uint64_t t0 = read_cntvct();

    /* Mode 1: Exact BCBS LCR30 Waterfall & NSF30 Engine */
    for (uint64_t i = 0; i < iv->m; i++) {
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

    double total_assets = 0.0;
    for (uint64_t i = 0; i < iv->n; i++) {
        double a = iv->bank_asset[i];
        double buf0 = iv->bank_cash[i] + iv->bank_sec_mv[i];
        double u = iv->bank_unins[i];
        total_assets += a;
        if (u > 0.0) {
            double cov = buf0 / u;
            ov->r_star[i] = cov < 1.0 ? cov : 1.0;
            ov->lacr[i]   = cov < LACR_CAP ? cov : LACR_CAP;
        } else {
            ov->r_star[i] = 1.0;
            ov->lacr[i]   = LACR_CAP;
        }
    }
    if (total_assets <= 0.0) return EXIT_ZERO_DENOM;
    double inv_total_assets = 1.0 / total_assets;

    uint64_t idx = 0;
    for (uint64_t ip = 0; ip < iv->p; ip++) {
        double r_p = iv->runoff_grid[ip];
        for (uint64_t iq = 0; iq < iv->q; iq++) {
            double omh = 1.0 - iv->haircut_grid[iq];
            uint64_t fail_cnt = 0;
            double sf_sum = 0.0;
            double fail_assets = 0.0;

            for (uint64_t i = 0; i < iv->n; i++) {
                double need = r_p * iv->bank_unins[i];
                double buf = iv->bank_cash[i] + omh * iv->bank_sec_mv[i];
                double diff = need - buf;
                if (diff > 0.0) {
                    fail_cnt++;
                    sf_sum += diff;
                    fail_assets += iv->bank_asset[i];
                }
            }

            ov->surviving_count[idx]     = (double)(iv->n - fail_cnt);
            ov->failing_count[idx]       = (double)fail_cnt;
            ov->agg_shortfall_usd_b[idx] = sf_sum * 0.001;
            ov->failing_asset_share[idx] = fail_assets * inv_total_assets;
            idx++;
        }
    }

    uint64_t t1 = read_cntvct();
    *kernel_ticks = t1 - t0;
    *mode2_ticks  = t1 - t_m2;
    return 0;
}

int main(int argc, char **argv) {
    return run_engine_main(argc, argv, compute_scalar);
}
