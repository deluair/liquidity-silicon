/* Matched NEON-C SIMD baseline (explicit ARM64 float64x2_t intrinsics, -O3 -mcpu=native -ffp-contract=off). */

#include "liquidity_common.h"

#if !defined(__aarch64__)
#error "liquidity_c_simd.c requires AArch64 NEON"
#endif

#include <arm_neon.h>

static int compute_neon(
    const InputView *iv,
    OutputView *ov,
    uint64_t *kernel_ticks,
    uint64_t *mode2_ticks
) {
    uint64_t t0 = read_cntvct();

    const float64x2_t v_zero    = vdupq_n_f64(0.0);
    const float64x2_t v_one     = vdupq_n_f64(1.0);
    const float64x2_t v_l2a_k   = vdupq_n_f64(L2A_KEEP);
    const float64x2_t v_c15_85  = vdupq_n_f64(CAP_15_85);
    const float64x2_t v_c15_60  = vdupq_n_f64(CAP_15_60);
    const float64x2_t v_c40_60  = vdupq_n_f64(CAP_40_60);
    const float64x2_t v_in_cap  = vdupq_n_f64(INFLOW_CAP_RATIO);
    const float64x2_t v_asf95   = vdupq_n_f64(ASF_W_95);
    const float64x2_t v_asf90   = vdupq_n_f64(ASF_W_90);
    const float64x2_t v_asf50   = vdupq_n_f64(ASF_W_50);
    const float64x2_t v_rsf50   = vdupq_n_f64(RSF_W_50);
    const float64x2_t v_rsf65   = vdupq_n_f64(RSF_W_65);
    const float64x2_t v_rsf85   = vdupq_n_f64(RSF_W_85);
    const float64x2_t v_lacr_c  = vdupq_n_f64(LACR_CAP);

    /* Mode 1: Vectorized NEON .2d BCBS LCR30 Waterfall & NSF30 Engine */
    uint64_t i = 0;
    for (; i + 2 <= iv->m; i += 2) {
        float64x2_t l1  = vld1q_f64(iv->l1_unw + i);
        float64x2_t l2a = vmulq_f64(v_l2a_k, vld1q_f64(iv->l2a_unw + i));
        float64x2_t l2b = vmulq_f64(vld1q_f64(iv->l2b_keep + i), vld1q_f64(iv->l2b_unw + i));

        float64x2_t lim15_a = vmulq_f64(v_c15_85, vaddq_f64(l1, l2a));
        float64x2_t lim15_b = vmulq_f64(v_c15_60, l1);
        float64x2_t adj15   = vmaxq_f64(v_zero, vmaxq_f64(vsubq_f64(l2b, lim15_a), vsubq_f64(l2b, lim15_b)));

        float64x2_t l2_aft  = vsubq_f64(vaddq_f64(l2a, l2b), adj15);
        float64x2_t adj40   = vmaxq_f64(v_zero, vsubq_f64(l2_aft, vmulq_f64(v_c40_60, l1)));
        float64x2_t hqla    = vsubq_f64(vsubq_f64(vaddq_f64(vaddq_f64(l1, l2a), l2b), adj15), adj40);

        float64x2_t outw    = vld1q_f64(iv->outflows_w + i);
        float64x2_t in_cap  = vminq_f64(vld1q_f64(iv->inflows_w + i), vmulq_f64(v_in_cap, outw));
        float64x2_t nco     = vaddq_f64(vsubq_f64(outw, in_cap), vld1q_f64(iv->maturity_addon + i));
        if (vgetq_lane_f64(nco, 0) <= 0.0 || vgetq_lane_f64(nco, 1) <= 0.0) return EXIT_ZERO_DENOM;
        float64x2_t lcr     = vdivq_f64(hqla, nco);

        float64x2_t asf = vaddq_f64(vld1q_f64(iv->asf_100 + i), vmulq_f64(v_asf95, vld1q_f64(iv->asf_95 + i)));
        asf = vaddq_f64(asf, vmulq_f64(v_asf90, vld1q_f64(iv->asf_90 + i)));
        asf = vaddq_f64(asf, vmulq_f64(v_asf50, vld1q_f64(iv->asf_50 + i)));
        asf = vsubq_f64(vaddq_f64(asf, vld1q_f64(iv->asf_other_w + i)), vld1q_f64(iv->asf_sub_excl + i));

        float64x2_t rsf = vaddq_f64(vld1q_f64(iv->rsf_hqla_w + i), vmulq_f64(v_rsf50, vld1q_f64(iv->rsf_50 + i)));
        rsf = vaddq_f64(rsf, vmulq_f64(v_rsf65, vld1q_f64(iv->rsf_65 + i)));
        rsf = vaddq_f64(rsf, vmulq_f64(v_rsf85, vld1q_f64(iv->rsf_85 + i)));
        rsf = vaddq_f64(rsf, vld1q_f64(iv->rsf_100_other_w + i));
        if (vgetq_lane_f64(rsf, 0) <= 0.0 || vgetq_lane_f64(rsf, 1) <= 0.0) return EXIT_ZERO_DENOM;
        float64x2_t nsfr = vdivq_f64(asf, rsf);

        vst1q_f64(ov->l2a_post + i, l2a);
        vst1q_f64(ov->l2b_post + i, l2b);
        vst1q_f64(ov->adj_15 + i, adj15);
        vst1q_f64(ov->adj_40 + i, adj40);
        vst1q_f64(ov->hqla_final + i, hqla);
        vst1q_f64(ov->inflows_capped + i, in_cap);
        vst1q_f64(ov->nco + i, nco);
        vst1q_f64(ov->lcr + i, lcr);
        vst1q_f64(ov->asf + i, asf);
        vst1q_f64(ov->rsf + i, rsf);
        vst1q_f64(ov->nsfr + i, nsfr);
    }
    for (; i < iv->m; i++) {
        double l1 = iv->l1_unw[i];
        double l2a = L2A_KEEP * iv->l2a_unw[i];
        double l2b = iv->l2b_keep[i] * iv->l2b_unw[i];
        double lim15_a = CAP_15_85 * (l1 + l2a);
        double lim15_b = CAP_15_60 * l1;
        double d1 = l2b - lim15_a, d2 = l2b - lim15_b;
        double adj15 = d1 > d2 ? d1 : d2;
        if (adj15 < 0.0) adj15 = 0.0;
        double adj40 = ((l2a + l2b) - adj15) - CAP_40_60 * l1;
        if (adj40 < 0.0) adj40 = 0.0;
        double hqla = (l1 + l2a + l2b) - adj15 - adj40;
        double outw = iv->outflows_w[i];
        double cap75 = INFLOW_CAP_RATIO * outw;
        double in_cap = iv->inflows_w[i] < cap75 ? iv->inflows_w[i] : cap75;
        double nco = (outw - in_cap) + iv->maturity_addon[i];
        if (nco <= 0.0) return EXIT_ZERO_DENOM;
        double asf = iv->asf_100[i] + ASF_W_95 * iv->asf_95[i] + ASF_W_90 * iv->asf_90[i]
                   + ASF_W_50 * iv->asf_50[i] + iv->asf_other_w[i] - iv->asf_sub_excl[i];
        double rsf = iv->rsf_hqla_w[i] + RSF_W_50 * iv->rsf_50[i] + RSF_W_65 * iv->rsf_65[i]
                   + RSF_W_85 * iv->rsf_85[i] + iv->rsf_100_other_w[i];
        if (rsf <= 0.0) return EXIT_ZERO_DENOM;
        ov->l2a_post[i] = l2a; ov->l2b_post[i] = l2b; ov->adj_15[i] = adj15; ov->adj_40[i] = adj40;
        ov->hqla_final[i] = hqla; ov->inflows_capped[i] = in_cap; ov->nco[i] = nco; ov->lcr[i] = hqla / nco;
        ov->asf[i] = asf; ov->rsf[i] = rsf; ov->nsfr[i] = asf / rsf;
    }

    /* Mode 2: Vectorized NEON .2d Bank-Sector Reverse Stress Proxy */
    uint64_t t_m2 = read_cntvct();

    float64x2_t v_tot_a = v_zero;
    uint64_t b = 0;
    for (; b + 2 <= iv->n; b += 2) {
        float64x2_t va = vld1q_f64(iv->bank_asset + b);
        float64x2_t vc = vld1q_f64(iv->bank_cash + b);
        float64x2_t vs = vld1q_f64(iv->bank_sec_mv + b);
        float64x2_t vu = vld1q_f64(iv->bank_unins + b);
        v_tot_a = vaddq_f64(v_tot_a, va);

        uint64x2_t pos_u = vcgtq_f64(vu, v_zero);
        float64x2_t safe_u = vbslq_f64(pos_u, vu, v_one);
        float64x2_t cov = vdivq_f64(vaddq_f64(vc, vs), safe_u);
        float64x2_t rstar = vbslq_f64(pos_u, vminq_f64(v_one, cov), v_one);
        float64x2_t lacr  = vbslq_f64(pos_u, vminq_f64(v_lacr_c, cov), v_lacr_c);
        vst1q_f64(ov->r_star + b, rstar);
        vst1q_f64(ov->lacr + b, lacr);
    }
    double total_assets = vgetq_lane_f64(v_tot_a, 0) + vgetq_lane_f64(v_tot_a, 1);
    for (; b < iv->n; b++) {
        total_assets += iv->bank_asset[b];
        double buf0 = iv->bank_cash[b] + iv->bank_sec_mv[b];
        double u = iv->bank_unins[b];
        if (u > 0.0) {
            double cov = buf0 / u;
            ov->r_star[b] = cov < 1.0 ? cov : 1.0;
            ov->lacr[b]   = cov < LACR_CAP ? cov : LACR_CAP;
        } else {
            ov->r_star[b] = 1.0;
            ov->lacr[b]   = LACR_CAP;
        }
    }
    if (is_nonfinite_f64(total_assets)) return EXIT_NONFINITE;
    if (total_assets <= 0.0) return EXIT_ZERO_DENOM;
    double inv_total_assets = 1.0 / total_assets;

    /* 4-runoff register-tiled NEON sweep: loads (u, c, s, a) and computes buf = c + (1-h)*s once per 4 runoffs */
    for (uint64_t iq = 0; iq < iv->q; iq++) {
        double omh = 1.0 - iv->haircut_grid[iq];
        float64x2_t v_omh = vdupq_n_f64(omh);

        uint64_t ip = 0;
        for (; ip + 4 <= iv->p; ip += 4) {
            double r0 = iv->runoff_grid[ip + 0];
            double r1 = iv->runoff_grid[ip + 1];
            double r2 = iv->runoff_grid[ip + 2];
            double r3 = iv->runoff_grid[ip + 3];
            float64x2_t vr0 = vdupq_n_f64(r0);
            float64x2_t vr1 = vdupq_n_f64(r1);
            float64x2_t vr2 = vdupq_n_f64(r2);
            float64x2_t vr3 = vdupq_n_f64(r3);

            float64x2_t vsf0 = v_zero, vsf1 = v_zero, vsf2 = v_zero, vsf3 = v_zero;
            float64x2_t vfa0 = v_zero, vfa1 = v_zero, vfa2 = v_zero, vfa3 = v_zero;
            uint64x2_t  vfc0 = vdupq_n_u64(0), vfc1 = vdupq_n_u64(0);
            uint64x2_t  vfc2 = vdupq_n_u64(0), vfc3 = vdupq_n_u64(0);

            uint64_t j = 0;
            for (; j + 2 <= iv->n; j += 2) {
                float64x2_t vu = vld1q_f64(iv->bank_unins + j);
                float64x2_t vc = vld1q_f64(iv->bank_cash + j);
                float64x2_t vs = vld1q_f64(iv->bank_sec_mv + j);
                float64x2_t va = vld1q_f64(iv->bank_asset + j);
                float64x2_t vb = vaddq_f64(vc, vmulq_f64(v_omh, vs));
                uint64x2_t  va_u = vreinterpretq_u64_f64(va);

                float64x2_t d0 = vsubq_f64(vmulq_f64(vr0, vu), vb);
                uint64x2_t  m0 = vcgtq_f64(d0, v_zero);
                vsf0 = vaddq_f64(vsf0, vmaxq_f64(d0, v_zero));
                vfc0 = vsubq_u64(vfc0, m0);
                vfa0 = vaddq_f64(vfa0, vreinterpretq_f64_u64(vandq_u64(va_u, m0)));

                float64x2_t d1 = vsubq_f64(vmulq_f64(vr1, vu), vb);
                uint64x2_t  m1 = vcgtq_f64(d1, v_zero);
                vsf1 = vaddq_f64(vsf1, vmaxq_f64(d1, v_zero));
                vfc1 = vsubq_u64(vfc1, m1);
                vfa1 = vaddq_f64(vfa1, vreinterpretq_f64_u64(vandq_u64(va_u, m1)));

                float64x2_t d2 = vsubq_f64(vmulq_f64(vr2, vu), vb);
                uint64x2_t  m2 = vcgtq_f64(d2, v_zero);
                vsf2 = vaddq_f64(vsf2, vmaxq_f64(d2, v_zero));
                vfc2 = vsubq_u64(vfc2, m2);
                vfa2 = vaddq_f64(vfa2, vreinterpretq_f64_u64(vandq_u64(va_u, m2)));

                float64x2_t d3 = vsubq_f64(vmulq_f64(vr3, vu), vb);
                uint64x2_t  m3 = vcgtq_f64(d3, v_zero);
                vsf3 = vaddq_f64(vsf3, vmaxq_f64(d3, v_zero));
                vfc3 = vsubq_u64(vfc3, m3);
                vfa3 = vaddq_f64(vfa3, vreinterpretq_f64_u64(vandq_u64(va_u, m3)));
            }

            double sf[4] = {
                vgetq_lane_f64(vsf0, 0) + vgetq_lane_f64(vsf0, 1),
                vgetq_lane_f64(vsf1, 0) + vgetq_lane_f64(vsf1, 1),
                vgetq_lane_f64(vsf2, 0) + vgetq_lane_f64(vsf2, 1),
                vgetq_lane_f64(vsf3, 0) + vgetq_lane_f64(vsf3, 1)
            };
            double fa[4] = {
                vgetq_lane_f64(vfa0, 0) + vgetq_lane_f64(vfa0, 1),
                vgetq_lane_f64(vfa1, 0) + vgetq_lane_f64(vfa1, 1),
                vgetq_lane_f64(vfa2, 0) + vgetq_lane_f64(vfa2, 1),
                vgetq_lane_f64(vfa3, 0) + vgetq_lane_f64(vfa3, 1)
            };
            uint64_t fc[4] = {
                vgetq_lane_u64(vfc0, 0) + vgetq_lane_u64(vfc0, 1),
                vgetq_lane_u64(vfc1, 0) + vgetq_lane_u64(vfc1, 1),
                vgetq_lane_u64(vfc2, 0) + vgetq_lane_u64(vfc2, 1),
                vgetq_lane_u64(vfc3, 0) + vgetq_lane_u64(vfc3, 1)
            };
            double r_arr[4] = {r0, r1, r2, r3};

            for (; j < iv->n; j++) {
                double buf = iv->bank_cash[j] + omh * iv->bank_sec_mv[j];
                double u = iv->bank_unins[j];
                double a = iv->bank_asset[j];
                for (int k = 0; k < 4; k++) {
                    double d = r_arr[k] * u - buf;
                    if (d > 0.0) {
                        fc[k]++;
                        sf[k] += d;
                        fa[k] += a;
                    }
                }
            }

            for (uint64_t k = 0; k < 4; k++) {
                uint64_t idx = (ip + k) * iv->q + iq;
                ov->surviving_count[idx]     = (double)(iv->n - fc[k]);
                ov->failing_count[idx]       = (double)fc[k];
                ov->agg_shortfall_usd_b[idx] = sf[k] * 0.001;
                ov->failing_asset_share[idx] = fa[k] * inv_total_assets;
            }
        }

        /* Remaining runoff tail (p % 4) */
        for (; ip < iv->p; ip++) {
            double r0 = iv->runoff_grid[ip];
            float64x2_t vr0 = vdupq_n_f64(r0);
            float64x2_t vsf0 = v_zero, vfa0 = v_zero;
            uint64x2_t  vfc0 = vdupq_n_u64(0);
            uint64_t j = 0;
            for (; j + 2 <= iv->n; j += 2) {
                float64x2_t vu = vld1q_f64(iv->bank_unins + j);
                float64x2_t vc = vld1q_f64(iv->bank_cash + j);
                float64x2_t vs = vld1q_f64(iv->bank_sec_mv + j);
                float64x2_t va = vld1q_f64(iv->bank_asset + j);
                float64x2_t vb = vaddq_f64(vc, vmulq_f64(v_omh, vs));
                float64x2_t d0 = vsubq_f64(vmulq_f64(vr0, vu), vb);
                uint64x2_t  m0 = vcgtq_f64(d0, v_zero);
                vsf0 = vaddq_f64(vsf0, vmaxq_f64(d0, v_zero));
                vfc0 = vsubq_u64(vfc0, m0);
                vfa0 = vaddq_f64(vfa0, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(va), m0)));
            }
            double sf = vgetq_lane_f64(vsf0, 0) + vgetq_lane_f64(vsf0, 1);
            double fa = vgetq_lane_f64(vfa0, 0) + vgetq_lane_f64(vfa0, 1);
            uint64_t fc = vgetq_lane_u64(vfc0, 0) + vgetq_lane_u64(vfc0, 1);
            for (; j < iv->n; j++) {
                double d = r0 * iv->bank_unins[j] - (iv->bank_cash[j] + omh * iv->bank_sec_mv[j]);
                if (d > 0.0) {
                    fc++;
                    sf += d;
                    fa += iv->bank_asset[j];
                }
            }
            uint64_t idx = ip * iv->q + iq;
            ov->surviving_count[idx]     = (double)(iv->n - fc);
            ov->failing_count[idx]       = (double)fc;
            ov->agg_shortfall_usd_b[idx] = sf * 0.001;
            ov->failing_asset_share[idx] = fa * inv_total_assets;
        }
    }

    uint64_t t1 = read_cntvct();
    *kernel_ticks = t1 - t0;
    *mode2_ticks  = t1 - t_m2;
    return 0;
}

int main(int argc, char **argv) {
    return run_engine_main(argc, argv, compute_neon);
}
