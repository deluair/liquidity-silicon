/* Matched NEON-C SIMD baseline (explicit ARM64 float64x2_t intrinsics, 2D L1D-blocked 128x25x5 schedule,
 * strict IEEE-754 -O3 -mcpu=native -ffp-contract=off — algorithm-identical to dist/liquidity_arm64). */

#include "liquidity_common.h"

#if !defined(__aarch64__)
#error "liquidity_c_simd.c requires AArch64 NEON"
#endif

#include <arm_neon.h>

#define BANK_BLK 128ULL
#define Q_BLK    25ULL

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
    const uint64x2_t  v_u64_zero = vdupq_n_u64(0);

    const uint64_t m = iv->m;
    const uint64_t n = iv->n;
    const uint64_t p = iv->p;
    const uint64_t q = iv->q;
    const uint64_t s = p * q;

    /* Mode 1: Vectorized NEON .2d BCBS LCR30 Waterfall & NSF30 Engine */
    uint64_t i = 0;
    for (; i + 2 <= m; i += 2) {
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
    for (; i < m; i++) {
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

    const double * restrict bank_asset  = iv->bank_asset;
    const double * restrict bank_cash   = iv->bank_cash;
    const double * restrict bank_sec_mv = iv->bank_sec_mv;
    const double * restrict bank_unins  = iv->bank_unins;
    const double * restrict runoff_grid = iv->runoff_grid;
    const double * restrict haircut_grid = iv->haircut_grid;

    double * restrict out_rstar  = ov->r_star;
    double * restrict out_lacr   = ov->lacr;
    double * restrict out_surv   = ov->surviving_count;
    double * restrict out_fail   = ov->failing_count;
    double * restrict out_sf     = ov->agg_shortfall_usd_b;
    double * restrict out_fshare = ov->failing_asset_share;

    float64x2_t v_tot_a = v_zero;
    uint64_t b = 0;
    for (; b + 2 <= n; b += 2) {
        float64x2_t va = vld1q_f64(bank_asset + b);
        float64x2_t vc = vld1q_f64(bank_cash + b);
        float64x2_t vs = vld1q_f64(bank_sec_mv + b);
        float64x2_t vu = vld1q_f64(bank_unins + b);
        v_tot_a = vaddq_f64(v_tot_a, va);

        uint64x2_t pos_u = vcgtzq_f64(vu);
        float64x2_t safe_u = vbslq_f64(pos_u, vu, v_one);
        float64x2_t cov = vdivq_f64(vaddq_f64(vc, vs), safe_u);
        float64x2_t rstar = vbslq_f64(pos_u, vminq_f64(v_one, cov), v_one);
        float64x2_t lacr  = vbslq_f64(pos_u, vminq_f64(v_lacr_c, cov), v_lacr_c);
        vst1q_f64(out_rstar + b, rstar);
        vst1q_f64(out_lacr + b, lacr);
    }
    double total_assets = vaddvq_f64(v_tot_a);
    for (; b < n; b++) {
        total_assets += bank_asset[b];
        double buf0 = bank_cash[b] + bank_sec_mv[b];
        double u = bank_unins[b];
        if (u > 0.0) {
            double cov = buf0 / u;
            out_rstar[b] = cov < 1.0 ? cov : 1.0;
            out_lacr[b]  = cov < LACR_CAP ? cov : LACR_CAP;
        } else {
            out_rstar[b] = 1.0;
            out_lacr[b]  = LACR_CAP;
        }
    }
    if (is_nonfinite_f64(total_assets)) return EXIT_NONFINITE;
    if (total_assets <= 0.0) return EXIT_ZERO_DENOM;
    double inv_total_assets = 1.0 / total_assets;

    /* Zero scenario accumulators */
    for (uint64_t idx = 0; idx < s; idx++) {
        out_fail[idx]   = 0.0;
        out_sf[idx]     = 0.0;
        out_fshare[idx] = 0.0;
    }

    /* 2D L1D-blocked (128-bank x 25-haircut x 5-runoff) NEON .2d sweep
     * Working set: vb_blk (25 KiB) + need_blk (5 KiB) + bank_asset[128] (1 KiB) = 31 KiB (L1D-resident).
     * Hoists both vb = cash + (1 - h) * sec_mv and need = r * unins out of the innermost loop
     * (zero inner-loop fmul; 35 NEON ops per 10 bank-scenarios — exact algorithmic parity with ARM64). */
    _Alignas(64) double vb_blk[Q_BLK][BANK_BLK];
    _Alignas(64) double need_blk[5][BANK_BLK];

    for (uint64_t jb = 0; jb < n; jb += BANK_BLK) {
        uint64_t b_cnt = n - jb;
        if (b_cnt > BANK_BLK) b_cnt = BANK_BLK;
        uint64_t b_vec = b_cnt & ~1ULL;
        int b_odd = (int)(b_cnt & 1ULL);

        const double * restrict p_c = bank_cash + jb;
        const double * restrict p_s = bank_sec_mv + jb;
        const double * restrict p_u = bank_unins + jb;
        const double * restrict p_a = bank_asset + jb;

        for (uint64_t q0 = 0; q0 < q; q0 += Q_BLK) {
            uint64_t q_cnt = q - q0;
            if (q_cnt > Q_BLK) q_cnt = Q_BLK;

            /* Step A: Precompute vb_blk[ql][0..b_cnt-1] = cash + (1 - h_iq) * sec_mv ONCE per block */
            for (uint64_t ql = 0; ql < q_cnt; ql++) {
                double omh = 1.0 - haircut_grid[q0 + ql];
                float64x2_t v_omh = vdupq_n_f64(omh);
                double * restrict dst = vb_blk[ql];
                for (uint64_t j = 0; j < b_vec; j += 2) {
                    float64x2_t vc = vld1q_f64(p_c + j);
                    float64x2_t vs = vld1q_f64(p_s + j);
                    vst1q_f64(dst + j, vaddq_f64(vc, vmulq_f64(v_omh, vs)));
                }
                if (b_odd) {
                    dst[b_vec] = p_c[b_vec] + omh * p_s[b_vec];
                }
            }

            /* Step B: 5-runoff register-tiled sweep */
            uint64_t ip = 0;
            for (; ip + 5 <= p; ip += 5) {
                double r0 = runoff_grid[ip + 0];
                double r1 = runoff_grid[ip + 1];
                double r2 = runoff_grid[ip + 2];
                double r3 = runoff_grid[ip + 3];
                double r4 = runoff_grid[ip + 4];
                float64x2_t vr0 = vdupq_n_f64(r0);
                float64x2_t vr1 = vdupq_n_f64(r1);
                float64x2_t vr2 = vdupq_n_f64(r2);
                float64x2_t vr3 = vdupq_n_f64(r3);
                float64x2_t vr4 = vdupq_n_f64(r4);

                double * restrict n0 = need_blk[0];
                double * restrict n1 = need_blk[1];
                double * restrict n2 = need_blk[2];
                double * restrict n3 = need_blk[3];
                double * restrict n4 = need_blk[4];

                for (uint64_t j = 0; j < b_vec; j += 2) {
                    float64x2_t vu = vld1q_f64(p_u + j);
                    vst1q_f64(n0 + j, vmulq_f64(vr0, vu));
                    vst1q_f64(n1 + j, vmulq_f64(vr1, vu));
                    vst1q_f64(n2 + j, vmulq_f64(vr2, vu));
                    vst1q_f64(n3 + j, vmulq_f64(vr3, vu));
                    vst1q_f64(n4 + j, vmulq_f64(vr4, vu));
                }
                if (b_odd) {
                    double u = p_u[b_vec];
                    n0[b_vec] = r0 * u;
                    n1[b_vec] = r1 * u;
                    n2[b_vec] = r2 * u;
                    n3[b_vec] = r3 * u;
                    n4[b_vec] = r4 * u;
                }

                for (uint64_t ql = 0; ql < q_cnt; ql++) {
                    const double * restrict p_vb = vb_blk[ql];

                    float64x2_t vsf0 = v_zero, vsf1 = v_zero, vsf2 = v_zero, vsf3 = v_zero, vsf4 = v_zero;
                    float64x2_t vfa0 = v_zero, vfa1 = v_zero, vfa2 = v_zero, vfa3 = v_zero, vfa4 = v_zero;
                    uint64x2_t  vfc0 = v_u64_zero, vfc1 = v_u64_zero, vfc2 = v_u64_zero, vfc3 = v_u64_zero, vfc4 = v_u64_zero;

                    for (uint64_t j = 0; j < b_vec; j += 2) {
                        float64x2_t vb   = vld1q_f64(p_vb + j);
                        float64x2_t va   = vld1q_f64(p_a + j);
                        uint64x2_t  va_u = vreinterpretq_u64_f64(va);

                        float64x2_t d0 = vsubq_f64(vld1q_f64(n0 + j), vb);
                        float64x2_t d1 = vsubq_f64(vld1q_f64(n1 + j), vb);
                        float64x2_t d2 = vsubq_f64(vld1q_f64(n2 + j), vb);
                        float64x2_t d3 = vsubq_f64(vld1q_f64(n3 + j), vb);
                        float64x2_t d4 = vsubq_f64(vld1q_f64(n4 + j), vb);

                        uint64x2_t m0 = vcgtzq_f64(d0);
                        uint64x2_t m1 = vcgtzq_f64(d1);
                        uint64x2_t m2 = vcgtzq_f64(d2);
                        uint64x2_t m3 = vcgtzq_f64(d3);
                        uint64x2_t m4 = vcgtzq_f64(d4);

                        vfc0 = vsubq_u64(vfc0, m0);
                        vfc1 = vsubq_u64(vfc1, m1);
                        vfc2 = vsubq_u64(vfc2, m2);
                        vfc3 = vsubq_u64(vfc3, m3);
                        vfc4 = vsubq_u64(vfc4, m4);

                        vsf0 = vaddq_f64(vsf0, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d0), m0)));
                        vsf1 = vaddq_f64(vsf1, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d1), m1)));
                        vsf2 = vaddq_f64(vsf2, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d2), m2)));
                        vsf3 = vaddq_f64(vsf3, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d3), m3)));
                        vsf4 = vaddq_f64(vsf4, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d4), m4)));

                        vfa0 = vaddq_f64(vfa0, vreinterpretq_f64_u64(vandq_u64(va_u, m0)));
                        vfa1 = vaddq_f64(vfa1, vreinterpretq_f64_u64(vandq_u64(va_u, m1)));
                        vfa2 = vaddq_f64(vfa2, vreinterpretq_f64_u64(vandq_u64(va_u, m2)));
                        vfa3 = vaddq_f64(vfa3, vreinterpretq_f64_u64(vandq_u64(va_u, m3)));
                        vfa4 = vaddq_f64(vfa4, vreinterpretq_f64_u64(vandq_u64(va_u, m4)));
                    }

                    double sf[5] = {
                        vaddvq_f64(vsf0), vaddvq_f64(vsf1), vaddvq_f64(vsf2),
                        vaddvq_f64(vsf3), vaddvq_f64(vsf4)
                    };
                    double fa[5] = {
                        vaddvq_f64(vfa0), vaddvq_f64(vfa1), vaddvq_f64(vfa2),
                        vaddvq_f64(vfa3), vaddvq_f64(vfa4)
                    };
                    uint64_t fc[5] = {
                        vaddvq_u64(vfc0), vaddvq_u64(vfc1), vaddvq_u64(vfc2),
                        vaddvq_u64(vfc3), vaddvq_u64(vfc4)
                    };

                    if (b_odd) {
                        double vb = p_vb[b_vec];
                        double va = p_a[b_vec];
                        double d[5] = {
                            n0[b_vec] - vb, n1[b_vec] - vb, n2[b_vec] - vb,
                            n3[b_vec] - vb, n4[b_vec] - vb
                        };
                        for (int k = 0; k < 5; k++) {
                            if (d[k] > 0.0) {
                                sf[k] += d[k];
                                fa[k] += va;
                                fc[k] += 1;
                            }
                        }
                    }

                    uint64_t iq = q0 + ql;
                    uint64_t idx = ip * q + iq;
                    for (int k = 0; k < 5; k++) {
                        out_fail[idx]   += (double)fc[k];
                        out_sf[idx]     += sf[k];
                        out_fshare[idx] += fa[k];
                        idx += q;
                    }
                }
            }

            /* Step C: 1-runoff tail loop (when p % 5 != 0) */
            for (; ip < p; ip++) {
                double r0 = runoff_grid[ip];
                float64x2_t vr0 = vdupq_n_f64(r0);
                double * restrict n0 = need_blk[0];

                for (uint64_t j = 0; j < b_vec; j += 2) {
                    vst1q_f64(n0 + j, vmulq_f64(vr0, vld1q_f64(p_u + j)));
                }
                if (b_odd) {
                    n0[b_vec] = r0 * p_u[b_vec];
                }

                for (uint64_t ql = 0; ql < q_cnt; ql++) {
                    const double * restrict p_vb = vb_blk[ql];
                    float64x2_t vsf0 = v_zero, vfa0 = v_zero;
                    uint64x2_t  vfc0 = v_u64_zero;

                    for (uint64_t j = 0; j < b_vec; j += 2) {
                        float64x2_t vb   = vld1q_f64(p_vb + j);
                        float64x2_t va   = vld1q_f64(p_a + j);
                        uint64x2_t  va_u = vreinterpretq_u64_f64(va);

                        float64x2_t d0 = vsubq_f64(vld1q_f64(n0 + j), vb);
                        uint64x2_t  m0 = vcgtzq_f64(d0);
                        vfc0 = vsubq_u64(vfc0, m0);
                        vsf0 = vaddq_f64(vsf0, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(d0), m0)));
                        vfa0 = vaddq_f64(vfa0, vreinterpretq_f64_u64(vandq_u64(va_u, m0)));
                    }

                    double sf0 = vaddvq_f64(vsf0);
                    double fa0 = vaddvq_f64(vfa0);
                    uint64_t fc0 = vaddvq_u64(vfc0);
                    if (b_odd) {
                        double d0 = n0[b_vec] - p_vb[b_vec];
                        if (d0 > 0.0) {
                            sf0 += d0;
                            fa0 += p_a[b_vec];
                            fc0 += 1;
                        }
                    }

                    uint64_t idx = ip * q + (q0 + ql);
                    out_fail[idx]   += (double)fc0;
                    out_sf[idx]     += sf0;
                    out_fshare[idx] += fa0;
                }
            }
        }
    }

    /* Finalize all S scenarios */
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
    return run_engine_main(argc, argv, compute_neon);
}
