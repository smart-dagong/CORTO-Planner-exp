#ifndef CORRIDOR_LBFGS_A2_HPP
#define CORRIDOR_LBFGS_A2_HPP

/**
 * @file corridor_lbfgs_a2.hpp
 * @brief 创新点 A2（优化版）：非负对数行列式增广体积代理目标（Non-Negative Augmented Log-Det）与
 *        控制点粒度局部间隙引导解析热初始化（Control-Point Clearance-Guided Warm Initialization）
 *
 * 设计原则：
 *   1. 独立命名空间 corridor_lbfgs_a2，完全不修改原版 corridor_lbfgs.hpp 与 corGen.cpp；
 *   2. 体积目标采用严格非负的迹-对数行列式增广形式：
 *        J_vol(E_i) = w_tr * tr(E_i) + w_det * log( det(E_i) / eps^2 ) >= 0
 *      - 保留 w_tr = 1.0 对短半轴的强保护（防止局部瓶颈 MinR 塌陷），同时保持海森矩阵良态；
 *      - 叠加非负 log(det(E_i)/eps^2) 增强中大半径区域（0.7~2.0 m）的截面积扩张梯度，
 *        且保证目标值恒非负，避免 L-BFGS 相对早停判据 |f'-f|/max(1,|f|) 失真；
 *   3. 热初始化采用 Greville 弧长坐标对应的控制点局部窗口最小间隙 + 一阶平滑，
 *      解决低分段（m=6）长区间被单个障碍物拖累的问题，且保持三阶段温和罚调度与充足迭代上限，
 *      依靠 L-BFGS 自身早停实现收敛加速。
 *   4. 支持 4 组严格可控的消融模式：
 *        - baseline  : 原版 Trace(E) 目标 + 常数冷启动 (l11=l22=3.0)
 *        - init      : 原版 Trace(E) 目标 + 控制点粒度局部间隙引导热初始化
 *        - logdet    : 非负对数行列式增广体积目标 + 常数冷启动
 *        - full      : 非负对数行列式增广体积目标 + 控制点粒度局部间隙引导热初始化
 */

#include <Eigen/Eigen>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "corridor/corGen.hpp"
#include "corridor/lbfgs.hpp"

namespace corridor_lbfgs_a2 {

// ============================ 基础平滑激活函数 ============================

inline double softplus(double x) {
    return x > 20.0 ? x : std::log1p(std::exp(x));
}

inline double dsoftplus(double x) {
    return x > 20.0 ? 1.0 : 1.0 / (1.0 + std::exp(-x));
}

inline double inv_softplus(double y) {
    return y > 20.0 ? y : std::log(std::expm1(std::max(y, 1e-8)));
}

inline double smoothAbs(double x, double mu = 1e-3) {
    return std::sqrt(x * x + mu * mu) - mu;
}

inline double dsmoothAbs(double x, double mu = 1e-3) {
    return x / std::sqrt(x * x + mu * mu);
}

// ============================ A2 配置结构体 ============================

struct A2Config {
    bool use_logdet_obj = true;     // 是否启用非负对数行列式增广体积代理目标
    bool use_warm_init  = true;     // 是否启用控制点粒度局部间隙引导解析热初始化

    double w_det        = 0.60;     // 非负对数行列式增益项 log(det(E)/eps^2) 权重
    double w_tr         = 1.00;     // 完整保留迹正则 tr(E) 权重（保护短半轴 MinR 与局部凸性）
    double w_delta      = 0.85;     // 偏心项权重（在保持收敛稳定前提下适度增强单侧偏移能力）
    double w_smooth     = 1e-2;     // 控制点平滑项基础权重
    double warm_safety  = 0.92;     // 热初始化安全系数（r0 = warm_safety * r_min_local）
    double r_init_min   = 0.33;     // 热初始化半径下限（不低于基线冷启动半径 0.33 m）
    double r_init_max   = 1.85;     // 热初始化半径上限 (m)

    static A2Config fromMode(const std::string& mode) {
        A2Config cfg;
        if (mode == "baseline") {
            cfg.use_logdet_obj = false;
            cfg.use_warm_init  = false;
            cfg.w_det          = 0.0;
            cfg.w_tr           = 1.0;
            cfg.w_delta        = 1.0;
        } else if (mode == "init" || mode == "a2_init") {
            cfg.use_logdet_obj = false;
            cfg.use_warm_init  = true;
            cfg.w_det          = 0.0;
            cfg.w_tr           = 1.0;
            cfg.w_delta        = 1.0;
        } else if (mode == "logdet" || mode == "a2_logdet") {
            cfg.use_logdet_obj = true;
            cfg.use_warm_init  = false;
        } else {
            // 默认 "full" / "a2_full"
            cfg.use_logdet_obj = true;
            cfg.use_warm_init  = true;
        }
        return cfg;
    }
};

struct A2SolveStats {
    double solve_ms       = 0.0;    // L-BFGS 求解耗时 (ms)
    int    total_iters    = 0;      // 累计 L-BFGS 迭代次数
    int    total_evals    = 0;      // 累计目标/梯度函数评估次数
    int    refine_rounds  = 0;      // 违约点增广精修轮数
    int    n_violated_all = 0;      // 相对全部原始点云的违约点数
    int    n_all_raw      = 0;      // 全部原始点云点数
    double worst_g_all    = 1.0;    // 最差椭圆函数值 g（>=1 表示完全无违约）
    double init_avg_r     = 0.0;    // 热初始化阶段平均初始半径 (m)
};

// ============================ A2 优化问题建模 ============================

struct CorridorProblemA2 {
    int n_segments = 6;
    int degree     = 3;
    std::vector<double> sweep_s;
    double total_arc_length = 1.0;

    Eigen::MatrixXd obs;
    Eigen::MatrixXd zp;

    double w_obs    = 1e4;
    double w_zp     = 1e4;
    double w_smooth = 1e-2;
    double w_delta  = 0.85;
    double eps_psd  = 0.1;

    // A2 体积目标参数
    bool   use_logdet_obj = true;
    double w_det          = 0.60;
    double w_tr           = 1.00;

    // 统计计数器
    mutable int eval_counter = 0;
    mutable int iter_counter = 0;

    int ncp() const { return n_segments * (degree + 1); }
    int n_free_per_param() const {
        return (degree + 1) + std::max(0, n_segments - 1) * (degree - 1);
    }
    int n_free_total() const { return 6 * n_free_per_param(); }

    static constexpr int MAX_DEGREE = 64;
    struct EvalPoint {
        int seg;
        double basis[MAX_DEGREE + 1];
    };
    std::vector<EvalPoint> obs_eval, zp_eval;

    static double bernstein_val(int k, int n, double t) {
        double binom = 1.0;
        for (int i = 0; i < k; ++i) binom *= double(n - i) / (i + 1);
        return binom * std::pow(t, k) * std::pow(1.0 - t, n - k);
    }

    void precompute() {
        auto makeEval = [&](const Eigen::MatrixXd& pts) {
            int n = pts.rows();
            std::vector<EvalPoint> ev(n);
            double seg_len = total_arc_length / std::max(1, n_segments);
            for (int i = 0; i < n; ++i) {
                double s = pts(i, 2);
                int seg = std::min(n_segments - 1, std::max(0, (int)(s / seg_len)));
                double t = (s - seg * seg_len) / seg_len;
                t = std::max(0.0, std::min(1.0, t));
                ev[i].seg = seg;
                for (int k = 0; k <= degree; ++k) {
                    ev[i].basis[k] = bernstein_val(k, degree, t);
                }
            }
            return ev;
        };
        obs_eval.clear();
        zp_eval.clear();
        if (obs.rows() > 0) obs_eval = makeEval(obs);
        if (zp.rows() > 0)  zp_eval  = makeEval(zp);
    }

    // 分段 C^1 连续控制点正向展开
    void expandCtrl(const double* free_vals, double* ctrl) const {
        int dp1 = degree + 1;
        int dm1 = degree - 1;

        for (int k = 0; k < dp1; ++k) ctrl[k] = free_vals[k];

        for (int seg = 1; seg < n_segments; ++seg) {
            int base = seg * dp1;
            const double* fv = free_vals + dp1 + dm1 * (seg - 1);

            ctrl[base + 0] = ctrl[base - 1];
            double ds_left  = sweep_s[seg] - sweep_s[seg - 1];
            double ds_right = sweep_s[seg + 1] - sweep_s[seg];
            double ratio = (ds_left > 1e-12) ? (ds_right / ds_left) : 1.0;
            ctrl[base + 1] = ctrl[base] + ratio * (ctrl[base - 1] - ctrl[base - 2]);

            for (int k = 0; k < dm1; ++k) ctrl[base + 2 + k] = fv[k];
        }
    }

    // 分段 C^1 连续控制点梯度反向传播
    void backpropCtrl(const double* grad_ctrl_in, double* grad_free) const {
        int dp1 = degree + 1;
        int dm1 = degree - 1;
        int total = ncp();
        std::vector<double> gc(grad_ctrl_in, grad_ctrl_in + total);

        for (int seg = n_segments - 1; seg >= 1; --seg) {
            int base = seg * dp1;
            double ds_left  = sweep_s[seg] - sweep_s[seg - 1];
            double ds_right = sweep_s[seg + 1] - sweep_s[seg];
            double ratio = (ds_left > 1e-12) ? (ds_right / ds_left) : 1.0;

            gc[base + 0] += gc[base + 1] * 1.0;
            gc[base - 1] += gc[base + 1] * ratio;
            gc[base - 2] += gc[base + 1] * (-ratio);
            gc[base - 1] += gc[base + 0];
        }

        for (int k = 0; k < dp1; ++k) grad_free[k] = gc[k];

        for (int seg = 1; seg < n_segments; ++seg) {
            int base = seg * dp1;
            int fi = dp1 + dm1 * (seg - 1);
            for (int k = 0; k < dm1; ++k) grad_free[fi + k] = gc[base + 2 + k];
        }
    }

    inline double evalAt(const double* ctrl, const EvalPoint& ep) const {
        int base = ep.seg * (degree + 1);
        double v = 0.0;
        for (int k = 0; k <= degree; ++k) v += ctrl[base + k] * ep.basis[k];
        return v;
    }

    // ============================ 核心目标函数与解析梯度 ============================
    double costAndGrad(const Eigen::VectorXd& theta, Eigen::VectorXd& grad) const {
        eval_counter++;
        grad.setZero();
        double cost = 0.0;

        const int dp1 = degree + 1;
        const int cp_total = ncp();
        const int nfp = n_free_per_param();

        std::vector<double> all_ctrl(6 * cp_total);
        for (int p = 0; p < 6; ++p) {
            expandCtrl(theta.data() + p * nfp, all_ctrl.data() + p * cp_total);
        }

        std::vector<double> grad_ctrl(6 * cp_total, 0.0);
        auto ctrl  = [&](int p) -> double* { return all_ctrl.data() + p * cp_total; };
        auto gctrl = [&](int p) -> double* { return grad_ctrl.data() + p * cp_total; };

        const double eps_sq = eps_psd * eps_psd;
        const double inv_eps_sq = 1.0 / eps_sq;

        // 1. 走廊截面积体积代理项：
        //    Baseline: sum_i (a_i + b_i)
        //    A2      : sum_i [ w_tr * (a_i + b_i) + w_det * log(det(E_i) / eps^2) ]
        //    其中 det(E_i) / eps^2 = 1 + (l11^2 + l21^2 + l22^2)/eps + (l11^2 * l22^2)/eps^2 >= 1
        //    故 log(det(E_i) / eps^2) 恒 >= 0，目标严格非负且在开阔区提供更强的面积扩张梯度。
        for (int i = 0; i < cp_total; ++i) {
            const double l11r = ctrl(0)[i], l21v = ctrl(1)[i], l22r = ctrl(2)[i];
            const double l11  = softplus(l11r), l22  = softplus(l22r);
            const double dl11 = dsoftplus(l11r), dl22 = dsoftplus(l22r);

            const double l11_sq = l11 * l11;
            const double l21_sq = l21v * l21v;
            const double l22_sq = l22 * l22;

            const double a_v = eps_psd + l11_sq;
            const double b_v = eps_psd + l21_sq + l22_sq;

            if (use_logdet_obj) {
                const double det_e = eps_sq
                                   + eps_psd * (l11_sq + l21_sq + l22_sq)
                                   + l11_sq * l22_sq;
                const double inv_det = 1.0 / det_e;

                cost += w_tr * (a_v + b_v) + w_det * std::log(det_e * inv_eps_sq);

                const double coeff_det = w_det * inv_det;
                gctrl(0)[i] += (w_tr * 2.0 * l11 + coeff_det * 2.0 * l11 * (eps_psd + l22_sq)) * dl11;
                gctrl(1)[i] += (w_tr * 2.0 * l21v + coeff_det * 2.0 * eps_psd * l21v);
                gctrl(2)[i] += (w_tr * 2.0 * l22 + coeff_det * 2.0 * l22 * (eps_psd + l11_sq)) * dl22;
            } else {
                cost += a_v + b_v;
                gctrl(0)[i] += 2.0 * l11 * dl11;
                gctrl(1)[i] += 2.0 * l21v;
                gctrl(2)[i] += 2.0 * l22 * dl22;
            }
        }

        // 2. 偏心与正则项 delta = l31^2 + l32^2 + l33^2
        for (int i = 0; i < cp_total; ++i) {
            const double l31v = ctrl(3)[i], l32v = ctrl(4)[i], l33r = ctrl(5)[i];
            const double l33  = softplus(l33r), dl33 = dsoftplus(l33r);

            const double delta_v = l31v * l31v + l32v * l32v + l33 * l33;
            cost += w_delta * delta_v;

            gctrl(3)[i] += w_delta * 2.0 * l31v;
            gctrl(4)[i] += w_delta * 2.0 * l32v;
            gctrl(5)[i] += w_delta * 2.0 * l33 * dl33;
        }

        // 3. 控制点平滑项
        for (int p = 0; p < 6; ++p) {
            for (int i = 0; i < cp_total - 1; ++i) {
                const double diff = ctrl(p)[i + 1] - ctrl(p)[i];
                cost += w_smooth * smoothAbs(diff);
                const double ds = w_smooth * dsmoothAbs(diff);
                gctrl(p)[i]     -= ds;
                gctrl(p)[i + 1] += ds;
            }
        }

        // 4. 障碍物点云与上下边界平面惩罚项：要求 g(y, z) >= 1.0
        auto addPenaltyPts = [&](const Eigen::MatrixXd& pts,
                                 const std::vector<EvalPoint>& evs,
                                 double weight) {
            const int n_pts = pts.rows();
            for (int i = 0; i < n_pts; ++i) {
                const auto& ep = evs[i];
                const double yi = pts(i, 0), zi = pts(i, 1);

                double lv[6];
                for (int p = 0; p < 6; ++p) lv[p] = evalAt(ctrl(p), ep);

                const double l11 = softplus(lv[0]);
                const double l21 = lv[1], l22 = softplus(lv[2]);
                const double l31 = lv[3], l32 = lv[4];

                const double a_v = eps_psd + l11 * l11;
                const double b_v = eps_psd + l21 * l21 + l22 * l22;
                const double c_v = l11 * l21;
                const double d_v = 2.0 * l11 * l31;
                const double e_v = 2.0 * (l21 * l31 + l22 * l32);

                const double g = a_v * yi * yi + b_v * zi * zi + 2.0 * c_v * yi * zi
                               + d_v * yi + e_v * zi;
                if (g >= 1.0) continue;

                const double viol = 1.0 - g;
                cost += weight * viol * viol;
                const double dP = -2.0 * weight * viol;

                double dg[5];
                dg[0] = 2.0 * l11 * yi * yi + l21 * 2.0 * yi * zi + 2.0 * l31 * yi;
                dg[1] = 2.0 * l21 * zi * zi + l11 * 2.0 * yi * zi + 2.0 * l31 * zi;
                dg[2] = 2.0 * l22 * zi * zi + 2.0 * l32 * zi;
                dg[3] = 2.0 * l11 * yi + 2.0 * l21 * zi;
                dg[4] = 2.0 * l22 * zi;

                double dlraw[5];
                dlraw[0] = dP * dg[0] * dsoftplus(lv[0]);
                dlraw[1] = dP * dg[1];
                dlraw[2] = dP * dg[2] * dsoftplus(lv[2]);
                dlraw[3] = dP * dg[3];
                dlraw[4] = dP * dg[4];

                const int base = ep.seg * dp1;
                for (int p = 0; p < 5; ++p) {
                    if (dlraw[p] == 0.0) continue;
                    for (int k = 0; k <= degree; ++k) {
                        gctrl(p)[base + k] += dlraw[p] * ep.basis[k];
                    }
                }
            }
        };

        addPenaltyPts(obs, obs_eval, w_obs);
        addPenaltyPts(zp,  zp_eval,  w_zp);

        for (int p = 0; p < 6; ++p) {
            backpropCtrl(gctrl(p), grad.data() + p * nfp);
        }
        return cost;
    }

    void evalEllipseAt(const double* all_ctrl, double s,
                       double& a_out, double& b_out, double& c_out,
                       double& d_out, double& e_out) const {
        const int cp_total_val = ncp();
        const double seg_len = total_arc_length / std::max(1, n_segments);
        int seg = std::min(n_segments - 1, std::max(0, (int)(s / seg_len)));
        double t = (s - seg * seg_len) / seg_len;
        t = std::max(0.0, std::min(1.0, t));

        double lv[6] = {0, 0, 0, 0, 0, 0};
        const int base = seg * (degree + 1);
        for (int k = 0; k <= degree; ++k) {
            const double bk = bernstein_val(k, degree, t);
            for (int p = 0; p < 6; ++p) {
                lv[p] += all_ctrl[p * cp_total_val + base + k] * bk;
            }
        }

        const double l11 = softplus(lv[0]);
        const double l21 = lv[1], l22 = softplus(lv[2]);
        const double l31 = lv[3], l32 = lv[4];

        a_out = eps_psd + l11 * l11;
        b_out = eps_psd + l21 * l21 + l22 * l22;
        c_out = l11 * l21;
        d_out = 2.0 * l11 * l31;
        e_out = 2.0 * (l21 * l31 + l22 * l32);
    }
};

inline double lbfgsCostCallbackA2(void* instance,
                                  const Eigen::VectorXd& x,
                                  Eigen::VectorXd& g) {
    return static_cast<CorridorProblemA2*>(instance)->costAndGrad(x, g);
}

inline int lbfgsProgressCallbackA2(void* instance,
                                   const Eigen::VectorXd& /*x*/,
                                   const Eigen::VectorXd& /*g*/,
                                   const double /*fx*/,
                                   const double /*step*/,
                                   const int /*k*/,
                                   const int /*ls*/) {
    static_cast<CorridorProblemA2*>(instance)->iter_counter++;
    return 0;
}

// ============================ 辅助工具函数 ============================

inline void extractCoeffsA2(const CorridorProblemA2& prob,
                            const Eigen::VectorXd& x,
                            std::vector<double>& all_ctrl) {
    const int cp_total = prob.ncp();
    const int nfp = prob.n_free_per_param();
    all_ctrl.resize(6 * cp_total);
    for (int p = 0; p < 6; ++p) {
        prob.expandCtrl(x.data() + p * nfp, all_ctrl.data() + p * cp_total);
    }
}

inline int checkViolationsA2(const CorridorProblemA2& prob,
                             const std::vector<double>& all_ctrl,
                             const std::vector<Eigen::Vector3d>& pts,
                             const std::vector<double>& s_vals,
                             double& worst_g,
                             std::vector<int>* violated_indices = nullptr) {
    const int n = static_cast<int>(pts.size());
    int n_viol = 0;
    worst_g = 1e9;
    for (int i = 0; i < n; ++i) {
        double a_v, b_v, c_v, d_v, e_v;
        prob.evalEllipseAt(all_ctrl.data(), s_vals[i], a_v, b_v, c_v, d_v, e_v);
        const double y = pts[i](1), z = pts[i](2);
        const double g = a_v * y * y + b_v * z * z + 2.0 * c_v * y * z + d_v * y + e_v * z;
        if (g < 1.0) {
            n_viol++;
            worst_g = std::min(worst_g, g);
            if (violated_indices) violated_indices->push_back(i);
        }
    }
    return n_viol;
}

/**
 * @brief 控制点粒度局部间隙引导解析热初始化
 *
 * 原理：
 *   1. 为每个自由控制点 j 计算其对应的 Greville 弧长坐标 s_free[j]；
 *   2. 在有界局部窗口 |s - s_free[j]| <= min(1.5 m, 0.75 * seg_len) 内统计最近投影障碍物及
 *      上下平面距离 r_min[j]，避免长分段（如 m=6）内单个障碍物压低整段初值；
 *   3. 对 r_min 序列执行一次 3 点加权平滑 [0.25, 0.5, 0.25]，消除段间 C^1 展开导数尖峰；
 *   4. 解析映射为 Cholesky 对角初值 l11 = l22 = inv_softplus(sqrt(max(1/r0^2 - eps, 0.05)))，
 *      且保证 r0 >= r_init_min (0.33 m)，使初值既位于可行域附近又不低于基线冷启动半径。
 */
inline double initClearanceGuided(const CorridorProblemA2& prob,
                                  const Projection_data& proj_data,
                                  const A2Config& cfg,
                                  Eigen::VectorXd& x) {
    const int n_seg = prob.n_segments;
    const int deg   = prob.degree;
    const int dp1   = deg + 1;
    const int dm1   = deg - 1;
    const int nfp   = prob.n_free_per_param();
    const double seg_len  = prob.total_arc_length / std::max(1, n_seg);
    const double win_half = std::min(1.5, 0.75 * seg_len);

    // 1. 计算每个自由控制点对应的 Greville 弧长坐标
    std::vector<double> s_free(nfp, 0.0);
    for (int k = 0; k < dp1; ++k) {
        s_free[k] = (static_cast<double>(k) / std::max(1, deg)) * seg_len;
    }
    for (int seg = 1; seg < n_seg; ++seg) {
        const int fi = dp1 + dm1 * (seg - 1);
        for (int k = 0; k < dm1; ++k) {
            s_free[fi + k] = seg * seg_len
                           + (static_cast<double>(k + 2) / std::max(1, deg)) * seg_len;
        }
    }

    // 2. 扫描投影障碍物点云与上下边界平面，求每个自由控制点局部窗口的最小径向距离
    std::vector<double> cp_rmin(nfp, cfg.r_init_max);

    auto updateWindow = [&](double y, double z, double s_val) {
        const double r = std::sqrt(y * y + z * z);
        for (int j = 0; j < nfp; ++j) {
            if (std::abs(s_val - s_free[j]) <= win_half) {
                if (r < cp_rmin[j]) cp_rmin[j] = r;
            }
        }
    };

    for (size_t i = 0; i < proj_data.pruned_cloud_pos.size(); ++i) {
        updateWindow(proj_data.pruned_cloud_pos[i](1),
                     proj_data.pruned_cloud_pos[i](2),
                     proj_data.s_cloud[i]);
    }
    for (size_t i = 0; i < proj_data.z_plane_pts.size(); ++i) {
        updateWindow(proj_data.z_plane_pts[i].x(),
                     proj_data.z_plane_pts[i].y(),
                     proj_data.z_plane_s[i]);
    }

    // 3. 轻度 3 点平滑，确保 C^1 相邻控制点展开平稳无过冲
    std::vector<double> smooth_r(nfp, 0.0);
    for (int j = 0; j < nfp; ++j) {
        const double r_prev = (j > 0) ? cp_rmin[j - 1] : cp_rmin[j];
        const double r_next = (j + 1 < nfp) ? cp_rmin[j + 1] : cp_rmin[j];
        smooth_r[j] = 0.25 * r_prev + 0.50 * cp_rmin[j] + 0.25 * r_next;
    }

    // 4. 解析写入 Cholesky 自由变量初值
    x.setZero();
    const double init_l33 = inv_softplus(0.45);
    double r_sum = 0.0;
    for (int j = 0; j < nfp; ++j) {
        double r0 = cfg.warm_safety * smooth_r[j];
        r0 = std::max(cfg.r_init_min, std::min(cfg.r_init_max, r0));
        r_sum += r0;
        const double diag_sq = std::max(1.0 / (r0 * r0) - prob.eps_psd, 0.05);
        const double l_raw   = inv_softplus(std::sqrt(diag_sq));
        x[0 * nfp + j] = l_raw;
        x[2 * nfp + j] = l_raw;
        x[5 * nfp + j] = init_l33;
    }

    return r_sum / std::max(1, nfp);
}

// ============================ A2 统一求解入口 ============================

inline OptimizationResult solveCorridorA2(const Projection_data& proj_data,
                                          double total_arc_length,
                                          int n_segments,
                                          int poly_degree,
                                          double eps_psd,
                                          const A2Config& cfg,
                                          A2SolveStats* stats_out = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();

    OptimizationResult result;
    result.success = false;

    const int n_seg = std::max(1, n_segments);
    std::vector<double> sweep_s(n_seg + 1);
    for (int i = 0; i <= n_seg; ++i) {
        sweep_s[i] = i * total_arc_length / n_seg;
    }

    CorridorProblemA2 prob;
    prob.n_segments       = n_seg;
    prob.degree           = poly_degree;
    prob.sweep_s          = sweep_s;
    prob.total_arc_length = total_arc_length;
    prob.eps_psd          = eps_psd;
    prob.use_logdet_obj   = cfg.use_logdet_obj;
    prob.w_det            = cfg.w_det;
    prob.w_tr             = cfg.w_tr;
    prob.w_delta          = cfg.w_delta;
    prob.w_smooth         = cfg.w_smooth;

    std::vector<Eigen::Vector3d> active_obs_pos = proj_data.pruned_cloud_pos;
    std::vector<double>          active_obs_s   = proj_data.s_cloud;

    const int n_zp = static_cast<int>(proj_data.z_plane_pts.size());
    prob.zp.resize(n_zp, 3);
    for (int i = 0; i < n_zp; ++i) {
        prob.zp(i, 0) = proj_data.z_plane_pts[i].x();
        prob.zp(i, 1) = proj_data.z_plane_pts[i].y();
        prob.zp(i, 2) = proj_data.z_plane_s[i];
    }

    const int n_free = prob.n_free_total();
    const int nfp    = prob.n_free_per_param();
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n_free);

    double init_avg_r = 1.0 / 3.0;
    if (cfg.use_warm_init) {
        init_avg_r = initClearanceGuided(prob, proj_data, cfg, x);
    } else {
        const double init_diag = inv_softplus(3.0);
        const double init_l33  = inv_softplus(0.5);
        for (int j = 0; j < nfp; ++j) {
            x[0 * nfp + j] = init_diag;
            x[2 * nfp + j] = init_diag;
            x[5 * nfp + j] = init_l33;
        }
    }

    lbfgs::lbfgs_parameter_t params;
    params.mem_size       = 8;
    params.g_epsilon      = 0.0;
    params.past           = 3;
    params.delta          = 1e-3;
    params.max_linesearch = 20;

    double fx = 0.0;
    int ret = 0;
    int total_refine_rounds = 0;
    const int MAX_REFINE = 2;

    for (int refine = 0; refine <= MAX_REFINE; ++refine) {
        const int n_obs = static_cast<int>(active_obs_pos.size());
        prob.obs.resize(n_obs, 3);
        for (int i = 0; i < n_obs; ++i) {
            prob.obs(i, 0) = active_obs_pos[i](1);
            prob.obs(i, 1) = active_obs_pos[i](2);
            prob.obs(i, 2) = active_obs_s[i];
        }
        prob.precompute();

        // 保持与基线一致的温和三阶段罚调度 {1e3, 1e4, 1e5}，保证单侧障碍物处偏心充分演化；
        // 热初始化通过更优起点自然触发 L-BFGS 早停提速，而非过早硬截断迭代。
        double penalty_stages[3] = {1e3, 1e4, 1e5};
        int    iter_stages[3]    = {30, 40, 30};

        if (cfg.use_warm_init) {
            iter_stages[0] = 25;
            iter_stages[1] = 35;
            iter_stages[2] = 25;
        }
        if (refine > 0) {
            penalty_stages[0] = 1e4;
            penalty_stages[1] = 1e5;
            penalty_stages[2] = 1e6;
            iter_stages[0] = cfg.use_warm_init ? 16 : 20;
            iter_stages[1] = cfg.use_warm_init ? 24 : 30;
            iter_stages[2] = cfg.use_warm_init ? 16 : 20;
        }

        for (int stage = 0; stage < 3; ++stage) {
            prob.w_obs = penalty_stages[stage];
            prob.w_zp  = penalty_stages[stage];
            params.max_iterations = iter_stages[stage];
            ret = lbfgs::lbfgs_optimize(x, fx,
                                        lbfgsCostCallbackA2,
                                        nullptr,
                                        lbfgsProgressCallbackA2,
                                        &prob, params);
        }

        total_refine_rounds = refine;
        if (refine >= MAX_REFINE) break;

        std::vector<double> all_ctrl;
        extractCoeffsA2(prob, x, all_ctrl);

        std::vector<int> violated_idx;
        double worst_g = 1e9;
        const int n_viol = checkViolationsA2(prob, all_ctrl,
                                             proj_data.all_raw_pos,
                                             proj_data.all_raw_s,
                                             worst_g, &violated_idx);
        if (n_viol == 0 || worst_g > 0.5) break;

        for (int vi : violated_idx) {
            active_obs_pos.push_back(proj_data.all_raw_pos[vi]);
            active_obs_s.push_back(proj_data.all_raw_s[vi]);
        }
    }

    std::vector<double> all_ctrl;
    extractCoeffsA2(prob, x, all_ctrl);
    const int cp_total = prob.ncp();

    result.coeffs_a = Eigen::MatrixXd::Zero(n_seg, poly_degree + 1);
    result.coeffs_b = Eigen::MatrixXd::Zero(n_seg, poly_degree + 1);
    result.coeffs_c = Eigen::MatrixXd::Zero(n_seg, poly_degree + 1);
    result.coeffs_d = Eigen::MatrixXd::Zero(n_seg, poly_degree + 1);
    result.coeffs_e = Eigen::MatrixXd::Zero(n_seg, poly_degree + 1);

    for (int idx = 0; idx < cp_total; ++idx) {
        const double l11 = softplus(all_ctrl[0 * cp_total + idx]);
        const double l21 = all_ctrl[1 * cp_total + idx];
        const double l22 = softplus(all_ctrl[2 * cp_total + idx]);
        const double l31 = all_ctrl[3 * cp_total + idx];
        const double l32 = all_ctrl[4 * cp_total + idx];

        const int seg = idx / (poly_degree + 1);
        const int k   = idx % (poly_degree + 1);

        result.coeffs_a(seg, k) = prob.eps_psd + l11 * l11;
        result.coeffs_b(seg, k) = prob.eps_psd + l21 * l21 + l22 * l22;
        result.coeffs_c(seg, k) = l11 * l21;
        result.coeffs_d(seg, k) = 2.0 * l11 * l31;
        result.coeffs_e(seg, k) = 2.0 * (l21 * l31 + l22 * l32);
    }

    const int n_all_raw = static_cast<int>(proj_data.all_raw_pos.size());
    double worst_g_all = 1e9;
    const int n_violated_all = checkViolationsA2(prob, all_ctrl,
                                                 proj_data.all_raw_pos,
                                                 proj_data.all_raw_s,
                                                 worst_g_all);

    const bool coeff_finite = result.coeffs_a.allFinite() && result.coeffs_b.allFinite()
                           && result.coeffs_c.allFinite() && result.coeffs_d.allFinite()
                           && result.coeffs_e.allFinite();

    result.success = coeff_finite && (ret >= 0 || ret == lbfgs::LBFGSERR_MAXIMUMITERATION);
    if (n_all_raw > 0 && n_violated_all > n_all_raw / 4) {
        result.success = false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (stats_out) {
        stats_out->solve_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_out->total_iters    = prob.iter_counter;
        stats_out->total_evals    = prob.eval_counter;
        stats_out->refine_rounds  = total_refine_rounds;
        stats_out->n_violated_all = n_violated_all;
        stats_out->n_all_raw      = n_all_raw;
        stats_out->worst_g_all    = (n_all_raw > 0 && worst_g_all < 1e8) ? worst_g_all : 1.0;
        stats_out->init_avg_r     = init_avg_r;
    }

    return result;
}

}  // namespace corridor_lbfgs_a2

#endif  // CORRIDOR_LBFGS_A2_HPP
