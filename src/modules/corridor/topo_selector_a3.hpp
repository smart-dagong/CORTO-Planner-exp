#ifndef TOPO_SELECTOR_A3_HPP
#define TOPO_SELECTOR_A3_HPP

/**
 * @file topo_selector_a3.hpp
 * @brief 创新点 A3：融合走廊总体积、瓶颈最小内切半径、SOCP 时间代价与
 *        跨周期拓扑一致性迟滞（Hysteresis）的多准则候选走廊综合选优模块
 *
 * 解决原版仅以“固定 0.2 s 硬截断 + 纯总体积最大（argmax Vol）”选路的两个缺陷：
 *   1. 局部窄缝盲区：前宽后极窄的路径可能总体积偏大，却在瓶颈处产生极小安全裕度；
 *   2. 连续重规划拓扑抖动：对称双侧拓扑体积接近时，相邻周期频繁在左右同伦类之间切换，
 *      引发侧向摆动、额外绕行与控制输入突变。
 *
 * 综合评分公式：
 *   S_i = w_V * (V_i / V_max)
 *       + w_R * (r_min,i / r_min,max)
 *       - w_T * ((T_i - T_min) / T_min)
 *       + w_H * exp(-d_topo(i, prev)^2 / (2 * sigma_H^2))
 *       - P_pinch(r_min,i)
 */

#include <Eigen/Eigen>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cubic_spline/arc_length_spline.hpp"

namespace topo_selector_a3 {

inline double projectOnSplineA3(const ArcLengthSpline& spline, const Eigen::Vector3d& point) {
    const PathData_3D& pd = spline.getPathData();
    const int n = pd.n_points;
    if (n < 2) return 0.0;
    double best_s = 0.0;
    double best_dist2 = std::numeric_limits<double>::max();
    for (int i = 0; i < n; ++i) {
        const double dx = pd.X(i) - point.x();
        const double dy = pd.Y(i) - point.y();
        const double dz = pd.Z(i) - point.z();
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_dist2) {
            best_dist2 = d2;
            best_s = pd.s(i);
        }
    }
    const double total_len = spline.getLength_3D();
    const double ds = total_len / (n - 1);
    double lo = std::max(0.0, best_s - ds);
    double hi = std::min(total_len, best_s + ds);
    const double gr = 0.6180339887;
    for (int iter = 0; iter < 20; ++iter) {
        const double s1 = hi - gr * (hi - lo);
        const double s2 = lo + gr * (hi - lo);
        const double d1 = (spline.getPosition_3D(s1) - point).squaredNorm();
        const double d2 = (spline.getPosition_3D(s2) - point).squaredNorm();
        if (d1 < d2) hi = s2; else lo = s1;
    }
    return 0.5 * (lo + hi);
}

struct A3Config {
    bool   use_composite_score = true;   // false -> 退化为原版纯最大体积选优
    double time_threshold      = 0.50;   // 候选路径时间放宽阈值 (s)，原版固定为 0.20 s
    int    max_candidates      = 5;      // 并行生成走廊的最大候选条数（受线程池上限约束）

    // 多准则综合评分权重
    double w_vol               = 0.35;   // 归一化总走廊体积权重
    double w_minr              = 0.40;   // 归一化瓶颈最小内切半径权重
    double w_time              = 0.15;   // 归一化时间增量惩罚权重
    double w_hyst              = 0.10;   // 跨重规划周期拓扑一致性奖励权重

    double sigma_hyst          = 1.00;   // 拓扑高斯相似度带宽 (m)
    double min_safe_r          = 0.25;   // 瓶颈安全半径软保护阈值 (m)
    double bottleneck_penalty  = 0.35;   // 存在宽敞替代方案时对窄缝候选的平滑罚系数
    double switch_detect_dist  = 1.20;   // 判定发生拓扑跳变的平均侧向距离阈值 (m)

    static A3Config fromMode(const std::string& mode) {
        A3Config cfg;
        if (mode == "baseline") {
            cfg.use_composite_score = false;
            cfg.time_threshold      = 0.20;
            cfg.w_vol               = 1.0;
            cfg.w_minr              = 0.0;
            cfg.w_time              = 0.0;
            cfg.w_hyst              = 0.0;
            cfg.bottleneck_penalty  = 0.0;
        } else if (mode == "bottleneck" || mode == "a3_bottleneck") {
            // 消融 1：仅启用体积 + 瓶颈半径 + 时间综合选优，关闭拓扑迟滞项
            cfg.use_composite_score = true;
            cfg.time_threshold      = 0.50;
            cfg.w_vol               = 0.35;
            cfg.w_minr              = 0.45;
            cfg.w_time              = 0.20;
            cfg.w_hyst              = 0.0;
            cfg.bottleneck_penalty  = 0.35;
        } else if (mode == "hysteresis" || mode == "a3_hysteresis") {
            // 消融 2：仅启用体积 + 时间 + 拓扑迟滞项，关闭瓶颈半径项
            cfg.use_composite_score = true;
            cfg.time_threshold      = 0.50;
            cfg.w_vol               = 0.70;
            cfg.w_minr              = 0.0;
            cfg.w_time              = 0.15;
            cfg.w_hyst              = 0.15;
            cfg.bottleneck_penalty  = 0.0;
        } else {
            // 完整创新点 A3 ("full" / "a3_full")
            cfg.use_composite_score = true;
            cfg.time_threshold      = 0.50;
            cfg.w_vol               = 0.35;
            cfg.w_minr              = 0.40;
            cfg.w_time              = 0.15;
            cfg.w_hyst              = 0.10;
            cfg.bottleneck_penalty  = 0.35;
        }
        return cfg;
    }
};

struct CandidateMetrics {
    int    orig_idx    = -1;     // 在 TopoPRM 样条列表中的原始索引
    bool   success     = false;  // 走廊生成是否成功
    double socp_time   = 0.0;    // SOCP 参考最小飞行时间 (s)
    double volume      = 0.0;    // 走廊总体积 (m^3)
    double min_r       = 0.0;    // 走廊沿程最小内切半径（瓶颈指标, m）
    double avg_r       = 0.0;    // 走廊沿程平均内切半径 (m)
    double topo_dist   = 0.0;    // 与上一周期激活路径的重合段平均距离 (m)
    double hyst_sim    = 0.0;    // 拓扑一致性相似度 H_i in [0, 1]
    double score       = -1e9;   // 最终综合评分
};

struct SelectionDecision {
    int    best_local_idx   = -1;     // 选中的候选下标（在传入的 candidates 数组中）
    int    n_valid          = 0;      // 有效候选走廊个数
    double selected_score   = 0.0;
    double selected_vol     = 0.0;
    double selected_min_r   = 0.0;
    double selected_avg_r   = 0.0;
    double selected_time    = 0.0;
    double selected_topo_d  = 0.0;
    bool   topo_switched    = false;  // 相对上一周期是否发生了显著拓扑切换
};

/**
 * @brief 按时间阈值筛选并按飞行时间升序截断至 max_candidates 条候选路径
 *
 * 与原版直接丢弃超出 MaxPathN 的整轮规划不同，A3 始终保留最快的 max_candidates 条
 * 拓扑路径进入并行走廊生成，避免放宽 time_threshold 后触发硬失败。
 */
inline std::vector<int> filterCandidatesByTime(const std::vector<double>& total_times,
                                               const std::vector<bool>& socp_valid,
                                               const A3Config& cfg) {
    double min_t = 1e9;
    for (size_t i = 0; i < total_times.size(); ++i) {
        if (socp_valid[i] && total_times[i] > 1e-6) {
            min_t = std::min(min_t, total_times[i]);
        }
    }
    if (min_t >= 1e8) return {};

    std::vector<int> idx_list;
    for (size_t i = 0; i < total_times.size(); ++i) {
        if (socp_valid[i] && total_times[i] > 1e-6
            && total_times[i] <= min_t + cfg.time_threshold) {
            idx_list.push_back(static_cast<int>(i));
        }
    }

    // 按 SOCP 时间升序排序，优先保留最快的 max_candidates 条拓扑
    std::sort(idx_list.begin(), idx_list.end(), [&](int a, int b) {
        return total_times[a] < total_times[b];
    });
    if (static_cast<int>(idx_list.size()) > cfg.max_candidates) {
        idx_list.resize(cfg.max_candidates);
    }
    return idx_list;
}

/**
 * @brief 计算候选样条与上一周期激活样条在重合航段上的平均空间距离
 */
inline double computeTopoDistance(const ArcLengthSpline& cand_spline,
                                  const ArcLengthSpline& prev_spline) {
    const double l_cand = cand_spline.getLength_3D();
    const double l_prev = prev_spline.getLength_3D();
    if (l_cand < 1e-3 || l_prev < 1e-3) return 0.0;

    // 将候选起点投影至上一周期样条，对齐重合航段起点
    const Eigen::Vector3d p0 = cand_spline.getPosition_3D(0.0);
    const double s0_prev = projectOnSplineA3(prev_spline, p0);
    const double rem_prev = std::max(0.0, l_prev - s0_prev);
    const double l_overlap = std::min(l_cand, rem_prev);
    if (l_overlap < 0.5) {
        // 接近上一段终点时，直接比较前 50% 候选样条到上一段的最近投影距离
        const int K = 8;
        double d_sum = 0.0;
        for (int k = 1; k <= K; ++k) {
            const double sc = l_cand * (0.5 * k / K);
            const Eigen::Vector3d pc = cand_spline.getPosition_3D(sc);
            const double sp = projectOnSplineA3(prev_spline, pc);
            d_sum += (pc - prev_spline.getPosition_3D(sp)).norm();
        }
        return d_sum / K;
    }

    const int K = 10;
    double d_sum = 0.0;
    for (int k = 1; k <= K; ++k) {
        const double frac = static_cast<double>(k) / (K + 1);
        const Eigen::Vector3d pc = cand_spline.getPosition_3D(frac * l_overlap);
        const Eigen::Vector3d pp = prev_spline.getPosition_3D(
            std::min(l_prev, s0_prev + frac * l_overlap));
        d_sum += (pc - pp).norm();
    }
    return d_sum / K;
}

/**
 * @brief 执行 A3 多准则综合选优（或基线最大体积选优）
 */
inline SelectionDecision selectBestCorridor(std::vector<CandidateMetrics>& cands,
                                            const std::vector<ArcLengthSpline>& cand_splines,
                                            const ArcLengthSpline* prev_spline,
                                            bool has_prev_spline,
                                            const A3Config& cfg) {
    SelectionDecision dec;
    double v_max = 0.0, r_max = 0.0, t_min = 1e9;
    bool has_safe_cand = false;

    for (size_t i = 0; i < cands.size(); ++i) {
        if (!cands[i].success || !std::isfinite(cands[i].volume)) continue;
        dec.n_valid++;
        v_max = std::max(v_max, cands[i].volume);
        r_max = std::max(r_max, cands[i].min_r);
        if (cands[i].socp_time > 1e-6) t_min = std::min(t_min, cands[i].socp_time);
        if (cands[i].min_r >= cfg.min_safe_r) has_safe_cand = true;

        if (has_prev_spline && prev_spline != nullptr && i < cand_splines.size()) {
            cands[i].topo_dist = computeTopoDistance(cand_splines[i], *prev_spline);
            const double denom = 2.0 * cfg.sigma_hyst * cfg.sigma_hyst;
            cands[i].hyst_sim = std::exp(-(cands[i].topo_dist * cands[i].topo_dist) / std::max(1e-6, denom));
        } else {
            cands[i].topo_dist = 0.0;
            cands[i].hyst_sim  = 0.0;
        }
    }

    if (dec.n_valid == 0) return dec;

    const double eps = 1e-6;
    double best_score = -1e18;
    int best_i = -1;

    for (size_t i = 0; i < cands.size(); ++i) {
        if (!cands[i].success || !std::isfinite(cands[i].volume)) continue;

        double score = 0.0;
        if (!cfg.use_composite_score) {
            // 基线模式：纯走廊总体积最大
            score = cands[i].volume;
        } else {
            const double norm_v = cands[i].volume / (v_max + eps);
            const double norm_r = cands[i].min_r  / (r_max + eps);
            const double norm_t = (t_min < 1e8)
                ? ((cands[i].socp_time - t_min) / (t_min + eps)) : 0.0;
            const double hyst   = has_prev_spline ? cands[i].hyst_sim : 0.0;

            double pinch_pen = 0.0;
            if (has_safe_cand && cfg.bottleneck_penalty > 0.0 && cands[i].min_r < cfg.min_safe_r) {
                pinch_pen = cfg.bottleneck_penalty * (1.0 - cands[i].min_r / std::max(1e-6, cfg.min_safe_r));
            }

            score = cfg.w_vol * norm_v
                  + cfg.w_minr * norm_r
                  - cfg.w_time * norm_t
                  + cfg.w_hyst * hyst
                  - pinch_pen;
        }

        cands[i].score = score;
        if (score > best_score) {
            best_score = score;
            best_i = static_cast<int>(i);
        }
    }

    if (best_i >= 0) {
        dec.best_local_idx  = best_i;
        dec.selected_score  = cands[best_i].score;
        dec.selected_vol    = cands[best_i].volume;
        dec.selected_min_r  = cands[best_i].min_r;
        dec.selected_avg_r  = cands[best_i].avg_r;
        dec.selected_time   = cands[best_i].socp_time;
        dec.selected_topo_d = cands[best_i].topo_dist;
        dec.topo_switched   = (has_prev_spline && cands[best_i].topo_dist > cfg.switch_detect_dist);
    }
    return dec;
}

}  // namespace topo_selector_a3

#endif  // TOPO_SELECTOR_A3_HPP
