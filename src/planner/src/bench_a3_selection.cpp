/**
 * @file bench_a3_selection.cpp
 * @brief 创新点 A3（多准则拓扑走廊选优）静态配对决策对比实验程序
 *
 * 实验设计：
 *   在同一地图的同一次 TopoPRM 多拓扑搜索结果与同一批并行生成的候选走廊集合上，
 *   严格配对比较不同选优策略的决策质量：
 *     1. Baseline      : 0.2 s 时间截断 + 纯最大体积 argmax Vol
 *     2. A3_Bottleneck : 0.5 s 候选放宽 + 体积/瓶颈半径/时间综合评分（无迟滞）
 *     3. A3_Full       : 0.5 s 候选放宽 + 完整多准则评分（含瓶颈软保护）
 *   同时输出每次试验中 Baseline 与 A3 决策差异统计及候选路径+走廊对比可视化 JSON。
 */

#include <ros/ros.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "map/map.hpp"
#include "map/json.hpp"
#include "ros_interface/ros_interface.hpp"
#include "path_searching/topo_prm.hpp"
#include "cubic_spline/arc_length_spline.hpp"
#include "optimization/ref_traj_opt.hpp"
#include "corridor/corGen.hpp"
#include "corridor/topo_selector_a3.hpp"

static ArcLengthSpline buildSpline(const std::vector<Eigen::Vector3d>& path) {
    std::vector<Eigen::Vector3d> dense;
    const int seg_per_edge = 30;
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        for (int j = 0; j < seg_per_edge; ++j) {
            dense.push_back(path[i] + (double(j) / seg_per_edge) * (path[i + 1] - path[i]));
        }
    }
    dense.push_back(path.back());

    ArcLengthSpline spline;
    Eigen::VectorXd X(dense.size()), Y(dense.size()), Z(dense.size());
    for (size_t i = 0; i < dense.size(); ++i) {
        X(i) = dense[i].x();
        Y(i) = dense[i].y();
        Z(i) = dense[i].z();
    }
    spline.gen3DSpline(X, Y, Z);
    return spline;
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "bench_a3_selection");
    ros::NodeHandle nh("~");

    std::string map_path, density, out_csv, export_vis_json;
    int runs = 20;
    int trial_offset = 0;
    int n_segments = 6;
    int poly_degree = 3;
    int prune_bins = 10;
    double max_vel = 10.0, max_acc = 5.0, planning_horizon = 14.0;
    double obstacle_inflation = 0.1;

    nh.param<std::string>("map_file", map_path, "");
    nh.param<std::string>("density", density, "medium");
    nh.param<std::string>("out_csv", out_csv, "a3_static_selection.csv");
    nh.param<std::string>("export_vis_json", export_vis_json, "");
    nh.param("runs", runs, 20);
    nh.param("trial_offset", trial_offset, 0);
    nh.param("n_segments", n_segments, 6);
    nh.param("poly_degree", poly_degree, 3);
    nh.param("prune_bins", prune_bins, 10);
    nh.param("max_vel", max_vel, 10.0);
    nh.param("max_acc", max_acc, 5.0);
    nh.param("planning_horizon", planning_horizon, 14.0);
    nh.param("obstacle_inflation", obstacle_inflation, 0.1);

    if (map_path.empty()) {
        ROS_ERROR("Parameter ~map_file is required.");
        return 1;
    }

    GridMap gridmap;
    gridmap.read_json_file(map_path);
    gridmap.update_grid_map(obstacle_inflation, false);

    Vector3d map_size = gridmap.size();
    RosInterface ros_inte(map_size);
    pcl::PointCloud<pcl::PointXYZ> global_cloud = ros_inte.grid_to_cloud(gridmap);

    Vector3d start_pos, goal_pos;
    if (gridmap.has_start_goal()) {
        start_pos = gridmap.start_world();
        goal_pos  = gridmap.goal_world();
    } else {
        Vector3d map_origin(-map_size(0) / 2.0, -map_size(1) / 2.0, -0.01);
        start_pos = Vector3d(2.0, 2.0, 1.2) + map_origin;
        goal_pos  = Vector3d(25.0, 12.0, 1.2) + map_origin;
    }

    TopologyPRM topo_prm;
    topo_prm.setGridMap(&gridmap);
    topo_prm.init(nh);

    const int MaxPathN = 5;
    std::vector<corGen> gens(MaxPathN);
    for (auto& g : gens) {
        g.init(nh);
        g.setCloudMap(global_cloud);
        g.setParams(n_segments, poly_degree);
        g.setDecouplePruneBins(true, prune_bins);
    }

    bool need_header = true;
    {
        std::ifstream fin(out_csv);
        if (fin.good() && fin.peek() != std::ifstream::traits_type::eof()) need_header = false;
    }
    std::ofstream fout(out_csv, std::ios::app);
    if (need_header) {
        fout << "density,trial,n_topo_raw,n_cand_base,n_cand_a3,method,"
             << "sel_vol,sel_min_r,sel_avg_r,sel_socp_time,choice_differs,success\n";
    }

    const int NV = 100;
    const double MAX_JERK = 100.0;
    bool vis_exported = false;

    const topo_selector_a3::A3Config cfg_base = topo_selector_a3::A3Config::fromMode("baseline");
    const topo_selector_a3::A3Config cfg_a3   = topo_selector_a3::A3Config::fromMode("full");

    // 沿起点->终点采局部视界查询，与在线局部重规划几何分布保持一致
    Vector3d dir = goal_pos - start_pos;
    double dist = dir.norm();
    Vector3d query_goal = (dist <= planning_horizon * 1.2)
                        ? goal_pos : (start_pos + planning_horizon * dir.normalized());

    for (int t = 0; t < runs; ++t) {
        std::vector<Eigen::Vector3d> es, ee;
        std::list<GraphNode::Ptr> graph;
        std::vector<std::vector<Eigen::Vector3d>> raw_paths, filtered_paths;

        // 寻找包含多条拓扑路径的典型查询样本
        for (int attempt = 0; attempt < 10; ++attempt) {
            topo_prm.findTopoPaths(start_pos, query_goal, es, ee, graph, raw_paths, filtered_paths);
            if (filtered_paths.size() >= 2) break;
        }
        if (filtered_paths.empty()) {
            ROS_WARN("[A3 %s t=%d] No topo path found, skipping.", density.c_str(), t);
            continue;
        }

        std::vector<ArcLengthSpline> splines;
        for (const auto& grp : filtered_paths) {
            if (grp.size() >= 2) splines.push_back(buildSpline(grp));
        }
        if (splines.empty()) continue;

        // 对全部候选拓扑并行求解 SOCP 最小时间
        std::vector<RefTrajOpt> rtos(splines.size());
        std::vector<std::thread> ot;
        for (size_t i = 0; i < splines.size(); ++i) {
            ot.push_back(std::thread([&, i]() {
                RefTrajOpt r;
                r.socp_interface(NV, 0.0, 0.0, splines[i], max_vel, max_acc, true, MAX_JERK);
                rtos[i] = r;
            }));
        }
        for (auto& th : ot) if (th.joinable()) th.join();

        std::vector<double> ttimes(splines.size(), 0.0);
        std::vector<bool> socp_ok(splines.size(), false);
        for (size_t i = 0; i < splines.size(); ++i) {
            ttimes[i] = rtos[i].get_total_time();
            socp_ok[i] = (ttimes[i] > 1e-6 && rtos[i].get_result_t().size() >= 2);
        }

        // A3 候选集合（时间放宽至 0.5 s，取最快前 MaxPathN 条）
        std::vector<int> vidx_a3   = topo_selector_a3::filterCandidatesByTime(ttimes, socp_ok, cfg_a3);
        std::vector<int> vidx_base = topo_selector_a3::filterCandidatesByTime(ttimes, socp_ok, cfg_base);
        if (vidx_a3.empty() || vidx_base.empty()) continue;

        // 为 vidx_a3 集合并行生成走廊（vidx_base 是其子集）
        const size_t nc = vidx_a3.size();
        std::vector<OptimizationResult> ac(nc);
        std::vector<topo_selector_a3::CandidateMetrics> metrics_a3(nc);
        std::vector<ArcLengthSpline> cand_splines_a3(nc);
        std::vector<std::thread> ct;
        for (size_t i = 0; i < nc; ++i) {
            cand_splines_a3[i] = splines[vidx_a3[i]];
            ct.push_back(std::thread([&, i]() {
                ac[i] = gens[i].corGeneratorPTF(splines[vidx_a3[i]]);
                metrics_a3[i].orig_idx  = vidx_a3[i];
                metrics_a3[i].success   = ac[i].success;
                metrics_a3[i].socp_time = ttimes[vidx_a3[i]];
                if (ac[i].success) {
                    gens[i].evaluateCorridorMetrics(ac[i],
                                                    metrics_a3[i].volume,
                                                    metrics_a3[i].min_r,
                                                    metrics_a3[i].avg_r);
                    ac[i].volume = metrics_a3[i].volume;
                }
            }));
        }
        for (auto& th : ct) if (th.joinable()) th.join();

        // 构造 Baseline 子集（仅包含满足 0.2 s 硬阈值的候选）
        std::vector<topo_selector_a3::CandidateMetrics> metrics_base;
        std::vector<ArcLengthSpline> cand_splines_base;
        for (int orig_b : vidx_base) {
            for (size_t i = 0; i < nc; ++i) {
                if (vidx_a3[i] == orig_b) {
                    metrics_base.push_back(metrics_a3[i]);
                    cand_splines_base.push_back(cand_splines_a3[i]);
                    break;
                }
            }
        }

        auto dec_base = topo_selector_a3::selectBestCorridor(
            metrics_base, cand_splines_base, nullptr, false, cfg_base);
        auto dec_a3 = topo_selector_a3::selectBestCorridor(
            metrics_a3, cand_splines_a3, nullptr, false, cfg_a3);

        if (dec_base.best_local_idx < 0 || dec_a3.best_local_idx < 0) continue;

        const int orig_base = metrics_base[dec_base.best_local_idx].orig_idx;
        const int orig_a3   = metrics_a3[dec_a3.best_local_idx].orig_idx;
        const int differs   = (orig_base != orig_a3) ? 1 : 0;

        fout << density << "," << (trial_offset + t) << "," << splines.size() << ","
             << metrics_base.size() << "," << metrics_a3.size() << ",Baseline,"
             << std::fixed << std::setprecision(4)
             << dec_base.selected_vol << "," << dec_base.selected_min_r << ","
             << dec_base.selected_avg_r << "," << dec_base.selected_time << ","
             << differs << ",1\n";

        fout << density << "," << (trial_offset + t) << "," << splines.size() << ","
             << metrics_base.size() << "," << metrics_a3.size() << ",A3_Full,"
             << std::fixed << std::setprecision(4)
             << dec_a3.selected_vol << "," << dec_a3.selected_min_r << ","
             << dec_a3.selected_avg_r << "," << dec_a3.selected_time << ","
             << differs << ",1\n";

        ROS_INFO("[A3 %s t=%2d] topo=%zu cand(B/A3)=%zu/%zu | Base(Vol=%.1f MinR=%.3f T=%.2f) vs A3(Vol=%.1f MinR=%.3f T=%.2f) diff=%d",
                 density.c_str(), trial_offset + t, splines.size(),
                 metrics_base.size(), metrics_a3.size(),
                 dec_base.selected_vol, dec_base.selected_min_r, dec_base.selected_time,
                 dec_a3.selected_vol, dec_a3.selected_min_r, dec_a3.selected_time, differs);

        // 优先导出一条 Baseline 与 A3 做出不同拓扑决策的典型可视化样本
        if (!export_vis_json.empty() && !vis_exported && (differs == 1 || t == runs - 1)) {
            nlohmann::json vj;
            vj["map_file"] = map_path;
            vj["density"]  = density;
            vj["differs"]  = differs;
            vj["chosen_base_idx"] = orig_base;
            vj["chosen_a3_idx"]   = orig_a3;
            vj["candidates"] = nlohmann::json::array();

            for (size_t i = 0; i < nc; ++i) {
                if (!metrics_a3[i].success) continue;
                nlohmann::json cj;
                cj["orig_idx"]  = metrics_a3[i].orig_idx;
                cj["vol"]       = metrics_a3[i].volume;
                cj["min_r"]     = metrics_a3[i].min_r;
                cj["avg_r"]     = metrics_a3[i].avg_r;
                cj["socp_time"] = metrics_a3[i].socp_time;
                cj["score_a3"]  = metrics_a3[i].score;

                const auto& pd = cand_splines_a3[i].getPathData();
                nlohmann::json pts = nlohmann::json::array();
                for (int k = 0; k < pd.n_points; k += std::max(1, pd.n_points / 80)) {
                    Eigen::Vector3d p = cand_splines_a3[i].getPosition_3D(pd.s(k));
                    pts.push_back({p.x(), p.y(), p.z()});
                }
                cj["path"] = pts;

                CorridorVisualization vis = gens[i].cor_vis(ac[i], "PTF");
                nlohmann::json rings = nlohmann::json::array();
                const int step = std::max(1, static_cast<int>(vis.ellipse_pts_world.size()) / 45);
                for (size_t r = 0; r < vis.ellipse_pts_world.size(); r += step) {
                    nlohmann::json ring = nlohmann::json::array();
                    for (const auto& pt : vis.ellipse_pts_world[r]) {
                        ring.push_back({pt.x(), pt.y(), pt.z()});
                    }
                    rings.push_back(ring);
                }
                cj["rings"] = rings;
                vj["candidates"].push_back(cj);
            }
            std::ofstream vout(export_vis_json);
            vout << vj.dump(2);
            vout.close();
            vis_exported = true;
            ROS_INFO("[A3] Exported decision comparison JSON -> %s (differs=%d)",
                     export_vis_json.c_str(), differs);
        }
    }

    fout.close();
    ROS_INFO("[A3] Finished static selection benchmark for density=%s -> %s", density.c_str(), out_csv.c_str());
    return 0;
}
