/**
 * @file bench_a2_corridor.cpp
 * @brief 创新点 A2（对数行列式体积目标 + 间隙引导热初始化）静态配对对比与消融实验程序
 *
 * 实验设计：
 *   在同一参考样条与同一投影点云（Projection_data）下，严格配对对比 4 组方法：
 *     1. Baseline  : 原版 Trace(E) 目标 + 常数冷启动
 *     2. A2_Init   : 原版 Trace(E) 目标 + 局部间隙引导热初始化（单变量验证收敛加速）
 *     3. A2_LogDet : 对数行列式体积代理目标 + 尺度归一化 + 常数冷启动（单变量验证体积提升）
 *     4. A2_Full   : 对数行列式体积代理目标 + 局部间隙引导热初始化（完整创新方法）
 *   同时覆盖 m = 6 与 m = 15 两种分段配置，输出详细指标 CSV 与俯视走廊可视化 JSON。
 */

#include <ros/ros.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "map/map.hpp"
#include "map/json.hpp"
#include "ros_interface/ros_interface.hpp"
#include "path_searching/topo_prm.hpp"
#include "cubic_spline/arc_length_spline.hpp"
#include "corridor/corGen.hpp"
#include "corridor/corridor_lbfgs_a2.hpp"

// 参考路径搜索（与 Table I 基准保持一致：直接全长搜索，高密场景失败时采用中点拼接回退）
static bool findReferencePath(TopologyPRM& topo_prm,
                              const GridMap& gridmap,
                              const Vector3d& start_pos,
                              const Vector3d& goal_pos,
                              std::vector<Eigen::Vector3d>& out_path) {
    std::vector<Eigen::Vector3d> es, ee;
    std::list<GraphNode::Ptr> graph;
    std::vector<std::vector<Eigen::Vector3d>> raw_paths, filtered_paths;

    for (int attempt = 0; attempt < 10; ++attempt) {
        topo_prm.findTopoPaths(start_pos, goal_pos, es, ee, graph, raw_paths, filtered_paths);
        if (!filtered_paths.empty() && filtered_paths[0].size() >= 2) {
            out_path = filtered_paths[0];
            return true;
        }
    }

    Vector3d map_size = gridmap.size();
    Vector3d map_origin(-map_size(0) / 2.0, -map_size(1) / 2.0, -0.01);
    Vector3d mid_base = 0.5 * (start_pos + goal_pos);

    std::vector<Vector3d> mid_candidates = {
        mid_base,
        mid_base + Vector3d(0.0,  0.5, 0.0),
        mid_base + Vector3d(0.0, -0.5, 0.0),
        mid_base + Vector3d(0.0,  1.2, 0.0),
        mid_base + Vector3d(0.0, -1.2, 0.0),
        mid_base + Vector3d(1.0,  0.0, 0.0),
        mid_base + Vector3d(-1.0, 0.0, 0.0)
    };

    for (const auto& mid : mid_candidates) {
        Vector3d mid_map = mid - map_origin;
        if (!gridmap.check_in_map(mid_map) || gridmap(mid_map)) continue;

        std::vector<Eigen::Vector3d> p1, p2;
        for (int a = 0; a < 8 && p1.empty(); ++a) {
            topo_prm.findTopoPaths(start_pos, mid, es, ee, graph, raw_paths, filtered_paths);
            if (!filtered_paths.empty() && filtered_paths[0].size() >= 2) p1 = filtered_paths[0];
        }
        if (p1.empty()) continue;

        for (int a = 0; a < 8 && p2.empty(); ++a) {
            topo_prm.findTopoPaths(mid, goal_pos, es, ee, graph, raw_paths, filtered_paths);
            if (!filtered_paths.empty() && filtered_paths[0].size() >= 2) p2 = filtered_paths[0];
        }
        if (p2.empty()) continue;

        out_path = p1;
        for (size_t i = 1; i < p2.size(); ++i) out_path.push_back(p2[i]);
        return true;
    }

    return false;
}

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
    ros::init(argc, argv, "bench_a2_corridor");
    ros::NodeHandle nh("~");

    std::string map_path, density, out_csv, export_vis_json;
    int runs = 10;
    int trial_offset = 0;
    int poly_degree = 3;
    int prune_bins = 15;
    double obstacle_inflation = 0.1;

    nh.param<std::string>("map_file", map_path, "");
    nh.param<std::string>("density", density, "medium");
    nh.param<std::string>("out_csv", out_csv, "a2_static_corridor.csv");
    nh.param<std::string>("export_vis_json", export_vis_json, "");
    nh.param("runs", runs, 10);
    nh.param("trial_offset", trial_offset, 0);
    nh.param("poly_degree", poly_degree, 3);
    nh.param("prune_bins", prune_bins, 15);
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

    corGen gen;
    gen.init(nh);
    gen.setCloudMap(global_cloud);
    // 解耦点云分桶与分段数，保证 m=6 与 m=15 接收完全一致的障碍物点云约束
    gen.setDecouplePruneBins(true, prune_bins);

    bool need_header = true;
    {
        std::ifstream fin(out_csv);
        if (fin.good() && fin.peek() != std::ifstream::traits_type::eof()) {
            need_header = false;
        }
    }
    std::ofstream fout(out_csv, std::ios::app);
    if (need_header) {
        fout << "density,m_segments,method,trial,path_len,proj_ms,solve_ms,com_time_ms,"
             << "iters,evals,refine_rounds,vol,min_r,avg_r,viol_cnt,viol_rate,worst_g,success\n";
    }

    struct MethodEntry {
        std::string name;
        std::string mode;
    };
    const std::vector<MethodEntry> methods = {
        {"Baseline",  "baseline"},
        {"A2_Init",   "init"},
        {"A2_LogDet", "logdet"},
        {"A2_Full",   "full"}
    };
    const std::vector<int> seg_list = {6, 15};

    bool vis_exported = false;
    bool warmed_up = false;

    for (int t = 0; t < runs; ++t) {
        std::vector<Eigen::Vector3d> path;
        if (!findReferencePath(topo_prm, gridmap, start_pos, goal_pos, path)) {
            ROS_WARN("[A2 %s trial %d] Failed to find reference path, skipping.", density.c_str(), t);
            continue;
        }

        ArcLengthSpline spline = buildSpline(path);
        const double path_len = spline.getLength_3D();

        // 单次计算共享的 PTF 标架与投影点云
        gen.setParams(15, poly_degree);
        const auto t_proj0 = std::chrono::steady_clock::now();
        Projection_data shared_proj = gen.prepareBenchmarkData(spline);
        const auto t_proj1 = std::chrono::steady_clock::now();
        const double proj_ms = std::chrono::duration<double, std::milli>(t_proj1 - t_proj0).count();

        // 预热内存与指令缓存，消除首次调用冷启动偏差
        if (!warmed_up) {
            corridor_lbfgs_a2::A2SolveStats dummy_st;
            corridor_lbfgs_a2::solveCorridorA2(shared_proj, path_len, 6, poly_degree, 0.1,
                                               corridor_lbfgs_a2::A2Config::fromMode("baseline"),
                                               &dummy_st);
            warmed_up = true;
        }

        nlohmann::json vis_j;
        const bool capture_vis = (!export_vis_json.empty() && !vis_exported);
        if (capture_vis) {
            vis_j["map_file"] = map_path;
            vis_j["density"]  = density;
            vis_j["path_len"] = path_len;
            const auto& pd = spline.getPathData();
            std::vector<std::vector<double>> ref_pts;
            for (int i = 0; i < pd.n_points; i += std::max(1, pd.n_points / 120)) {
                Eigen::Vector3d p = spline.getPosition_3D(pd.s(i));
                ref_pts.push_back({p.x(), p.y(), p.z()});
            }
            vis_j["ref_path"]  = ref_pts;
            vis_j["corridors"] = nlohmann::json::object();
        }

        for (int m_seg : seg_list) {
            gen.setParams(m_seg, poly_degree);

            for (const auto& me : methods) {
                corridor_lbfgs_a2::A2Config cfg = corridor_lbfgs_a2::A2Config::fromMode(me.mode);
                corridor_lbfgs_a2::A2SolveStats st;
                OptimizationResult coeffs = corridor_lbfgs_a2::solveCorridorA2(
                    shared_proj, path_len, m_seg, poly_degree, 0.1, cfg, &st);

                double vol = 0.0, min_r = 0.0, avg_r = 0.0;
                if (coeffs.success) {
                    gen.evaluateCorridorMetrics(coeffs, vol, min_r, avg_r);
                    coeffs.volume = vol;
                }
                const double total_ms = proj_ms + st.solve_ms;
                const double viol_rate = (st.n_all_raw > 0)
                    ? (static_cast<double>(st.n_violated_all) / st.n_all_raw) : 0.0;

                fout << density << "," << m_seg << "," << me.name << "," << (trial_offset + t) << ","
                     << std::fixed << std::setprecision(4)
                     << path_len << "," << proj_ms << "," << st.solve_ms << "," << total_ms << ","
                     << st.total_iters << "," << st.total_evals << "," << st.refine_rounds << ","
                     << vol << "," << min_r << "," << avg_r << ","
                     << st.n_violated_all << "," << viol_rate << "," << st.worst_g_all << ","
                     << (coeffs.success ? 1 : 0) << "\n";

                ROS_INFO("[A2 %s m=%2d t=%d] %-9s | solve=%.2fms iters=%3d vol=%.2fm3 minR=%.3fm avgR=%.3fm viol=%d ok=%d",
                         density.c_str(), m_seg, trial_offset + t, me.name.c_str(),
                         st.solve_ms, st.total_iters, vol, min_r, avg_r, st.n_violated_all,
                         coeffs.success ? 1 : 0);

                // 导出俯视走廊对比数据（m=6 与 m=15 下的 Baseline vs A2_Full）
                if (capture_vis && coeffs.success && (me.name == "Baseline" || me.name == "A2_Full")) {
                    CorridorVisualization vis = gen.cor_vis(coeffs, "PTF");
                    nlohmann::json rings = nlohmann::json::array();
                    const int step = std::max(1, static_cast<int>(vis.ellipse_pts_world.size()) / 60);
                    for (size_t i = 0; i < vis.ellipse_pts_world.size(); i += step) {
                        nlohmann::json ring = nlohmann::json::array();
                        for (const auto& pt : vis.ellipse_pts_world[i]) {
                            ring.push_back({pt.x(), pt.y(), pt.z()});
                        }
                        rings.push_back(ring);
                    }
                    const std::string key = me.name + "_m" + std::to_string(m_seg);
                    vis_j["corridors"][key] = {
                        {"vol", vol}, {"min_r", min_r}, {"avg_r", avg_r},
                        {"solve_ms", st.solve_ms}, {"iters", st.total_iters}, {"rings", rings}
                    };
                }
            }
        }

        if (capture_vis && vis_j["corridors"].contains("Baseline_m15")
            && vis_j["corridors"].contains("A2_Full_m15")) {
            std::ofstream vout(export_vis_json);
            vout << vis_j.dump(2);
            vout.close();
            vis_exported = true;
            ROS_INFO("[A2] Exported corridor visualization JSON -> %s", export_vis_json.c_str());
        }
    }

    fout.close();
    ROS_INFO("[A2] Finished static benchmark for density=%s -> %s", density.c_str(), out_csv.c_str());
    return 0;
}
