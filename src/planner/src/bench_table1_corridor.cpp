#include <ros/ros.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <string>

#include "map/map.hpp"
#include "map/json.hpp"
#include "ros_interface/ros_interface.hpp"
#include "path_searching/topo_prm.hpp"
#include "cubic_spline/arc_length_spline.hpp"
#include "corridor/corGen.hpp"

static bool findReferencePath(TopologyPRM& topo_prm,
                              const GridMap& gridmap,
                              const Vector3d& start_pos,
                              const Vector3d& goal_pos,
                              std::vector<Eigen::Vector3d>& out_path) {
    std::vector<Eigen::Vector3d> es, ee;
    std::list<GraphNode::Ptr> graph;
    std::vector<std::vector<Eigen::Vector3d>> raw_paths, filtered_paths;

    // 1. Direct full-length query (retry up to 10 times because TopoPRM is randomized)
    for (int attempt = 0; attempt < 10; ++attempt) {
        topo_prm.findTopoPaths(start_pos, goal_pos, es, ee, graph, raw_paths, filtered_paths);
        if (!filtered_paths.empty() && filtered_paths[0].size() >= 2) {
            out_path = filtered_paths[0];
            return true;
        }
    }

    // 2. Fallback for very dense maps: chain start -> mid -> goal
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
    ros::init(argc, argv, "bench_table1_corridor");
    ros::NodeHandle nh("~");

    std::string map_path, density, out_csv, export_vis_json;
    int runs = 10;
    int trial_offset = 0;
    int poly_degree = 3;
    int prune_bins = 15;
    double obstacle_inflation = 0.1;

    nh.param<std::string>("map_file", map_path, "");
    nh.param<std::string>("density", density, "medium");
    nh.param<std::string>("out_csv", out_csv, "table1_corridor.csv");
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
        goal_pos = gridmap.goal_world();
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
    // Decouple point-cloud pruning bins from corridor segment count m so
    // Global (m=1) and Ours (m=6, m=15) receive the exact same obstacle points.
    gen.setDecouplePruneBins(true, prune_bins);

    // Check if CSV needs header
    bool need_header = true;
    {
        std::ifstream fin(out_csv);
        if (fin.good() && fin.peek() != std::ifstream::traits_type::eof()) {
            need_header = false;
        }
    }
    std::ofstream fout(out_csv, std::ios::app);
    if (need_header) {
        fout << "density,method,trial,path_len,com_time_ms,vol,min_r,avg_r,success\n";
    }

    struct MethodSpec {
        std::string name;
        int m_segments;
    };
    std::vector<MethodSpec> methods = {
        {"Global",   1},
        {"Ours_m6",  6},
        {"Ours_m15", 15}
    };

    bool vis_exported = false;
    bool warmed_up = false;

    for (int t = 0; t < runs; ++t) {
        std::vector<Eigen::Vector3d> path;
        if (!findReferencePath(topo_prm, gridmap, start_pos, goal_pos, path)) {
            ROS_WARN("[%s trial %d] Failed to find reference path, skipping.", density.c_str(), t);
            continue;
        }

        ArcLengthSpline spline = buildSpline(path);
        double path_len = spline.getLength_3D();

        // Prepare shared PTF frame & projected point cloud once per trial
        gen.setParams(15, poly_degree);
        auto t_proj0 = std::chrono::steady_clock::now();
        Projection_data shared_proj = gen.prepareBenchmarkData(spline);
        auto t_proj1 = std::chrono::steady_clock::now();
        double proj_ms = std::chrono::duration<double, std::milli>(t_proj1 - t_proj0).count();

        if (!warmed_up) {
            bool dummy = false;
            gen.setParams(6, poly_degree);
            gen.solveOnceTimed(shared_proj, true, dummy);
            warmed_up = true;
        }

        nlohmann::json vis_j;
        bool capture_vis = (!export_vis_json.empty() && !vis_exported);
        if (capture_vis) {
            vis_j["map_file"] = map_path;
            vis_j["density"] = density;
            vis_j["path_len"] = path_len;
            const auto& pd = spline.getPathData();
            std::vector<std::vector<double>> ref_pts;
            for (int i = 0; i < pd.n_points; i += std::max(1, pd.n_points / 120)) {
                Eigen::Vector3d p = spline.getPosition_3D(pd.s(i));
                ref_pts.push_back({p.x(), p.y(), p.z()});
            }
            vis_j["ref_path"] = ref_pts;
            vis_j["corridors"] = nlohmann::json::object();
        }

        for (const auto& ms : methods) {
            gen.setParams(ms.m_segments, poly_degree);
            bool ok = false;
            double solve_ms = gen.solveOnceTimed(shared_proj, true, ok);
            double total_ms = proj_ms + solve_ms;

            double vol = 0.0, min_r = 0.0, avg_r = 0.0;
            if (ok) {
                gen.evaluateCorridorMetrics(gen.coeffs_, vol, min_r, avg_r);
            }

            fout << density << "," << ms.name << "," << (trial_offset + t) << ","
                 << std::fixed << std::setprecision(4)
                 << path_len << "," << total_ms << ","
                 << vol << "," << min_r << "," << avg_r << ","
                 << (ok ? 1 : 0) << "\n";

            ROS_INFO("[%s t=%d] %-8s | len=%.1fm time=%.2fms (solve=%.2fms) vol=%.2fm3 minR=%.3fm avgR=%.3fm ok=%d",
                     density.c_str(), trial_offset + t, ms.name.c_str(),
                     path_len, total_ms, solve_ms, vol, min_r, avg_r, ok ? 1 : 0);

            if (capture_vis && ok) {
                CorridorVisualization vis = gen.cor_vis(gen.coeffs_, "PTF");
                nlohmann::json rings = nlohmann::json::array();
                int step = std::max(1, (int)vis.ellipse_pts_world.size() / 60);
                for (size_t i = 0; i < vis.ellipse_pts_world.size(); i += step) {
                    nlohmann::json ring = nlohmann::json::array();
                    for (const auto& pt : vis.ellipse_pts_world[i]) {
                        ring.push_back({pt.x(), pt.y(), pt.z()});
                    }
                    rings.push_back(ring);
                }
                vis_j["corridors"][ms.name] = {
                    {"vol", vol}, {"min_r", min_r}, {"avg_r", avg_r},
                    {"com_time_ms", total_ms}, {"rings", rings}
                };
            }
        }

        if (capture_vis && vis_j["corridors"].contains("Global") && vis_j["corridors"].contains("Ours_m15")) {
            std::ofstream vout(export_vis_json);
            vout << vis_j.dump(2);
            vout.close();
            vis_exported = true;
            ROS_INFO("Exported Fig. 4(a) corridor visualization data to: %s", export_vis_json.c_str());
        }
    }

    fout.close();
    ROS_INFO("Finished Table I benchmark for density=%s -> %s", density.c_str(), out_csv.c_str());
    return 0;
}
