#include <ros/ros.h>
#include <fstream>
#include <iostream>
#include <vector>
#include "map/map.hpp"
#include "ros_interface/ros_interface.hpp"
#include "path_searching/topo_prm.hpp"
#include "cubic_spline/arc_length_spline.hpp"
#include "corridor/corGen.hpp"

int main(int argc, char** argv) {
    ros::init(argc, argv, "bench_corridor_time");
    ros::NodeHandle nh("~");

    std::string map_path;
    nh.param<std::string>("map_file", map_path,
        "/home/" + std::string(getenv("USER")) + "/corto_ws/src/planner/src/medium_obstacles.json");
    int repeats = 5;   // 每个点重复求均值，减少抖动
    nh.param("repeats", repeats, 5);

    // 1. 加载地图并生成全局点云
    GridMap gridmap;
    gridmap.read_json_file(map_path);
    gridmap.update_grid_map(0.1, false);
    Vector3d map_size = gridmap.size();
    RosInterface ros_inte(map_size);
    pcl::PointCloud<pcl::PointXYZ> global_cloud = ros_inte.grid_to_cloud(gridmap);

    // 2. 用 TopoPRM 生成一条真实参考样条（固定不变）
    TopologyPRM topo_prm;
    topo_prm.setGridMap(&gridmap);
    topo_prm.init(nh);

    Vector3d map_origin(-map_size(0) / 2.0, -map_size(1) / 2.0, -0.01);
    Vector3d start_pos = Vector3d(1.0, 1.0, 0.5) + map_origin;
    Vector3d goal_pos  = Vector3d(9.0, 5.0, 0.5) + map_origin; // 约 8~9m 局部规划段

    std::vector<Eigen::Vector3d> empty_s, empty_e;
    std::list<GraphNode::Ptr> graph;
    std::vector<std::vector<Eigen::Vector3d>> raw_paths, filtered_paths;
    topo_prm.findTopoPaths(start_pos, goal_pos, empty_s, empty_e, graph, raw_paths, filtered_paths);
    if (filtered_paths.empty()) {
        ROS_ERROR("No topo path found! Adjust start/goal.");
        return 1;
    }

    const auto& path = filtered_paths[0];
    std::vector<Eigen::Vector3d> dense;
    int seg_per_edge = 30;
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        for (int j = 0; j < seg_per_edge; ++j)
            dense.push_back(path[i] + (double(j) / seg_per_edge) * (path[i + 1] - path[i]));
    }
    dense.push_back(path.back());

    ArcLengthSpline spline;
    Eigen::VectorXd X(dense.size()), Y(dense.size()), Z(dense.size());
    for (size_t i = 0; i < dense.size(); ++i) {
        X(i) = dense[i].x(); Y(i) = dense[i].y(); Z(i) = dense[i].z();
    }
    spline.gen3DSpline(X, Y, Z);
    ROS_INFO("Fixed reference spline length: %.2f m", spline.getLength_3D());

    // 3. 初始化 corGen 并预热 MOSEK（消除首次 license 校验带来的耗时尖峰）
    corGen gen;
    gen.init(nh);
    gen.setCloudMap(global_cloud);
    gen.setParams(6, 3);
    Projection_data fixed_proj = gen.prepareBenchmarkData(spline);
    bool dummy_ok = false;
    gen.solveOnceTimed(fixed_proj, false, dummy_ok); // MOSEK 预热
    gen.solveOnceTimed(fixed_proj, true,  dummy_ok); // L-BFGS 预热

    auto runAvg = [&](int m, int deg, bool use_lbfgs) {
        gen.setParams(m, deg);
        double sum_ms = 0.0;
        int ok_cnt = 0;
        for (int r = 0; r < repeats; ++r) {
            bool ok = false;
            double ms = gen.solveOnceTimed(fixed_proj, use_lbfgs, ok);
            sum_ms += ms;
            if (ok) ok_cnt++;
        }
        return std::make_pair(sum_ms / repeats, ok_cnt);
    };

    // ===== 扫描 1：分段数 m ∈ {1, 5, 10, ..., 50}，固定 poly_degree = 3 =====
    std::ofstream f_seg("bench_segments.csv");
    f_seg << "m,mosek_ms,lbfgs_ms,mosek_ok,lbfgs_ok\n";
    std::vector<int> seg_list = {1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50};
    for (int m : seg_list) {
        auto r_mosek = runAvg(m, 3, false);
        auto r_lbfgs = runAvg(m, 3, true);
        f_seg << m << "," << r_mosek.first << "," << r_lbfgs.first
              << "," << r_mosek.second << "," << r_lbfgs.second << "\n";
        std::cout << "[Seg m=" << m << "] MOSEK: " << r_mosek.first
                  << " ms | L-BFGS: " << r_lbfgs.first << " ms\n";
    }
    f_seg.close();

    // ===== 扫描 2：多项式次数 degree ∈ {3, 5, 10, ..., 50}，固定 m = 6 (n_sweep = 7) =====
    std::ofstream f_deg("bench_degree.csv");
    f_deg << "degree,mosek_ms,lbfgs_ms,mosek_ok,lbfgs_ok\n";
    std::vector<int> deg_list = {3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50};
    for (int deg : deg_list) {
        auto r_mosek = runAvg(6, deg, false);
        auto r_lbfgs = runAvg(6, deg, true);
        f_deg << deg << "," << r_mosek.first << "," << r_lbfgs.first
              << "," << r_mosek.second << "," << r_lbfgs.second << "\n";
        std::cout << "[Deg n=" << deg << "] MOSEK: " << r_mosek.first
                  << " ms | L-BFGS: " << r_lbfgs.first << " ms\n";
    }
    f_deg.close();

    ROS_INFO("Done! Saved bench_segments.csv and bench_degree.csv");
    return 0;
}
