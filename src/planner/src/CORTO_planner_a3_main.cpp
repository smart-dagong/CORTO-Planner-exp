/**
 * @file CORTO_planner_a3_main.cpp
 * @brief 创新点 A3（多准则拓扑走廊选优）闭环飞行对比验证节点
 *        完全独立于原版 CORTO_planner_main.cpp
 *
 * 切换方法：通过 ROS 参数 ~a3_mode 选择：
 *   - baseline   : 原版固定 0.2 s 截断 + 纯总体积最大（argmax Vol）
 *   - bottleneck : 0.5 s 放宽 + 体积/瓶颈最小半径/时间综合选优（无拓扑迟滞）
 *   - hysteresis : 0.5 s 放宽 + 体积/时间/拓扑迟滞综合选优（无瓶颈项）
 *   - full       : 完整 A3（体积 + 瓶颈最小半径 + 时间 + 跨周期拓扑一致性迟滞 + 窄缝软保护）
 *
 * 额外闭环诊断指标（写入 ~summary_csv）：
 *   topo_switches    : 全程重规划中发生显著拓扑跳变（d_topo > 1.2 m）的次数
 *   stitch_rejects   : 因拼接误差超限而丢弃重规划结果的次数
 *   avg_sel_min_r    : 各次规划选中走廊的瓶颈最小半径均值 (m)
 *   avg_sel_vol      : 各次规划选中走廊的总体积均值 (m^3)
 *   path_length      : 实际三维飞行轨迹总长度 (m)
 *   ctrl_smoothness  : 控制量变化率均方根 RMS(||u_k - u_{k-1}||)
 */

#include "map/map.hpp"
#include "ros_interface/ros_interface.hpp"
#include "path_searching/topo_prm.hpp"
#include "cubic_spline/arc_length_spline.hpp"
#include "optimization/ref_traj_opt.hpp"
#include "corridor/corGen.hpp"
#include "corridor/topo_selector_a3.hpp"
#include "nmpc/nominal_nmpc_cor.hpp"
#include "utility/utility.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

enum FSMState { WAIT_TARGET, PLAN_LOCAL, EXEC_TRAJ, GOAL_REACHED };

struct PlanResultA3 {
    ArcLengthSpline spline;
    OptimizationResult coeffs;
    RefTrajOpt ref_traj_opt;
    double spline_t_total = 0.0;
    int pool_id = 0;
    int corridor_idx = 0;
    Eigen::Vector3d stitch_point = Eigen::Vector3d::Zero();
    double replan_ms = 0.0;
    double sel_min_r = 0.0;
    double sel_vol   = 0.0;
    bool   topo_switched = false;
    std::vector<std::vector<Eigen::Vector3d>> viz_paths;
    bool valid = false;
    bool topo_failed = false;
};

static double initProgressTime(const RefTrajOpt& ref_traj, const ArcLengthSpline& spline,
                               const Eigen::Vector3d& pos, double spline_t_total) {
    const double spline_len = spline.getLength_3D();
    if (spline_len <= 0.0) return 0.0;
    const auto& result_t = ref_traj.get_result_t();
    const int t_size = static_cast<int>(result_t.size());
    if (t_size < 2) return 0.0;
    std::vector<double> cum(t_size, 0.0);
    for (int i = 1; i < t_size; ++i) cum[i] = cum[i - 1] + result_t[i];
    const double s_proj = projectOnSpline(spline, pos);
    double t_init = arcLengthToTime(cum, s_proj, spline_len);
    return std::max(0.0, std::min(t_init, spline_t_total));
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "planner_a3");
    ros::NodeHandle nh("~");

    ros::Duration(2.0).sleep();

    std::string map_path;
    nh.getParam("map_file", map_path);
    double MAX_VEL, MAX_ACC;
    nh.param("ref/max_velocity", MAX_VEL, 10.0);
    nh.param("ref/max_acceleration", MAX_ACC, 5.0);
    double MAX_JERK = 100.0;
    bool ref_use_jerk = true;
    int NV = 100;

    // A3 模式与多准则权重参数
    std::string a3_mode = "full";
    nh.param<std::string>("a3_mode", a3_mode, "full");
    topo_selector_a3::A3Config a3_cfg = topo_selector_a3::A3Config::fromMode(a3_mode);
    double pv = 0.0;
    if (nh.getParam("a3/w_vol", pv) && a3_cfg.use_composite_score)  a3_cfg.w_vol = pv;
    if (nh.getParam("a3/w_minr", pv) && a3_cfg.use_composite_score) a3_cfg.w_minr = pv;
    if (nh.getParam("a3/w_time", pv) && a3_cfg.use_composite_score) a3_cfg.w_time = pv;
    if (nh.getParam("a3/w_hyst", pv) && a3_cfg.use_composite_score) a3_cfg.w_hyst = pv;

    double planning_horizon, replan_thresh, emergency_time, goal_tolerance;
    nh.param("planning_horizon", planning_horizon, 14.0);
    nh.param("replan_thresh", replan_thresh, 1.0);
    nh.param("emergency_time", emergency_time, 0.8);
    nh.param("goal_tolerance", goal_tolerance, 0.35);
    bool fix_socp_v2 = true;
    nh.param("fix_socp_v2", fix_socp_v2, true);
    bool use_json_endpoints = true;
    nh.param("use_json_endpoints", use_json_endpoints, true);

    double obstacle_inflation = 0.1;
    nh.param("obstacle_inflation", obstacle_inflation, 0.1);
    double ellipse_axis_max_val = 2.0;
    nh.param("ellipse_axis_max", ellipse_axis_max_val, 2.0);
    double sensing_radius = std::min(ellipse_axis_max_val, 3.0) + 0.5;

    bool auto_exit = false;
    std::string summary_csv = "", traj_csv = "", exp_tag = "a3_run";
    nh.param("auto_exit", auto_exit, false);
    nh.param<std::string>("summary_csv", summary_csv, "");
    nh.param<std::string>("traj_csv", traj_csv, "");
    nh.param<std::string>("exp_tag", exp_tag, "a3_run");

    GridMap gridmap;
    gridmap.read_json_file(map_path);

    gridmap.update_grid_map(0.0, false);
    RosInterface ros_inte(gridmap.size());
    pcl::PointCloud<pcl::PointXYZ> raw_cloud = ros_inte.grid_to_cloud(gridmap);
    pcl::KdTreeFLANN<pcl::PointXYZ> raw_kdtree;
    bool raw_kdtree_ok = !raw_cloud.empty();
    if (raw_kdtree_ok) raw_kdtree.setInputCloud(raw_cloud.makeShared());

    gridmap.update_grid_map(obstacle_inflation, false);
    ROS_INFO("[A3 Planner] mode=%s (wV=%.2f wR=%.2f wT=%.2f wH=%.2f) | map=%s",
             a3_mode.c_str(), a3_cfg.w_vol, a3_cfg.w_minr, a3_cfg.w_time, a3_cfg.w_hyst,
             map_path.c_str());

    const int MaxPathN = 5;
    a3_cfg.max_candidates = MaxPathN;
    std::vector<corGen> corridor_gen(MaxPathN);
    for (auto& gen : corridor_gen) gen.init(nh);
    std::vector<corGen> corridor_gen_bg(MaxPathN);
    for (auto& gen : corridor_gen_bg) gen.init(nh);
    std::vector<corGen>* cor_pools[2] = {&corridor_gen, &corridor_gen_bg};
    int active_cor_pool = 0;

    Vector3d map_size = gridmap.size();
    ros::Duration(2.0).sleep();

    ros_inte.publish_map_surface(gridmap);
    pcl::PointCloud<pcl::PointXYZ> global_cloud = ros_inte.grid_to_cloud(gridmap);
    for (auto& gen : corridor_gen) gen.setCloudMap(global_cloud);
    for (auto& gen : corridor_gen_bg) gen.setCloudMap(global_cloud);
    ros::spinOnce();

    std::unique_ptr<TopologyPRM> topo_prm(new TopologyPRM());
    topo_prm->setGridMap(&gridmap);
    topo_prm->init(nh);

    Vector3d start_pos, launch_goal;
    const Vector3d map_origin(-map_size(0) / 2.0, -map_size(1) / 2.0, -0.01);
    if (use_json_endpoints && gridmap.has_start_goal()) {
        start_pos   = gridmap.start_world();
        launch_goal = gridmap.goal_world();
    } else {
        double sx = 1.0, sy = 1.0, sz = 0.5, gx = 13.0, gy = -3.0, gz = 1.0;
        nh.param("start_pos_x", sx, 1.0);
        nh.param("start_pos_y", sy, 1.0);
        nh.param("start_pos_z", sz, 0.5);
        nh.param("goal_pos_x", gx, 13.0);
        nh.param("goal_pos_y", gy, -3.0);
        nh.param("goal_pos_z", gz, 1.0);
        start_pos   = Vector3d(sx, sy, sz) + map_origin;
        launch_goal = Vector3d(gx, gy, gz) + map_origin;
    }

    ros::spinOnce();

    const double dt = 0.05;
    ros::Rate rate(1.0 / dt);
    const double hover_ratio = 0.6;
    NominalNMPC nmpc(hover_ratio, "LD_SLSQP", 200, dt, nh);
    Eigen::Matrix<double, 3 + NominalQuadDynamic::u_dim_ + 4, 1> cost_w;
    double w_theta = 5.0;
    nh.param("nmpc/w_theta", w_theta, 5.0);
    cost_w << 0.0, 0.0, 0.005,
              0.2, 0.2, 0.2, 0.2,
              60, 100, 10.0,
              w_theta;
    nmpc.set_w(cost_w);

    FSMState fsm_state = WAIT_TARGET;
    Vector3d final_goal = launch_goal;
    bool first_plan = true;

    ArcLengthSpline best_spline;
    int best_corridor_idx = -1;
    OptimizationResult coeffs4NMPC;
    RefTrajOpt best_ref_traj_opt;

    double t_cur = 0.0, total_length = 0.0, spline_t_total = 0.0;
    double kp_progress = 0.5;
    nh.param("nmpc/kp_progress", kp_progress, 0.5);

    std::mutex pending_mutex;
    PlanResultA3 pending_result;
    std::atomic<bool> replan_running{false};
    std::atomic<bool> new_plan_ready{false};

    double replan_latency_ema = 0.05;
    double stitch_tolerance = 1.5;
    nh.param("stitch_tolerance", stitch_tolerance, 1.5);

    Eigen::Matrix<double, NominalQuadDynamic::x_dim_, 1> x0;
    x0 << start_pos(0), start_pos(1), start_pos(2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::Matrix<double, NominalQuadDynamic::u_dim_, 1> u0, prev_u0;
    u0 << 0.0, 0.0, 0.0, hover_ratio;
    prev_u0 = u0;
    Eigen::Matrix<double, NominalNMPC::n_step_, NominalQuadDynamic::u_dim_> U;
    U.setZero();
    for (int k = 0; k < NominalNMPC::n_step_; ++k) U(k, 3) = hover_ratio;
    Eigen::Matrix<double, NominalNMPC::n_step_, NominalQuadDynamic::x_dim_> last_pred_x;
    bool last_pred_x_valid = false, last_nmpc_ok = false;

    ros::Duration(1.0).sleep();
    std::string frame = "PTF";
    nh.param<std::string>("frame", frame, "PTF");

    int replan_count = 0, consecutive_fails = 0;
    const int MAX_CONSECUTIVE_FAILS = 50;

    // 闭环性能与 A3 决策质量统计量
    double sim_flight_time = 0.0;
    double min_clearance = 1e9;
    double speed_sum = 0.0;
    int    speed_cnt = 0;
    double replan_ms_sum = 0.0;
    int    replan_ms_cnt = 0;
    int    topo_switches = 0;
    int    stitch_rejects = 0;
    double sel_min_r_sum = 0.0;
    double sel_vol_sum   = 0.0;
    int    sel_stat_cnt  = 0;
    double du_sq_sum     = 0.0;
    int    du_cnt        = 0;
    bool   reached_goal  = false;
    const double MAX_SIM_TIME = 25.0;

    std::ofstream traj_ofs;
    if (!traj_csv.empty()) {
        traj_ofs.open(traj_csv);
        traj_ofs << "time,speed,clearance,x,y,z\n";
    }

    while (ros::ok()) {
        switch (fsm_state) {
        case WAIT_TARGET: {
            final_goal = launch_goal;
            first_plan = true;
            total_length = 0.0;
            replan_count = 0;
            x0 << start_pos(0), start_pos(1), start_pos(2), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0;
            u0 << 0.0, 0.0, 0.0, hover_ratio;
            prev_u0 = u0;
            U.setZero();
            for (int k = 0; k < NominalNMPC::n_step_; ++k) U(k, 3) = hover_ratio;
            last_pred_x_valid = false;
            last_nmpc_ok = false;
            fsm_state = PLAN_LOCAL;
            break;
        }

        case PLAN_LOCAL: {
            Vector3d plan_start = x0.head<3>();
            Vector3d dir_to_goal = final_goal - plan_start;
            double dist_to_goal = dir_to_goal.norm();
            bool is_last_segment = (dist_to_goal <= planning_horizon * 1.2);
            Vector3d local_goal = is_last_segment ? final_goal
                                 : (plan_start + planning_horizon * dir_to_goal.normalized());

            double v_start_val = first_plan ? 0.0 : Eigen::Vector3d(x0(VX), x0(VY), x0(VZ)).norm();

            std::vector<Eigen::Vector3d> empty_s, empty_e;
            std::list<GraphNode::Ptr> graph;
            std::vector<std::vector<Eigen::Vector3d>> raw_paths, filtered_paths;
            topo_prm->findTopoPaths(plan_start, local_goal, empty_s, empty_e, graph, raw_paths, filtered_paths);
            consecutive_fails = 0;
            ros_inte.visualizeGraphNodes(graph);

            std::vector<std::vector<Eigen::Vector3d>> spline_topo_paths;
            std::vector<ArcLengthSpline> splines;
            for (const auto& group : filtered_paths) {
                if (group.size() < 2) continue;
                std::vector<Eigen::Vector3d> dense_path;
                const int segments_per_edge = 30;
                for (size_t i = 0; i < group.size() - 1; ++i) {
                    for (int j = 0; j < segments_per_edge; ++j) {
                        dense_path.push_back(group[i] + (double(j) / segments_per_edge) * (group[i + 1] - group[i]));
                    }
                }
                dense_path.push_back(group.back());
                ArcLengthSpline spline;
                Eigen::VectorXd X(dense_path.size()), Y(dense_path.size()), Z(dense_path.size());
                for (size_t i = 0; i < dense_path.size(); ++i) {
                    X(i) = dense_path[i].x(); Y(i) = dense_path[i].y(); Z(i) = dense_path[i].z();
                }
                spline.gen3DSpline(X, Y, Z);
                splines.push_back(spline);
                Eigen::VectorXd s_vec; s_vec.setLinSpaced(NV, 0, spline.getLength_3D());
                std::vector<Eigen::Vector3d> sp;
                for (int i = 0; i < NV; ++i) sp.push_back(spline.getPosition_3D(s_vec(i)));
                spline_topo_paths.push_back(sp);
            }

            if (splines.empty()) {
                if (first_plan) { ros_inte.publish_stop(); fsm_state = WAIT_TARGET; }
                else fsm_state = EXEC_TRAJ;
                break;
            }

            std::vector<RefTrajOpt> ref_traj_opts(splines.size());
            std::vector<std::thread> opt_threads;
            const double w1_init = fix_socp_v2
                ? std::min(v_start_val * v_start_val, std::max(0.0, MAX_VEL * MAX_VEL - 1e-3))
                : v_start_val;
            for (size_t i = 0; i < splines.size(); ++i) {
                opt_threads.push_back(std::thread([&ref_traj_opts, i, &splines, MAX_VEL, MAX_ACC, MAX_JERK, NV, w1_init, ref_use_jerk]() {
                    RefTrajOpt r;
                    r.socp_interface(NV, w1_init, 0.0, splines[i], MAX_VEL, MAX_ACC, ref_use_jerk, MAX_JERK);
                    ref_traj_opts[i] = r;
                }));
            }
            for (auto& th : opt_threads) if (th.joinable()) th.join();

            std::vector<double> total_times(splines.size(), 0.0);
            std::vector<bool> socp_ok(splines.size(), false);
            for (size_t i = 0; i < splines.size(); ++i) {
                total_times[i] = ref_traj_opts[i].get_total_time();
                socp_ok[i] = (total_times[i] > 1e-6 && ref_traj_opts[i].get_result_t().size() >= 2);
            }

            std::vector<int> valid_indices = topo_selector_a3::filterCandidatesByTime(total_times, socp_ok, a3_cfg);
            if (valid_indices.empty()) {
                if (first_plan) { ros_inte.publish_stop(); fsm_state = WAIT_TARGET; }
                else fsm_state = EXEC_TRAJ;
                break;
            }

            std::vector<std::vector<Eigen::Vector3d>> filtered_spline_paths;
            std::vector<ArcLengthSpline> cand_splines;
            for (int idx : valid_indices) {
                filtered_spline_paths.push_back(spline_topo_paths[idx]);
                cand_splines.push_back(splines[idx]);
            }

            std::vector<std::thread> corridor_threads;
            std::vector<OptimizationResult> all_coeffs(valid_indices.size());
            std::vector<topo_selector_a3::CandidateMetrics> cands(valid_indices.size());
            for (size_t i = 0; i < valid_indices.size(); ++i) {
                corridor_threads.push_back(std::thread([&, i]() {
                    OptimizationResult c = (frame == "FSF")
                        ? corridor_gen[i].corGenerator(splines[valid_indices[i]])
                        : corridor_gen[i].corGeneratorPTF(splines[valid_indices[i]]);
                    all_coeffs[i] = c;
                    cands[i].orig_idx  = valid_indices[i];
                    cands[i].success   = c.success;
                    cands[i].socp_time = total_times[valid_indices[i]];
                    if (c.success) {
                        corridor_gen[i].evaluateCorridorMetrics(
                            all_coeffs[i], cands[i].volume, cands[i].min_r, cands[i].avg_r);
                        all_coeffs[i].volume = cands[i].volume;
                    }
                }));
            }
            for (auto& th : corridor_threads) if (th.joinable()) th.join();

            auto decision = topo_selector_a3::selectBestCorridor(
                cands, cand_splines, nullptr, false, a3_cfg);
            if (decision.best_local_idx < 0) {
                if (first_plan) { ros_inte.publish_stop(); fsm_state = WAIT_TARGET; }
                else fsm_state = EXEC_TRAJ;
                break;
            }

            best_corridor_idx = decision.best_local_idx;
            best_spline       = splines[valid_indices[best_corridor_idx]];
            coeffs4NMPC       = all_coeffs[best_corridor_idx];
            best_ref_traj_opt = ref_traj_opts[valid_indices[best_corridor_idx]];
            spline_t_total    = best_ref_traj_opt.get_total_time();
            t_cur             = initProgressTime(best_ref_traj_opt, best_spline, x0.head<3>(), spline_t_total);
            active_cor_pool   = 0;
            last_pred_x_valid = false;
            last_nmpc_ok      = false;

            sel_min_r_sum += decision.selected_min_r;
            sel_vol_sum   += decision.selected_vol;
            sel_stat_cnt++;

            first_plan = false;
            replan_count++;

            ros_inte.drawFilterPaths(filtered_spline_paths, 0.1, 0, 1);
            CorridorVisualization corridor_vis = corridor_gen[best_corridor_idx].cor_vis(coeffs4NMPC, frame);
            ros_inte.visualizeCorridorMarkers(corridor_vis);
            fsm_state = EXEC_TRAJ;
            ros::spinOnce();
            break;
        }

        case EXEC_TRAJ: {
            if (new_plan_ready.load()) {
                PlanResultA3 ready_plan;
                {
                    std::lock_guard<std::mutex> lk(pending_mutex);
                    ready_plan = std::move(pending_result);
                    new_plan_ready.store(false);
                }

                if (ready_plan.valid) {
                    replan_ms_sum += ready_plan.replan_ms;
                    replan_ms_cnt++;
                    const double stitch_err = (x0.head<3>() - ready_plan.stitch_point).norm();
                    replan_latency_ema = 0.9 * replan_latency_ema + 0.1 * (ready_plan.replan_ms / 1000.0);
                    replan_latency_ema = std::max(dt, replan_latency_ema);

                    if (stitch_err <= stitch_tolerance) {
                        best_spline       = std::move(ready_plan.spline);
                        coeffs4NMPC       = std::move(ready_plan.coeffs);
                        best_ref_traj_opt = std::move(ready_plan.ref_traj_opt);
                        spline_t_total    = ready_plan.spline_t_total;
                        active_cor_pool   = ready_plan.pool_id;
                        best_corridor_idx = ready_plan.corridor_idx;
                        t_cur = initProgressTime(best_ref_traj_opt, best_spline, x0.head<3>(), spline_t_total);
                        replan_count++;
                        consecutive_fails = 0;

                        if (ready_plan.topo_switched) topo_switches++;
                        sel_min_r_sum += ready_plan.sel_min_r;
                        sel_vol_sum   += ready_plan.sel_vol;
                        sel_stat_cnt++;

                        U.setZero();
                        for (int k = 0; k < NominalNMPC::n_step_; ++k) U(k, 3) = hover_ratio;
                        u0 << 0.0, 0.0, 0.0, hover_ratio;

                        ros_inte.drawFilterPaths(ready_plan.viz_paths, 0.1, 0, 1);
                        corGen& vis_cor = (*cor_pools[active_cor_pool])[best_corridor_idx];
                        CorridorVisualization corridor_vis = vis_cor.cor_vis(coeffs4NMPC, frame);
                        ros_inte.visualizeCorridorMarkers(corridor_vis);
                    } else {
                        stitch_rejects++;
                    }
                } else if (ready_plan.topo_failed) {
                    consecutive_fails++;
                    if (consecutive_fails >= MAX_CONSECUTIVE_FAILS) {
                        fsm_state = GOAL_REACHED;
                        break;
                    }
                }
            }

            const double dist_to_goal = (final_goal - x0.head<3>()).norm();
            if (dist_to_goal < goal_tolerance) {
                reached_goal = true;
                fsm_state = GOAL_REACHED;
                break;
            }

            const double no_replan_dist = std::max(2.0, goal_tolerance * 4.0);
            const bool near_goal = (dist_to_goal < no_replan_dist);
            bool need_replan = false;
            if (!near_goal) {
                if (t_cur > replan_thresh || t_cur > spline_t_total - emergency_time) {
                    need_replan = true;
                }
            }

            if (need_replan && !replan_running.load()) {
                replan_running.store(true);
                int bg_pool_id = 1 - active_cor_pool;

                Vector3d plan_start_pos;
                double snap_v;
                if (last_pred_x_valid && last_nmpc_ok) {
                    const int k_pred = std::min(
                        NominalNMPC::n_step_ - 1,
                        std::max(0, static_cast<int>(std::ceil(replan_latency_ema / dt)) - 1));
                    plan_start_pos = last_pred_x.row(k_pred).head<3>().transpose();
                    snap_v = Eigen::Vector3d(
                        last_pred_x(k_pred, VX), last_pred_x(k_pred, VY), last_pred_x(k_pred, VZ)).norm();
                } else {
                    const Eigen::Vector3d vel(x0(VX), x0(VY), x0(VZ));
                    plan_start_pos = x0.head<3>() + vel * replan_latency_ema;
                    snap_v = vel.norm();
                }

                // 按值快照当前激活样条传入异步线程，保证线程安全
                ArcLengthSpline prev_spline_snapshot = best_spline;
                const bool has_prev_snapshot = !first_plan;

                std::thread([&, plan_start_pos, snap_v, bg_pool_id, prev_spline_snapshot, has_prev_snapshot]() {
                    const auto replan_start = std::chrono::steady_clock::now();
                    Vector3d dir = final_goal - plan_start_pos;
                    double d2g = dir.norm();
                    bool last_seg = (d2g <= planning_horizon * 1.2);
                    Vector3d local_goal = last_seg ? final_goal
                                        : (plan_start_pos + planning_horizon * dir.normalized());

                    std::vector<Eigen::Vector3d> es, ee;
                    std::list<GraphNode::Ptr> g;
                    std::vector<std::vector<Eigen::Vector3d>> rp, fp;
                    topo_prm->findTopoPaths(plan_start_pos, local_goal, es, ee, g, rp, fp);

                    std::vector<std::vector<Eigen::Vector3d>> sp_paths;
                    std::vector<ArcLengthSpline> sp_splines;
                    for (const auto& group : fp) {
                        if (group.size() < 2) continue;
                        std::vector<Eigen::Vector3d> dense;
                        const int seg = 30;
                        for (size_t i = 0; i < group.size() - 1; ++i) {
                            for (int j = 0; j < seg; ++j) {
                                dense.push_back(group[i] + (double(j) / seg) * (group[i + 1] - group[i]));
                            }
                        }
                        dense.push_back(group.back());
                        ArcLengthSpline sp;
                        Eigen::VectorXd X(dense.size()), Y(dense.size()), Z(dense.size());
                        for (size_t i = 0; i < dense.size(); ++i) {
                            X(i) = dense[i].x(); Y(i) = dense[i].y(); Z(i) = dense[i].z();
                        }
                        sp.gen3DSpline(X, Y, Z);
                        sp_splines.push_back(sp);
                        Eigen::VectorXd sv; sv.setLinSpaced(NV, 0, sp.getLength_3D());
                        std::vector<Eigen::Vector3d> sp_path;
                        for (int i = 0; i < NV; ++i) sp_path.push_back(sp.getPosition_3D(sv(i)));
                        sp_paths.push_back(sp_path);
                    }

                    if (sp_splines.empty()) {
                        PlanResultA3 res; res.valid = false;
                        { std::lock_guard<std::mutex> lk(pending_mutex); pending_result = std::move(res); }
                        new_plan_ready.store(true); replan_running.store(false); return;
                    }

                    std::vector<RefTrajOpt> rtos(sp_splines.size());
                    const double w1_snap = fix_socp_v2
                        ? std::min(snap_v * snap_v, std::max(0.0, MAX_VEL * MAX_VEL - 1e-3))
                        : snap_v;
                    std::vector<std::thread> ot;
                    for (size_t i = 0; i < sp_splines.size(); ++i) {
                        ot.push_back(std::thread([&rtos, i, &sp_splines, MAX_VEL, MAX_ACC, MAX_JERK, NV, w1_snap, ref_use_jerk]() {
                            RefTrajOpt r;
                            r.socp_interface(NV, w1_snap, 0.0, sp_splines[i], MAX_VEL, MAX_ACC, ref_use_jerk, MAX_JERK);
                            rtos[i] = r;
                        }));
                    }
                    for (auto& th : ot) if (th.joinable()) th.join();

                    std::vector<double> ttimes(sp_splines.size(), 0.0);
                    std::vector<bool> socp_ok(sp_splines.size(), false);
                    for (size_t i = 0; i < sp_splines.size(); ++i) {
                        ttimes[i] = rtos[i].get_total_time();
                        socp_ok[i] = (ttimes[i] > 1e-6 && rtos[i].get_result_t().size() >= 2);
                    }

                    std::vector<int> vidx = topo_selector_a3::filterCandidatesByTime(ttimes, socp_ok, a3_cfg);
                    if (vidx.empty()) {
                        PlanResultA3 res; res.valid = false;
                        { std::lock_guard<std::mutex> lk(pending_mutex); pending_result = std::move(res); }
                        new_plan_ready.store(true); replan_running.store(false); return;
                    }

                    std::vector<std::vector<Eigen::Vector3d>> filt_paths;
                    std::vector<ArcLengthSpline> cand_splines;
                    for (int idx : vidx) {
                        filt_paths.push_back(sp_paths[idx]);
                        cand_splines.push_back(sp_splines[idx]);
                    }

                    auto& bg_cor = *cor_pools[bg_pool_id];
                    std::vector<std::thread> ct;
                    std::vector<OptimizationResult> ac(vidx.size());
                    std::vector<topo_selector_a3::CandidateMetrics> cands(vidx.size());
                    for (size_t i = 0; i < vidx.size(); ++i) {
                        ct.push_back(std::thread([&, i]() {
                            ac[i] = (frame == "FSF")
                                ? bg_cor[i].corGenerator(sp_splines[vidx[i]])
                                : bg_cor[i].corGeneratorPTF(sp_splines[vidx[i]]);
                            cands[i].orig_idx  = vidx[i];
                            cands[i].success   = ac[i].success;
                            cands[i].socp_time = ttimes[vidx[i]];
                            if (ac[i].success) {
                                bg_cor[i].evaluateCorridorMetrics(
                                    ac[i], cands[i].volume, cands[i].min_r, cands[i].avg_r);
                                ac[i].volume = cands[i].volume;
                            }
                        }));
                    }
                    for (auto& th : ct) if (th.joinable()) th.join();

                    auto decision = topo_selector_a3::selectBestCorridor(
                        cands, cand_splines, &prev_spline_snapshot, has_prev_snapshot, a3_cfg);
                    if (decision.best_local_idx < 0) {
                        PlanResultA3 res; res.valid = false;
                        { std::lock_guard<std::mutex> lk(pending_mutex); pending_result = std::move(res); }
                        new_plan_ready.store(true); replan_running.store(false); return;
                    }

                    const int best_idx = decision.best_local_idx;
                    PlanResultA3 res;
                    res.valid          = true;
                    res.spline         = sp_splines[vidx[best_idx]];
                    res.coeffs         = ac[best_idx];
                    res.ref_traj_opt   = rtos[vidx[best_idx]];
                    res.spline_t_total = res.ref_traj_opt.get_total_time();
                    res.pool_id        = bg_pool_id;
                    res.corridor_idx   = best_idx;
                    res.stitch_point   = plan_start_pos;
                    res.replan_ms      = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - replan_start).count();
                    res.sel_min_r      = decision.selected_min_r;
                    res.sel_vol        = decision.selected_vol;
                    res.topo_switched  = decision.topo_switched;
                    res.viz_paths      = std::move(filt_paths);

                    { std::lock_guard<std::mutex> lk(pending_mutex); pending_result = std::move(res); }
                    new_plan_ready.store(true);
                    replan_running.store(false);
                }).detach();
            }

            corGen& active_corridor = (*cor_pools[active_cor_pool])[best_corridor_idx];
            Eigen::Matrix<double, NominalNMPC::n_step_, NominalQuadDynamic::x_dim_> pred_x;
            InitData4NMPC Init_data_nmpc;
            Pre4NMPC_Robust(Init_data_nmpc, best_ref_traj_opt.get_result_t(), NominalNMPC::n_step_, dt,
                            best_spline, active_corridor, coeffs4NMPC, t_cur, spline_t_total, frame);

            if (Init_data_nmpc.ref_data.ref_pos.empty()) {
                Eigen::Matrix<double, NominalQuadDynamic::x_dim_, 1> sim_x1;
                sim_x1.setZero();
                nmpc.quad_dynamic_.rk4_func(x0, u0, dt, sim_x1);
                total_length += (sim_x1.head<3>() - x0.head<3>()).norm();
                x0 = sim_x1;
                ros::spinOnce();
                break;
            }

            Init_data_nmpc.ref_data.TerminalPos = final_goal;
            nmpc.set_ref_data(Init_data_nmpc.ref_data);

            const int nmpc_result = nmpc.solve(x0, u0, U, pred_x);
            last_nmpc_ok = (nmpc_result > 0);
            if (last_nmpc_ok) {
                last_pred_x = pred_x;
                last_pred_x_valid = true;
                std::vector<Eigen::Vector3d> nmpc_traj;
                for (int i = 0; i < nmpc.n_step_; ++i) {
                    nmpc_traj.push_back(Eigen::Vector3d(pred_x(i, 0), pred_x(i, 1), pred_x(i, 2)));
                }
                ros_inte.publish_predict_traj(nmpc_traj);
                if (NominalNMPC::n_step_ > 1) {
                    U.topRows(NominalNMPC::n_step_ - 1) = U.bottomRows(NominalNMPC::n_step_ - 1);
                    U.row(NominalNMPC::n_step_ - 1) = U.row(NominalNMPC::n_step_ - 2);
                }
                u0 = U.row(0).transpose();
            } else {
                U.setZero();
                for (int k = 0; k < NominalNMPC::n_step_; ++k) U(k, 3) = hover_ratio;
                u0 << 0.0, 0.0, 0.0, hover_ratio;
            }

            // 累计控制输入变化率指标
            du_sq_sum += (u0 - prev_u0).squaredNorm();
            du_cnt++;
            prev_u0 = u0;

            Eigen::Matrix<double, NominalQuadDynamic::x_dim_, 1> sim_x1;
            sim_x1.setZero();
            nmpc.quad_dynamic_.rk4_func(x0, u0, dt, sim_x1);
            total_length += (sim_x1.head<3>() - x0.head<3>()).norm();
            x0 = sim_x1;

            const double s_actual = projectOnSpline(best_spline, x0.head<3>());
            const double t_actual = arcLengthToTime(Init_data_nmpc.cumulative_times,
                                                    s_actual, Init_data_nmpc.spline_len);
            const double t_cur_new = t_cur + dt + kp_progress * (t_actual - t_cur);
            t_cur = std::max(t_cur, std::min(t_cur_new, spline_t_total));

            Eigen::Vector4d q(x0(QX), x0(QY), x0(QZ), x0(QW));
            Eigen::Vector3d vel(x0(VX), x0(VY), x0(VZ));
            ros_inte.publish_pose(x0.head<3>(), q);
            ros_inte.publish_vel(vel, q);
            ros_inte.publish_odom(x0.head<3>(), q, vel);
            ros_inte.publish_control(u0);

            sim_flight_time += dt;
            const double spd = vel.norm();
            speed_sum += spd;
            speed_cnt++;

            double cur_clr = 1e9;
            if (raw_kdtree_ok) {
                pcl::PointXYZ qpt(x0(PX), x0(PY), x0(PZ));
                std::vector<int> idx(1);
                std::vector<float> d2(1);
                if (raw_kdtree.nearestKSearch(qpt, 1, idx, d2) > 0) {
                    cur_clr = std::sqrt(d2[0]);
                    min_clearance = std::min(min_clearance, cur_clr);
                }
            }
            if (traj_ofs.is_open()) {
                traj_ofs << std::fixed << std::setprecision(4)
                         << sim_flight_time << "," << spd << "," << cur_clr << ","
                         << x0(PX) << "," << x0(PY) << "," << x0(PZ) << "\n";
            }
            if (sim_flight_time >= MAX_SIM_TIME) {
                fsm_state = GOAL_REACHED;
                break;
            }
            ros::spinOnce();
            break;
        }

        case GOAL_REACHED: {
            ros_inte.publish_stop();
            const double avg_spd      = (speed_cnt > 0)     ? (speed_sum / speed_cnt) : 0.0;
            const double avg_com_ms   = (replan_ms_cnt > 0) ? (replan_ms_sum / replan_ms_cnt) : 0.0;
            const double avg_sel_minr = (sel_stat_cnt > 0)  ? (sel_min_r_sum / sel_stat_cnt) : 0.0;
            const double avg_sel_vol  = (sel_stat_cnt > 0)  ? (sel_vol_sum / sel_stat_cnt) : 0.0;
            const double ctrl_rms     = (du_cnt > 0)        ? std::sqrt(du_sq_sum / du_cnt) : 0.0;

            ROS_INFO("[EXP_A3] tag=%s succ=%d time=%.2fs spd=%.2fm/s clr=%.3fm com=%.2fms sw=%d rej=%d selMinR=%.3fm len=%.2fm duRMS=%.4f",
                     exp_tag.c_str(), reached_goal ? 1 : 0, sim_flight_time, avg_spd,
                     min_clearance, avg_com_ms, topo_switches, stitch_rejects,
                     avg_sel_minr, total_length, ctrl_rms);

            if (!summary_csv.empty()) {
                std::ofstream ofs(summary_csv, std::ios::app);
                ofs << exp_tag << "," << (reached_goal ? 1 : 0) << ","
                    << std::fixed << std::setprecision(4)
                    << sim_flight_time << "," << avg_spd << ","
                    << min_clearance << "," << avg_com_ms << ","
                    << topo_switches << "," << stitch_rejects << ","
                    << avg_sel_minr << "," << avg_sel_vol << ","
                    << total_length << "," << ctrl_rms << "\n";
            }
            if (traj_ofs.is_open()) traj_ofs.close();

            if (auto_exit) {
                ros::shutdown();
                return 0;
            }
            fsm_state = WAIT_TARGET;
            break;
        }
        }
        ros::spinOnce();
        rate.sleep();
    }
    return 0;
}
