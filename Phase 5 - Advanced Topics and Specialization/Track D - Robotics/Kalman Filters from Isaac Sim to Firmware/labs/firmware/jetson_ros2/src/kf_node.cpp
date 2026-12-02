// ROS 2 (Jazzy) node wrapping the same C filter core used on the ESP32. NOT BUILT IN THIS REPOSITORY.
//
// Subscribes:  imu (sensor_msgs/Imu), joint_states (sensor_msgs/JointState), fix (geometry_msgs/PointStamped)
// Publishes:   kf/odom (nav_msgs/Odometry, with covariance) and wheel_odom (twist from the wheels, for
//              robot_localization so both filters see the same wheel information).
// Time comes from message header stamps; run with use_sim_time:=true when Isaac Sim publishes /clock.
// Messages older than the last processed stamp are counted and dropped: a time-ordered buffer or the
// state-history replay of Lecture 08 is the fix when that counter is not zero.
#include <cmath>
#include <random>
#include <string>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

extern "C" {
#include "kf_core.h"
}

class KfNode : public rclcpp::Node {
 public:
  KfNode() : Node("kf_planar") {
    radius_ = declare_parameter("wheel_radius", 0.033);
    track_ = declare_parameter("track_width", 0.16);
    left_ = declare_parameter("left_joint", std::string("left_wheel_joint"));
    right_ = declare_parameter("right_joint", std::string("right_wheel_joint"));
    const double imu_rate = declare_parameter("imu_rate_hz", 200.0);
    gyro_noise_ = declare_parameter("inject_gyro_noise_std", 0.0);    // Isaac data is ideal: add noise here
    wheel_noise_ = declare_parameter("inject_wheel_noise_std", 0.0);
    rng_.seed(static_cast<unsigned>(declare_parameter("seed", 7)));
    const kf_planar_params_t p{0.5f, 1.0f, 1e-4f, static_cast<float>(1.7e-4 * std::sqrt(imu_rate)),
                               0.0012f, 0.0146f, 0.10f, 13.8155f, 10.8276f, 13.8155f};
    const float x0[KF_N] = {0, 0, 0, 0, 0, 0};
    const float p0[KF_N] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 4e-4f};
    kf_planar_init(&f_, &p, x0, p0);
    const auto qos = rclcpp::SensorDataQoS();
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "imu", qos, [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { on_imu(*m); });
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "joint_states", qos, [this](sensor_msgs::msg::JointState::ConstSharedPtr m) { on_joints(*m); });
    fix_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
        "fix", 10, [this](geometry_msgs::msg::PointStamped::ConstSharedPtr m) { on_fix(*m); });
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("kf/odom", 10);
    wheel_pub_ = create_publisher<nav_msgs::msg::Odometry>("wheel_odom", 10);
  }

 private:
  double noise(double std) { return std > 0.0 ? std::normal_distribution<double>(0.0, std)(rng_) : 0.0; }

  bool advance(const rclcpp::Time &stamp) {
    if (!started_) { last_ = stamp; started_ = true; return true; }
    const double dt = (stamp - last_).seconds();
    if (dt < 0.0) { ++stale_; RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "dropped %lu stale messages", stale_); return false; }
    if (dt > 0.0) kf_planar_predict(&f_, static_cast<float>(dt));
    last_ = stamp;
    return true;
  }

  void on_imu(const sensor_msgs::msg::Imu &m) {
    const rclcpp::Time stamp(m.header.stamp);
    if (!advance(stamp)) return;
    float nis = 0.0f;
    kf_planar_update_gyro(&f_, static_cast<float>(m.angular_velocity.z + noise(gyro_noise_)), &nis);
    publish(stamp);
  }

  void on_joints(const sensor_msgs::msg::JointState &m) {
    int il = -1, ir = -1;
    for (size_t i = 0; i < m.name.size(); ++i) {
      if (m.name[i] == left_) il = static_cast<int>(i);
      if (m.name[i] == right_) ir = static_cast<int>(i);
    }
    if (il < 0 || ir < 0 || m.velocity.size() != m.name.size()) return;
    const rclcpp::Time stamp(m.header.stamp);
    if (!advance(stamp)) return;
    const double wl = m.velocity[il] + noise(wheel_noise_), wr = m.velocity[ir] + noise(wheel_noise_);
    const double v = radius_ * (wl + wr) / 2.0, w = radius_ * (wr - wl) / track_;
    float nis = 0.0f;
    kf_planar_update_wheels(&f_, static_cast<float>(v), static_cast<float>(w), &nis);
    nav_msgs::msg::Odometry o;
    o.header.stamp = m.header.stamp;
    o.header.frame_id = "odom";
    o.child_frame_id = "base_link";
    o.twist.twist.linear.x = v;
    o.twist.twist.angular.z = w;
    o.twist.covariance[0] = 0.0012 * 0.0012;
    o.twist.covariance[35] = 0.0146 * 0.0146;
    wheel_pub_->publish(o);
  }

  void on_fix(const geometry_msgs::msg::PointStamped &m) {
    const rclcpp::Time stamp(m.header.stamp);
    if (!advance(stamp)) return;
    float nis = 0.0f;
    kf_planar_update_fix(&f_, static_cast<float>(m.point.x), static_cast<float>(m.point.y), &nis);
  }

  void publish(const rclcpp::Time &stamp) {
    nav_msgs::msg::Odometry o;
    o.header.stamp = stamp;
    o.header.frame_id = "odom";
    o.child_frame_id = "base_link";
    o.pose.pose.position.x = f_.x[0];
    o.pose.pose.position.y = f_.x[1];
    o.pose.pose.orientation.z = std::sin(f_.x[2] / 2.0);
    o.pose.pose.orientation.w = std::cos(f_.x[2] / 2.0);
    o.twist.twist.linear.x = f_.x[3];
    o.twist.twist.angular.z = f_.x[4];
    const float *P = f_.P;                     // 6x6 ROS layout: x, y, z, roll, pitch, yaw
    o.pose.covariance[0] = P[0];
    o.pose.covariance[1] = P[1];
    o.pose.covariance[5] = P[2];
    o.pose.covariance[6] = P[KF_N];
    o.pose.covariance[7] = P[KF_N + 1];
    o.pose.covariance[11] = P[KF_N + 2];
    o.pose.covariance[30] = P[2 * KF_N];
    o.pose.covariance[31] = P[2 * KF_N + 1];
    o.pose.covariance[35] = P[2 * KF_N + 2];
    o.twist.covariance[0] = P[3 * KF_N + 3];
    o.twist.covariance[35] = P[4 * KF_N + 4];
    odom_pub_->publish(o);
  }

  kf_planar_t f_{};
  double radius_{}, track_{}, gyro_noise_{}, wheel_noise_{};
  std::string left_, right_;
  std::mt19937 rng_;
  rclcpp::Time last_;
  bool started_{false};
  unsigned long stale_{0};
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr fix_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_, wheel_pub_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<KfNode>());
  rclcpp::shutdown();
  return 0;
}
