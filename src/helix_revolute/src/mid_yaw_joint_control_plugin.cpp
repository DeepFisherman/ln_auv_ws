#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Time.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/Joint.hh>
#include <gazebo/physics/Model.hh>
#include <gazebo/physics/World.hh>

#include <gazebo_ros/node.hpp>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>

namespace gazebo
{
class MidYawJointControlPlugin : public ModelPlugin
{
public:
  MidYawJointControlPlugin() = default;
  ~MidYawJointControlPlugin() override = default;

  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    model_ = model;
    if (!model_)
    {
      gzerr << "[MidYawJointControlPlugin] model pointer is null\n";
      return;
    }

    if (!rclcpp::ok())
    {
      gzerr << "[MidYawJointControlPlugin] ROS2 is not initialized\n";
      return;
    }

    ros_node_ = gazebo_ros::Node::Get(sdf);

    joint_name_ = sdf->Get<std::string>("joint_name", model_->GetName() + std::string("/mid_yaw_joint")).first;
    joint_ = model_->GetJoint(joint_name_);
    if (!joint_)
    {
      gzerr << "[MidYawJointControlPlugin] cannot find joint: " << joint_name_ << "\n";
      return;
    }

    position_topic_ = sdf->Get<std::string>("position_topic", "mid_yaw/position_cmd").first;
    velocity_topic_ = sdf->Get<std::string>("velocity_topic", "mid_yaw/velocity_cmd").first;
    joint_state_topic_ = sdf->Get<std::string>("joint_state_topic", "joint_states").first;
    joint_state_name_ = sdf->Get<std::string>("joint_state_name", joint_name_).first;

    max_abs_position_ = std::max(0.0, sdf->Get<double>("max_abs_position", 0.78539816339).first);
    max_torque_ = std::max(0.0, sdf->Get<double>("max_torque", 20.0).first);
    kp_ = std::max(0.0, sdf->Get<double>("kp", 45.0).first);
    kd_ = std::max(0.0, sdf->Get<double>("kd", 10.0).first);
    velocity_kp_ = std::max(0.0, sdf->Get<double>("velocity_kp", 6.0).first);
    passive_damping_ = std::max(0.0, sdf->Get<double>("passive_damping", 1.8).first);
    command_timeout_sec_ = std::max(0.0, sdf->Get<double>("command_timeout_sec", 0.5).first);
    max_abs_velocity_cmd_ = std::max(0.0, sdf->Get<double>("max_abs_velocity_cmd", 0.6).first);
    max_command_rate_ = std::max(0.0, sdf->Get<double>("max_command_rate", 0.8).first);
    position_deadband_ = std::max(0.0, sdf->Get<double>("position_deadband", 0.01).first);
    soft_limit_margin_ = std::max(0.0, sdf->Get<double>("soft_limit_margin", 0.1).first);
    max_torque_rate_ = std::max(0.0, sdf->Get<double>("max_torque_rate", 8.0).first);
    static_breakaway_torque_ = std::max(0.0, sdf->Get<double>("static_breakaway_torque", 0.0).first);
    enable_reversal_guard_ = sdf->Get<bool>("enable_reversal_guard", true).first;
    reversal_guard_angle_ = std::max(0.0, sdf->Get<double>("reversal_guard_angle", 0.08).first);
    reversal_hold_sec_ = std::max(0.0, sdf->Get<double>("reversal_hold_sec", 0.6).first);

    const double publish_rate_hz = std::max(1e-6, sdf->Get<double>("publish_rate_hz", 50.0).first);
    publish_period_ = 1.0 / publish_rate_hz;

    pos_cmd_ = 0.0;
    vel_cmd_ = 0.0;
    has_vel_cmd_ = false;
    filtered_pos_cmd_ = 0.0;
    filtered_cmd_initialized_ = false;
    last_tau_ = 0.0;
    last_pos_cmd_time_ = ros_node_->now();
    last_vel_cmd_time_ = ros_node_->now();
    last_joint_state_pub_time_ = ros_node_->now();
    reversal_in_progress_ = false;
    reversal_hold_start_ = rclcpp::Time(0, 0, RCL_ROS_TIME);

    pos_sub_ = ros_node_->create_subscription<std_msgs::msg::Float64>(
      position_topic_,
      rclcpp::QoS(10),
      std::bind(&MidYawJointControlPlugin::OnPositionCmd, this, std::placeholders::_1));

    position_topic_alias_ = BuildModelTopicAlias(position_topic_);
    if (position_topic_alias_ != position_topic_)
    {
      pos_sub_alias_ = ros_node_->create_subscription<std_msgs::msg::Float64>(
        position_topic_alias_,
        rclcpp::QoS(10),
        std::bind(&MidYawJointControlPlugin::OnPositionCmd, this, std::placeholders::_1));
    }

    vel_sub_ = ros_node_->create_subscription<std_msgs::msg::Float64>(
      velocity_topic_,
      rclcpp::QoS(10),
      std::bind(&MidYawJointControlPlugin::OnVelocityCmd, this, std::placeholders::_1));

    velocity_topic_alias_ = BuildModelTopicAlias(velocity_topic_);
    if (velocity_topic_alias_ != velocity_topic_)
    {
      vel_sub_alias_ = ros_node_->create_subscription<std_msgs::msg::Float64>(
        velocity_topic_alias_,
        rclcpp::QoS(10),
        std::bind(&MidYawJointControlPlugin::OnVelocityCmd, this, std::placeholders::_1));
    }

    joint_state_pub_ = ros_node_->create_publisher<sensor_msgs::msg::JointState>(
      joint_state_topic_,
      rclcpp::QoS(20));

    last_sim_time_ = model_->GetWorld()->SimTime();
    update_connection_ = event::Events::ConnectWorldUpdateBegin(
      std::bind(&MidYawJointControlPlugin::OnUpdate, this));

    gzmsg << "[MidYawJointControlPlugin] Loaded for joint=" << joint_name_
          << ", topics=" << position_topic_ << " (alias " << position_topic_alias_ << ") and "
          << velocity_topic_ << " (alias " << velocity_topic_alias_ << ")\n";
  }

private:
  std::string BuildModelTopicAlias(const std::string & topic) const
  {
    if (topic.empty())
    {
      return "/" + model_->GetName();
    }
    if (topic.front() == '/')
    {
      return topic;
    }
    const std::string model_prefix = model_->GetName() + "/";
    if (topic.rfind(model_prefix, 0) == 0)
    {
      return "/" + topic;
    }
    return "/" + model_->GetName() + "/" + topic;
  }

  void OnPositionCmd(const std_msgs::msg::Float64::SharedPtr msg)
  {
    if (!msg)
    {
      return;
    }
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    pos_cmd_ = std::clamp(static_cast<double>(msg->data), -max_abs_position_, max_abs_position_);
    last_pos_cmd_time_ = ros_node_->now();
  }

  void OnVelocityCmd(const std_msgs::msg::Float64::SharedPtr msg)
  {
    if (!msg)
    {
      return;
    }
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    vel_cmd_ = static_cast<double>(msg->data);
    has_vel_cmd_ = true;
    last_vel_cmd_time_ = ros_node_->now();
  }

  void OnUpdate()
  {
    if (!joint_ || !ros_node_)
    {
      return;
    }

    const common::Time now_sim = model_->GetWorld()->SimTime();
    const double dt = std::max(1e-4, (now_sim - last_sim_time_).Double());
    last_sim_time_ = now_sim;

    double q_cmd_local = 0.0;
    double w_cmd_local = 0.0;
    bool has_vel_local = false;
    {
      std::lock_guard<std::mutex> lock(cmd_mutex_);
      q_cmd_local = pos_cmd_;
      w_cmd_local = vel_cmd_;
      has_vel_local = has_vel_cmd_;

      const auto now_ros = ros_node_->now();
      if (command_timeout_sec_ > 0.0)
      {
        // Keep last position command persistent; timeout only applies to velocity command.
        if ((now_ros - last_vel_cmd_time_).seconds() > command_timeout_sec_)
        {
          has_vel_local = false;
          w_cmd_local = 0.0;
        }
      }
    }

    const double q = joint_->Position(0);
    const double w = joint_->GetVelocity(0);
    if (!std::isfinite(q) || !std::isfinite(w))
    {
      last_tau_ = 0.0;
      joint_->SetForce(0, 0.0);
      return;
    }

    if (!filtered_cmd_initialized_)
    {
      filtered_pos_cmd_ = std::clamp(q, -max_abs_position_, max_abs_position_);
      filtered_cmd_initialized_ = true;
    }

    if (!std::isfinite(q_cmd_local))
    {
      q_cmd_local = q;
    }
    if (!std::isfinite(filtered_pos_cmd_))
    {
      filtered_pos_cmd_ = q;
    }

    const double requested_q_cmd = q_cmd_local;
    if (enable_reversal_guard_ && !has_vel_local)
    {
      const auto now_guard = ros_node_->now();

      if (!reversal_in_progress_)
      {
        const bool reversing_sign = (requested_q_cmd * filtered_pos_cmd_) < 0.0;
        if (reversing_sign && std::abs(filtered_pos_cmd_) > reversal_guard_angle_)
        {
          reversal_in_progress_ = true;
          reversal_hold_start_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
        }
      }

      if (reversal_in_progress_)
      {
        q_cmd_local = 0.0;
        const bool near_zero_target = std::abs(filtered_pos_cmd_) <= reversal_guard_angle_;
        const bool near_zero_joint = std::abs(q) <= reversal_guard_angle_;
        if (near_zero_target && near_zero_joint)
        {
          if (reversal_hold_start_.nanoseconds() == 0)
          {
            reversal_hold_start_ = now_guard;
          }
          else if ((now_guard - reversal_hold_start_).seconds() >= reversal_hold_sec_)
          {
            reversal_in_progress_ = false;
            reversal_hold_start_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
            q_cmd_local = requested_q_cmd;
          }
        }
        else
        {
          reversal_hold_start_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
        }
      }
    }

    q_cmd_local = std::clamp(q_cmd_local, -max_abs_position_, max_abs_position_);
    const double max_q_step = std::max(0.0, max_command_rate_) * dt;
    const double q_delta = std::clamp(q_cmd_local - filtered_pos_cmd_, -max_q_step, max_q_step);
    filtered_pos_cmd_ += q_delta;

    if (has_vel_local)
    {
      w_cmd_local = std::clamp(w_cmd_local, -max_abs_velocity_cmd_, max_abs_velocity_cmd_);
    }

    double q_err = filtered_pos_cmd_ - q;
    if (!has_vel_local && std::abs(q_err) < position_deadband_)
    {
      q_err = 0.0;
    }
    const double w_ref = has_vel_local ? w_cmd_local : 0.0;

    // PD + optional velocity tracking + passive damping.
    double tau = kp_ * q_err + velocity_kp_ * (w_ref - w) - (kd_ + passive_damping_) * w;
    if (!std::isfinite(tau))
    {
      tau = 0.0;
    }

    // Help the joint overcome static friction when command is small but non-zero.
    if (!has_vel_local && std::abs(q_err) > position_deadband_ && std::abs(tau) < static_breakaway_torque_)
    {
      tau = (q_err >= 0.0) ? static_breakaway_torque_ : -static_breakaway_torque_;
    }

    const double q_abs = std::abs(q);
    if (soft_limit_margin_ > 1e-6)
    {
      const double soft_start = std::max(0.0, max_abs_position_ - soft_limit_margin_);
      if (q_abs > soft_start)
      {
        const bool pushing_outward = (q * tau) > 0.0;
        if (pushing_outward)
        {
          const double soft_scale = std::clamp((max_abs_position_ - q_abs) / soft_limit_margin_, 0.0, 1.0);
          tau *= soft_scale;
        }
      }
    }
    if (q_abs >= max_abs_position_ && (q * tau) > 0.0)
    {
      tau = 0.0;
    }

    if (max_torque_rate_ > 0.0)
    {
      const double max_tau_step = max_torque_rate_ * dt;
      tau = last_tau_ + std::clamp(tau - last_tau_, -max_tau_step, max_tau_step);
    }

    tau = std::clamp(tau, -max_torque_, max_torque_);
    last_tau_ = tau;
    joint_->SetForce(0, tau);

    const auto now_ros = ros_node_->now();
    if ((now_ros - last_joint_state_pub_time_).seconds() >= publish_period_)
    {
      sensor_msgs::msg::JointState js;
      js.header.stamp = now_ros;
      js.name.push_back(joint_state_name_);
      js.position.push_back(q);
      js.velocity.push_back(w);
      js.effort.push_back(tau);
      joint_state_pub_->publish(js);
      last_joint_state_pub_time_ = now_ros;
    }

    (void)dt;
  }

private:
  physics::ModelPtr model_;
  physics::JointPtr joint_;
  event::ConnectionPtr update_connection_;
  gazebo_ros::Node::SharedPtr ros_node_;

  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr pos_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr vel_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr pos_sub_alias_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr vel_sub_alias_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;

  std::string joint_name_;
  std::string position_topic_;
  std::string velocity_topic_;
  std::string position_topic_alias_;
  std::string velocity_topic_alias_;
  std::string joint_state_topic_;
  std::string joint_state_name_;

  std::mutex cmd_mutex_;
  double pos_cmd_ = 0.0;
  double vel_cmd_ = 0.0;
  bool has_vel_cmd_ = false;

  double max_abs_position_ = 0.78539816339;
  double max_torque_ = 20.0;
  double kp_ = 45.0;
  double kd_ = 10.0;
  double velocity_kp_ = 6.0;
  double passive_damping_ = 1.8;
  double command_timeout_sec_ = 0.5;
  double max_abs_velocity_cmd_ = 0.6;
  double max_command_rate_ = 0.8;
  double position_deadband_ = 0.01;
  double soft_limit_margin_ = 0.1;
  double max_torque_rate_ = 8.0;
  double static_breakaway_torque_ = 0.0;
  bool enable_reversal_guard_ = true;
  double reversal_guard_angle_ = 0.08;
  double reversal_hold_sec_ = 0.6;
  bool reversal_in_progress_ = false;
  rclcpp::Time reversal_hold_start_{0, 0, RCL_ROS_TIME};
  double publish_period_ = 0.02;

  double filtered_pos_cmd_ = 0.0;
  bool filtered_cmd_initialized_ = false;
  double last_tau_ = 0.0;

  rclcpp::Time last_pos_cmd_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_vel_cmd_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_joint_state_pub_time_{0, 0, RCL_ROS_TIME};
  common::Time last_sim_time_;
};

GZ_REGISTER_MODEL_PLUGIN(MidYawJointControlPlugin)
}  // namespace gazebo