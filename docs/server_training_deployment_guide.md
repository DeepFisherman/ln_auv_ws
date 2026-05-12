# 服务器环境迁移与 AUV 训练栈部署指南

本文面向把当前本地训练环境迁移到服务器的场景。默认服务器已经具备基础 Python、Miniconda、CUDA 和 cuDNN。

## 先回答你的问题

### 1. 需要重新安装 ROS 2、Gazebo、Plankton 等吗？

不一定，但通常建议在服务器上重新安装或至少重新构建。

如果服务器满足以下条件，很多系统级依赖可以直接复用，或者按相同版本安装：

- 操作系统版本一致，当前仓库是 Ubuntu 20.04 + ROS 2 Foxy。
- CPU 架构一致，当前是 x86_64。
- Gazebo 版本一致，当前脚本和构建结果都指向 Gazebo 11。
- ROS 2 Foxy、gazebo_ros、相关 UUV / Plankton 依赖都能在服务器上找到。

如果服务器和本机在以下任一方面不一致，建议不要直接拷贝现成的二进制 install 空间，而是重新安装并编译：

- Ubuntu 版本不同。
- ROS 发行版不同。
- Gazebo 主版本不同。
- Python 版本不同。
- 关键系统库版本不同，尤其是 `glibc`、`libstdc++`、Gazebo 插件依赖。

### 2. 能否复制 Plankton 工作空间代替重新编译？

可以复制，但只适合“临时快速迁移”或“环境完全一致”的情况，不建议作为长期方案。

更准确地说：

- 如果你复制的是源码工作空间，然后在服务器上 `colcon build`，这是最稳妥的。
- 如果你复制的是已经编译好的 `install/`，在同一台机器、同一套系统库、同一路径下，可能可以直接用。
- 但只要服务器路径、库版本或 ROS/Gazebo 环境有差异，已编译的 Plankton / UUV / Gazebo 插件就很容易因为路径硬编码、ABI 不一致或插件加载失败而出问题。

对于这套 AUV 栈，我建议的原则是：

- `ROS 2 Foxy + Gazebo 11 + Plankton/UUV`：在服务器上准备源码，然后重新编译。
- `Python 训练环境`：可以用 Miniconda 单独迁移，只要依赖版本对齐。
- `模型权重、日志、配置文件`：可以直接复制。

### 3. 是否需要把整个工作空间重新编译？

大概率需要，至少需要重新编译以下内容：

- `helix_revolute`，因为它包含 C++ Gazebo 插件和 launch/URDF。
- `rt_bridge`，因为它是 ROS 2 Python 包，且依赖 ROS 安装空间和本地 Python 解释器。
- `rl_training`，因为训练入口是 Python 包，且通常要和当前安装空间保持一致。
- `ros2_ws` 中的 `Plankton` / `UUV` 相关包，如果服务器上没有与本地完全相同的预编译 install 空间，建议重新编译。

你当前仓库里的启动脚本本身也说明了这一点：

- `scripts/start_training_stack.sh` 固定 `source /opt/ros/foxy/setup.bash`。
- 它还会 `source /home/ln/ros2_ws/install/setup.bash`。
- 最后再 `source /home/ln/code/auv_ws/install/setup.bash`。

这意味着运行时依赖的是“ROS 系统安装 + 另一个 overlay 工作空间 + 当前 AUV 工作空间”的组合，而不是单独一个 Python 项目。

## 先导出环境 requirements

如果你想把当前机器上的环境整理成可迁移的清单，建议分成两部分导出：

- ROS 环境：以 `rosdep` 和系统包为主。
- `auv_env`：以 `pip freeze` 导出的 Python 依赖为主。

### 1. 导出 ROS 环境 requirements

ROS 这边不建议硬做成一个纯 pip requirements 文件。更稳妥的做法是保存两类信息：

- 工作空间源码依赖，交给 `rosdep` 重新安装。
- 本机已手工安装的系统包，作为辅助清单保留。

在当前机器上可以这样导出：

```bash
source /opt/ros/foxy/setup.bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y --rosdistro foxy
apt-mark showmanual > ros_apt_manual.txt
```

### 2. 导出 `auv_env` requirements

先激活 conda 环境，再导出 Python 依赖：

```bash
source /home/ln/Anaconda3/anaconda3/etc/profile.d/conda.sh
conda activate auv_env
python -m pip freeze > auv_env_requirements.txt
conda env export --no-builds > auv_env_export.yml
```

其中：

- `auv_env_requirements.txt` 适合用 `pip install -r` 直接安装。
- `auv_env_export.yml` 适合在服务器上直接重建 conda 环境。

## 推荐迁移策略

### 方案 A：推荐，源码迁移后在服务器重新编译

这是最稳妥、最少踩坑的方式。

1. 在服务器上安装 ROS 2 Foxy 和 Gazebo 11。
2. 准备好 `ros2_ws` 和 `auv_ws` 的源码。
3. 在服务器上用 `colcon build` 重新编译 `ros2_ws`，再编译 `auv_ws`。
4. 用 Miniconda 创建训练环境，安装 SB3、Gymnasium、Torch 等 Python 依赖。
5. 启动仿真栈，再启动训练。

### 方案 B：快速迁移，复制整个已编译工作空间

适合你只是想先快速跑起来，且服务器环境与本机高度一致。

可以复制这些内容：

- `auv_ws/src` 和 `ros2_ws/src`
- `auv_ws/install`、`auv_ws/build`、`auv_ws/log`
- `ros2_ws/install`、`ros2_ws/build`、`ros2_ws/log`
- 训练日志、模型权重、配置文件

但需要注意：

- 这种方式依赖绝对路径，当前配置和脚本中大量使用了 `/home/ln/...`。
- 一旦服务器用户名、路径或挂载点不同，直接复制的 install 空间就可能失效。
- 只要报出插件找不到、Python 包找不到、`ament` 前缀错误、Gazebo 加载失败，通常就要回到“重新编译”方案。

## 服务器端目录建议

建议在服务器上保持和本机相近的目录结构，降低路径问题：

```text
/home/<user>/Anaconda3/anaconda3
/home/<user>/ros2_ws
/home/<user>/code/auv_ws
```

如果你想最大限度减少改脚本工作，最好把路径尽量对齐当前仓库中的硬编码路径。当前脚本里默认使用：

- `/home/ln/code/auv_ws`
- `/home/ln/ros2_ws`
- `/home/ln/Anaconda3/anaconda3`

如果服务器用户名不同，建议优先改脚本中的 `WS_ROOT`、`ROS2_WS`、`CONDA_ROOT`，而不是到处手工改命令。

## 服务器环境搭建步骤

### 1. 安装系统依赖

如果服务器上还没有 ROS 2 Foxy 和 Gazebo 11，需要先装系统依赖。

典型思路如下：

- 安装 ROS 2 Foxy desktop / desktop-full。
- 安装 Gazebo 11、gazebo_ros、gazebo_plugins。
- 安装常见编译工具：`colcon`、`vcstool`、`python3-rosdep`、`python3-colcon-common-extensions`、`build-essential`、`cmake`、`git`。
- 如果要编译 UUV / Plankton，确保它们所需的系统库也存在。

你当前仓库的 C++ Gazebo 插件在编译时直接链接到了系统 Gazebo 库和 ROS Foxy 库，所以系统层必须先就绪。

### 2. 准备源码工作空间

建议保留两个工作空间：

- `ros2_ws`：放 Plankton / UUV / 相关仿真依赖。
- `auv_ws`：放你自己的 `helix_revolute`、`rt_bridge`、`rl_training`。

迁移时优先复制源码，不要只拷贝 `install/`。

如果你已经有一套本机源码，可以直接打包传到服务器，或者用 `rsync` 同步。

### 3. 在服务器上编译 `ros2_ws`

先让系统 ROS 环境可用，再编译外层依赖工作空间。

典型流程：

```bash
source /opt/ros/foxy/setup.bash
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

如果 `Plankton` 是你这套 `ros2_ws` 里的一个源码包，那它应该和其他 UUV 包一起编译，而不是单独手工拷贝一个旧的 `install/` 完事。

如果你已经把 requirements 文件拷到服务器，也可以先按下面顺序安装依赖，再编译：

```bash
sudo apt update
sudo apt install -y python3-rosdep python3-colcon-common-extensions python3-vcstool build-essential cmake git
sudo rosdep init
rosdep update
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y --rosdistro foxy
colcon build --symlink-install
source install/setup.bash
```

### 4. 在服务器上编译 `auv_ws`

然后编译你的训练工作空间：

```bash
source /opt/ros/foxy/setup.bash
source ~/ros2_ws/install/setup.bash
cd ~/code/auv_ws
colcon build --symlink-install
source install/setup.bash
```

如果你改了 `helix_revolute` 的 C++ 插件代码，或者 `rt_bridge` / `rl_training` 的 Python 代码，都要重新编译对应包。

### 5. 创建并配置 Miniconda 环境

服务器已经有 Miniconda 的话，建议单独建一个训练环境，比如 `auv_env`。

如果你已经导出了 `auv_env_export.yml`，可以在服务器上直接创建环境：

```bash
source /home/<user>/Anaconda3/anaconda3/etc/profile.d/conda.sh
conda env create -n auv_env -f auv_env_export.yml
conda activate auv_env
```

如果你导出的是 `auv_env_requirements.txt`，可以先创建环境，再安装依赖：

```bash
source /home/<user>/Anaconda3/anaconda3/etc/profile.d/conda.sh
conda create -n auv_env python=3.11 -y
conda activate auv_env
python -m pip install -r auv_env_requirements.txt
```

建议安装的核心 Python 包包括：

- `numpy`
- `pyyaml`
- `stable-baselines3`
- `gymnasium`
- `torch`
- `tensorboard`
- `matplotlib`
- `pandas`
- `shimmy`

你仓库里的训练脚本已经体现了一个重要细节：

- ROS 侧用的是系统 Python / ROS Python 环境。
- 训练侧可以用 conda 环境，但启动时要把 conda 的 `lib` 放到前面，避免 `libstdc++` 被系统库覆盖。

### 6. 设置运行时库路径

当前工作空间的运行经验表明，训练前最好让 conda 环境优先使用自己的动态库：

```bash
export LD_LIBRARY_PATH=/home/<user>/Anaconda3/anaconda3/envs/auv_env/lib:$LD_LIBRARY_PATH
```

如果你是照着现有脚本跑，`scripts/run_hierarchical_training.sh` 已经做了类似处理：

- 先 source ROS。
- 再 source `auv_ws/install/setup.bash`。
- 然后激活 conda 环境。
- 最后把 `CONDA_PREFIX/lib` 放到 `LD_LIBRARY_PATH` 前面。

### 7. 从 requirements 文件执行安装

如果你已经在本机导出了 requirements，并把文件传到服务器，可以按下面方式执行安装：

```bash
# ROS 侧：先安装源码依赖
source /opt/ros/foxy/setup.bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y --rosdistro foxy

# Python 侧：在 auv_env 内安装 pip 依赖
source /home/<user>/Anaconda3/anaconda3/etc/profile.d/conda.sh
conda activate auv_env
python -m pip install -r auv_env_requirements.txt
```

如果你导出的是 conda 环境文件，则用：

```bash
source /home/<user>/Anaconda3/anaconda3/etc/profile.d/conda.sh
conda env create -n auv_env -f auv_env_export.yml
```

## 训练栈运行方式

### 1. 先启动仿真与桥接

推荐用统一启动脚本：

```bash
cd ~/code/auv_ws
./scripts/start_training_stack.sh
```

这个脚本会：

- 启动 Gazebo + ocean world + helix 机器人。
- 启动 `rt_bridge` 服务。
- 检查 `/helix_revolute/odom` 或 `/helix_revolute/pose_gt` 等主题是否可用。
- 在后台保持训练栈运行。

如果你希望看日志，可以加参数：

```bash
./scripts/start_training_stack.sh --follow-logs true
```

### 2. 再启动强化学习训练

训练入口建议走：

```bash
cd ~/code/auv_ws
./scripts/run_hierarchical_training.sh src/rt_bridge/config/hierarchical_ppo.yaml
```

它会：

- 激活 conda 环境 `auv_env`。
- 读取统一配置文件中的训练端口。
- 先做 preflight 检查。
- 再启动 `rl_training.train_ppo`。

### 3. 停止训练栈

训练结束后，用：

```bash
cd ~/code/auv_ws
./scripts/stop_training_stack.sh
```

它会清理 Gazebo、bridge 和残留进程。

## 如果你想“尽量少重编译”

可以按这个顺序降低工作量：

1. 先只复制源码和配置文件，不复制 `install/`。
2. 先把服务器系统 ROS / Gazebo 装好。
3. 先编译 `ros2_ws`，确认 Plankton/UUV 可用。
4. 再编译 `auv_ws`。
5. 最后只迁移模型权重和训练日志。

如果服务器和本机完全同版本同路径，才考虑直接复制 `ros2_ws/install` 或 `auv_ws/install` 作为临时加速手段。

## 最小可行检查清单

启动前，至少确认这些东西：

- `ros2` 命令可用。
- `gazebo` 或 `gzserver` 可用。
- `source /opt/ros/foxy/setup.bash` 没报错。
- `source ~/ros2_ws/install/setup.bash` 没报错。
- `source ~/code/auv_ws/install/setup.bash` 没报错。
- conda 环境里能导入 `stable_baselines3`、`gymnasium`、`torch`。
- `ros2 launch helix_revolute ocean_wave_spawn.launch.py` 能起仿真。
- `ros2 run rt_bridge bridge_server ...` 能启动桥接。

## 结论

对于你的这套 AUV 训练栈，最佳实践是：

- 系统层的 ROS 2 Foxy 和 Gazebo 11 在服务器上按同版本安装。
- `Plankton` / `UUV` / 你的工作空间源码迁移到服务器后重新编译。
- Python 训练环境可以用 Miniconda 迁移，不必重新装整套系统 Python。
- 复制已编译的 `install/` 可以作为临时方案，但不应作为主要迁移方式。

如果你愿意，我下一步可以继续帮你把这份教程改成“按你服务器用户名和目录可直接执行”的版本，把所有 `/home/ln` 路径替换成可配置变量。