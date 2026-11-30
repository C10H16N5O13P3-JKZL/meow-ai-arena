# Tidebreaker-PN2：回旋镖 1v1 策略网络 bot

这是第 11 集回旋镖 1v1 天梯的终版 x800，在网站天梯上拿到 +776 分。思路和训练过程见 [../回旋镖1v1_策略网络训练记录.md](../回旋镖1v1_策略网络训练记录.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `player.cpp` | 提交用的单文件，即终版 x800：242,748 个字符，全部在 BMP 内；689,192 字节；SHA-256 `ed8b26a2…7d342` |
| `src/pnet2.hpp` | 特征（434 维）、动作编码与解码、引擎安全掩码、网络前向、rANS 权重解码。训练和比赛共用这一份 |
| `src/pbot2.cpp` | bot 主程序 |
| `src/pnet2_weights.hpp` | x800 学生网络的权重：512 宽、6 个残差块，7 档 / 三值 / int4 量化，经 rANS 编码，按每字符 15 位存成 CJK 字符 |
| `src/bcextract2.cpp` | 从回放提取模仿学习数据：特征加被模仿方的动作标签 |
| `src/shadow2.cpp` | DAgger 标注：按裁判协议把观测逐步喂给专家程序，记录它的动作作为标签 |
| `src/rlenv2.cpp` | 强化学习用的批量对局环境，以 ctypes 共享库的形式调用；一部分对局由外部 bot 进程对打 |
| `src/rt2.cpp` | 权重往返校验：C++ 解码后的前向输出与 PyTorch 对比 |
| `train/model2.py` | 网络定义、量化感知训练、rANS 编码与导出 |
| `train/train2.py` | 模仿学习，或带蒸馏的学生训练 |
| `train/ppo2.py` | 外部 bot、弱 bot、自对弈混合对手的 PPO |
| `train/distill2.py` | 把强化学习后的教师蒸馏成量化学生网络 |
| `train/pbundle2.py`、`train/pfinal2.sh`、`train/minify.py`、`train/defpack.py` | 打包成单文件、压缩源码、按天梯参数编译 |
| `train/run.py`、`train/evfresh.sh` | 用 rank-kit 裁判批量对局和评测 |

## 编译和提交

`player.cpp` 只依赖仓库里的 `boomerang-team/rank-kit/dart.hpp`：

```bash
cp ../boomerang-team/rank-kit/dart.hpp . && g++ -std=c++17 -O2 player.cpp -o player
```

从源码重新打包。在 Linux 或 WSL 下运行，`OUT` 默认是 `./pkg`：

```bash
bash train/pfinal2.sh x800 src/pnet2_weights.hpp
```

得到的 `pkg/x800/clean/player.cpp` 与本目录的 `player.cpp` 逐字节相同。设 `DEFPACK=1` 会再用 `defpack.py` 压缩一遍，约少 5.5k 字符，对局行为不变。

## 训练流程

需要 Linux 或 WSL、g++、带 CUDA 的 PyTorch 和 numpy。

1. **提取数据。** 先编译 `bcextract2` 和 `shadow2`：`g++ -std=c++17 -O2 -I ../boomerang-team/rank-kit -I src`。
   - `bcextract2 OUT.bin MAPS_DIR 被模仿bot名 回放...` 从回放提取模仿学习数据；
   - `shadow2 OUT.bin MAPS_DIR 专家程序 我方名前缀 回放...` 做 DAgger 标注。
2. **训练教师。**

   ```bash
   python3 train/train2.py DATA_DIRS --out t1.pt --H 1024 --K 8 --epochs 8
   ```

   对弱 bot 的局面默认按 15% 加权。
3. **强化学习。** 先编译 `rlenv2.cpp` 为 `librlenv2.so`，加 `-fopenmp -shared -fPIC`。然后：

   ```bash
   python3 train/ppo2.py --init t1.pt --out rl/x.pt --envs 1024 --iters 800 --dump rl/dump_x
   ```

   对手程序从 `~/tb/bin/<名字>` 读取。默认对手构成：顶分 bot 50%（含 p777、p507），弱 bot 15%，自对弈 35%。
4. **蒸馏。**

   ```bash
   python3 train/distill2.py --teacher rl/x_800.pt --dump rl/dump_x --bc DATA_DIRS --H 512 --K 6 --lev 7,3,15 --out s.pt --export s_w.hpp
   ```

5. **打包。** `bash train/pfinal2.sh TAG s_w.hpp`。
6. **评测。** `bash train/evfresh.sh BOT...` 需要 rank-kit 对局工作区，即 `$TB`，默认 `~/tb`，其中要有 `arena`、`maps/` 和 `bin/`。

## 没有包含的东西

- **对手程序：** 包括由天梯顶分 bot 的 WAT 文件转换来的本地程序。这些文件只在本地用于分析、陪练和生成模仿数据，不再分发。
- **对局回放和训练数据：** 约 10 GB。
- **网络检查点：** 教师网络和中间版本。
