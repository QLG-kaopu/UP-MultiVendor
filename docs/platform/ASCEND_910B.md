# 昇腾 910B 安装与运行

以下以 YOLOX-S 和 COCO 2017 为例。四卡训练和验证使用同一份配方，单图推理使用一张卡。实测环境为 4 × Ascend 910B2C（64 GB HBM2e，CANN 8.5.0，Ubuntu 22.04.5 LTS，x86_64，Python 3.11，PyTorch 2.7.1 + `torch-npu 2.7.1.post2`）。

## 1. 在宿主机获取镜像和代码

运行 `npu-smi info` 确认宿主机驱动与固件能识别昇腾 910B，并查看分配给本任务的四张物理卡号（下例按 `0,1,2,3` 演示，若分配为其他物理卡号如 `9,10,11,12`，将下方 `--device=/dev/davinci*` 替换为对应编号）。

```bash
npu-smi info
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

官方多架构镜像摘要为 `sha256:3faee0835b3900a2a77dbe02775fd34bc521d12e23eb8603f9c9f16013a9d015`（`linux/amd64` 摘要 `sha256:2dd3461307d039ccb83c8185ab888f27eefa149171fff02cf704b45088c43b22`），与海外官方源 `quay.io/ascend/cann:8.5.0-910b-ubuntu22.04-py3.11` 逐字节一致。容器入口默认加载 CANN 8.5.0 环境并将 `/usr/local/python3.11.14/bin` 加入 `PATH`；若环境已预装 CANN 8.5.0 容器（或通过云平台直接拉起上述镜像），可跳到第 3 节。

从 README 已经克隆项目的用户直接在 `up-work` 目录继续。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在宿主机的 `up-work` 目录执行。需要复用文件时先设置 `COCO_HOST` 或 `CKPT_HOST` 为实际绝对路径。COCO 目录应包含 `train2017/`、`val2017/` 和 `annotations/`。checkpoint 使用 UP 训练得到的 `ckpt_best.pth`。

```bash
mkdir -p up-bench/{data/coco,src}
# 可选：按已有文件取消以下对应行的注释
# COCO_HOST=/data/coco
# CKPT_HOST=/models/yolox-s/ckpt_best.pth
mounts=()
if [[ -n ${COCO_HOST:-} ]]; then
  mounts+=(--mount "type=bind,src=$COCO_HOST,dst=/work/up-bench/data/coco,readonly")
fi
if [[ -n ${CKPT_HOST:-} ]]; then
  mounts+=(--mount "type=bind,src=$CKPT_HOST,dst=/models/yolox-s.pth,readonly")
fi

# 替换成分配给本任务的四张物理卡编号
NPU_IDS=(0 1 2 3)
devices=(--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc)
for id in "${NPU_IDS[@]}"; do
  devices+=(--device="/dev/davinci$id")
done

sudo docker run -it --name up-910b --shm-size=16g \
  "${devices[@]}" \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  --mount "type=bind,src=$PWD,dst=/work" "${mounts[@]}" \
  -w /work/UP-MultiVendor -e PLATFORM=ascend_npu \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e HCCL_EXEC_TIMEOUT=1800 \
  "$IMAGE" bash
```

若宿主机已配置 Ascend Docker Runtime，也可用 `--runtime=ascend -e ASCEND_VISIBLE_DEVICES=0,1,2,3` 替代手动挂载 `/dev/davinci*` 与驱动目录。容器内看到的逻辑卡号固定从 `0` 开始连续编号（`0,1,2,3`）。

## 3. 在容器内安装 UP

```bash
# 官方镜像 docker run 入口已加载 CANN 与 Python 3.11 路径；若通过 SSH 进入云容器未继承镜像 ENV，先补齐路径：
export PATH="/usr/local/python3.11.14/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/python3.11.14/lib:${LD_LIBRARY_PATH:-}"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
  source /usr/local/Ascend/cann/set_env.sh
fi

# Ubuntu 22.04 使用 libglib2.0-0（Ubuntu 24.04 镜像为 libglib2.0-0t64）
apt-get update && apt-get install -y git curl unzip util-linux build-essential \
  libgl1 libglib2.0-0 ca-certificates

# 国内网络建议先设置 PyPI 镜像源（可选）：
# export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
python3.11 -m venv .venv-ascend_npu
source .venv-ascend_npu/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install filelock typing-extensions sympy networkx jinja2 fsspec pillow \
  numpy==1.26.4 attrs decorator psutil absl-py tornado torch-npu==2.7.1.post2

TASK=yolox-s
bash scripts/main_experiment.sh install "$TASK"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

官方 CANN 基础镜像未预装 CANN 算子编译所需的 Python 依赖（`attrs`、`decorator`、`psutil`、`absl-py`、`tornado`），上方 `pip install` 已一并补齐，避免首次配置 `allow_hf32` 时触发 `No module named 'decorator'`；同时采用 `--no-deps` 安装 CPU 版 `torch`/`torchvision` 再从常规 PyPI 装依赖，避免国内下载通用依赖轮子走慢速源。若容器内 Python 3.11 通过 Conda 提供（如 `/opt/conda/bin/python`），可用 `conda create -y --override-channels -c conda-forge -p .venv-ascend_npu python=3.11 pip` 替代 `python3.11 -m venv`；若镜像已预装配套的 `torch`、`torchvision` 与 `torch-npu`，可直接创建 `--system-site-packages` 虚拟环境并跳过 `pip install torch*` 两行。

昇腾后端（`ascend_npu`）的检测专用算子通过 [native_ops.py](../../up/platform/ascend_npu/native_ops.py) 与 [nms.py](../../up/platform/ascend_npu/nms.py)（基于共享 PyTorch 实现）提供，`install` 阶段无需编译 C++/CUDA 扩展。`runtime.dnn.allow_tf32=false` 会同时关闭 `torch.npu.conv.allow_hf32` 与 `torch.npu.matmul.allow_hf32`（`torch_npu` 默认开启 `conv.allow_hf32`），保证严格 FP32 配方按 IEEE FP32 执行。

退出后，在宿主机用 `sudo docker start -ai up-910b` 回到同一容器，再执行 `cd /work/UP-MultiVendor && source .venv-ascend_npu/bin/activate`（必要时重新 `source` CANN `set_env.sh`）。

## 4. 准备 COCO 并训练

**首次下载**。在容器内运行下列命令，脚本获取配套源码、COCO 图片和标注，并解压到 `/work/up-bench/data/coco`。

```bash
bash scripts/main_experiment.sh prepare yolox-s
```

**复用已挂载的 COCO**。YOLOX-S 的 `accuracy` 或 `efficiency` 训练直接读取挂载目录。跳过 `prepare`，先检查输入文件。

```bash
ls -d /work/up-bench/data/coco/{train2017,val2017}
ls /work/up-bench/data/coco/annotations/instances_{train2017,val2017}.json
```

上述两种方式任选其一，然后从仓库根目录训练或运行十轮计时。

```bash
bash scripts/main_experiment.sh run yolox-s accuracy    # 完整四卡训练并验证
# 在 up-model-verify 合并昇腾计时提交前，跑 efficiency 需先导出 UP_VERIFY_ROOT 指向带 NPU 计时器的验证仓目录
bash scripts/main_experiment.sh run yolox-s efficiency  # 四卡前十轮效率计时
```

输出的 `Run directory` 对应该次实验目录。完整训练的最佳权重在该目录下的 `outputs/checkpoints/ckpt_best.pth`；效率实验结果位于 `efficiency.json`。其他任务可选 `resnet50`、`detr`、`yolo26-det` 或 `yolo26-cls`。在可写的 `up-bench` 中对所选任务执行 `install` 和 `prepare`，YOLO26 检测还要写入标签和 `coco.yaml`。分类任务下载 ImageNet 前需要在 Hugging Face 获得 ILSVRC/imagenet-1k 访问权限，并在容器内执行 `hf auth login`。[各任务的数据与初始权重](MAIN_EXPERIMENTS.md)

昇腾与沐曦均采用 `spawn` 启动四卡训练进程。运行 `yolo26-cls` 时，16 路 `spawn` DataLoader 首次序列化 128 万张 ImageNet 样本索引约需 5–6 分钟；启动容器时建议保持 `-e HCCL_EXEC_TIMEOUT=1800`，避免首次扫描生成 `train.cache` 时触发默认 120 秒 HCCL 超时。

## 5. 用已有权重预测或验证

```bash
CHECKPOINT=/models/yolox-s.pth  # 或上一步训练产生的 ckpt_best.pth
CONFIG=configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml
INPUT=/work/up-bench/data/coco/val2017/000000397133.jpg
bash scripts/inference.sh "$CONFIG" "$CHECKPOINT" "$INPUT" \
  --vis_dir /work/predictions --opts runtime.platform "$PLATFORM"
```

检测结果写到宿主机 `up-work/predictions/000000397133.pdf`。以下命令用同一份权重做四卡全量 COCO 验证。

```bash
bash scripts/main_experiment.sh evaluate yolox-s "$CHECKPOINT"
```
