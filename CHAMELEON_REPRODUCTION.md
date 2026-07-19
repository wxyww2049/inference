# 在 Chameleon Cloud 上复现 Freq-DiT inference

本文档说明如何把本仓库迁移到 Chameleon Cloud，在 NVIDIA GPU 实例上复现推理流程，并将代码、数据、模型版本和输出组织成可供他人重复执行的实验。

文档按 2026-07-19 的 Chameleon 官方文档编写。Chameleon 的资源名称和可用性会变化，实际申请前请检查 [Hardware Discovery](https://chameleoncloud.org/hardware/) 和站点的资源日历。

## 1. 复现目标

最终应在 Chameleon 实例内得到以下目录：

```text
~/freq-dit-inference/
├── inference.py
├── environment.yml
├── scripts/inference.sh
├── demo_dataset/
│   ├── tiff/
│   ├── meta/
│   └── vectors/
├── z_image/
│   ├── transformer/
│   └── scheduler/
├── ckpts/                         # 可选
│   ├── best_epoch119_....pth.tar
│   ├── epoch_000216_....ckpt
│   └── model.safetensors
└── results/
```

当前代码支持两种运行方式：

- **无实验 checkpoint**：Z-Image 仍加载官方预训练权重；压缩模型、VAE 和新增的 MMDiT 模块使用初始化权重。该模式用于验证流程。
- **有实验 checkpoint**：在 `scripts/inference.sh` 中提供任意可用 checkpoint 路径；三个 checkpoint 可以独立加载。

## 2. 当前软件与数据基线

建议复现时固定以下基线：

| 项目 | 当前配置 |
|---|---|
| Python | 3.10 |
| PyTorch | 2.4.0 + CUDA 12.1 runtime |
| torchvision | 0.19.0 |
| Diffusers | 0.37.0 |
| Transformers | 4.57.1 |
| 混合精度 | BF16 |
| Z-Image 仓库 | `Tongyi-MAI/Z-Image` |
| 本地使用过的 Z-Image revision | `04cc4abb7c5069926f75c9bfde9ef43d49423021` |
| demo 数据 | `demo_dataset.tar`，约 624 MB |
| 本地 Z-Image 目录 | 约 13 GB |

本项目包含一个约 61.5 亿参数的 Z-Image Transformer。建议使用：

- 1 张 NVIDIA GPU，显存至少 80 GB；
- 至少 128 GB 系统内存；
- 至少 80 GB 可用磁盘；如果下载完整 Z-Image、保存 Conda 缓存或 checkpoint，建议 150 GB 以上；
- x86_64 Ubuntu CUDA 镜像。

推荐选择 KVM@TACC 的完整 H100 GPU flavor，或在 CHI@TACC/CHI@UC 选择 A100 80 GB、H100 等裸金属节点。KVM@TACC 当前的完整 H100 节点为 94 GB GPU；GPU lease 最长 7 天，具体资源以官方 [KVM hardware 文档](https://chameleoncloud.readthedocs.io/en/latest/technical/kvm/kvm_hardware.html) 和资源日历为准。不要选择只有 12 GB 显存的 H100 vGPU flavor 来运行本项目。

## 3. 在原机器上冻结复现版本

### 3.1 提交并推送当前代码

当前工作区包含为 PyTorch 2.4、condition 维度和自定义 VAE 接口做的修复。不要只记录旧 commit 而遗漏未提交修改。

```bash
cd /mnt/beegfs/home/wuxiyong/sc26/release_code/inference

git status
git diff --check
python -m py_compile inference.py \
  src/models/z_image/model.py \
  src/models/z_image/module/attn.py

git add inference.py environment.yml scripts \
  src CHAMELEON_REPRODUCTION.md .gitignore
git commit -m "Prepare Chameleon reproducibility workflow"
git push origin HEAD

git rev-parse HEAD
```

把最后输出的 commit ID 记作：

```bash
export CODE_COMMIT=<填入刚刚推送的 commit ID>
```

如果 GitHub 仓库是私有的，复现者需要 deploy key、SSH key 或 GitHub token。若实验需要公开评审，建议发布只读公共仓库或归档到带 DOI 的代码仓库。

### 3.2 生成数据校验和

```bash
sha256sum demo_dataset.tar > SHA256SUMS

# checkpoint 存在时追加；不存在时跳过。
for file in \
  ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar \
  ckpts/epoch_000216_rec_0.098318.ckpt \
  ckpts/model.safetensors; do
  if [[ -f "$file" ]]; then
    sha256sum "$file" >> SHA256SUMS
  fi
done

cat SHA256SUMS
```

把 `SHA256SUMS` 一起提交到代码仓库，或与数据上传到 Object Store。

## 4. 选择并创建 Chameleon GPU 实例

Chameleon 要求先建立 lease，再启动实例。官方入门流程包括发现硬件、创建 reservation、启动实例、关联 floating IP 和 SSH；账户还必须属于一个有效项目，参见 [Getting Started](https://chameleoncloud.readthedocs.io/en/latest/getting-started/)。

### 4.1 推荐方案：KVM@TACC 完整 H100

1. 登录 Chameleon，选择 **KVM@TACC** 和正确的项目。
2. 打开 **Project → Reservations → Leases → Flavor Calendar**。
3. 找到完整 GPU passthrough 的 H100 flavor；不要选择 `g1.h100.vgpu.1g.12gb`。
4. 创建 GPU flavor lease，等待状态变为 `ACTIVE`。
5. 打开 **Project → Compute → Instances → Launch Instance**。
6. Source 选择 `CC-Ubuntu24.04-CUDA`。
7. Flavor 选择以 `reservation:` 开头、与当前 lease 对应的 flavor。
8. Network 选择项目私网，而不是直接选择 `ext-net`。
9. 选择 SSH key pair。
10. 添加允许 TCP 22 入站的 security group。
11. 启动实例并关联 floating IP。

GPU lease、`reservation:` flavor、私网、key pair 和 security group 的 GUI 操作见 [KVM GUI 官方文档](https://chameleoncloud.readthedocs.io/en/latest/technical/kvm/kvm_gui.html)。KVM 默认阻止全部入站连接，因此必须显式允许 SSH 端口 22。

### 4.2 备选方案：CHI@TACC/CHI@UC 裸金属 GPU

1. 在 [Hardware Discovery](https://chameleoncloud.org/hardware/) 过滤：
   - GPU：NVIDIA；
   - GPU memory：建议不低于 80 GB；
   - RAM：建议不低于 128 GB；
   - 站点：选择实际拥有目标节点的站点。
2. 在对应站点的 Host Calendar 创建裸金属 lease。
3. 同时预留 floating IP。
4. lease 变为 `ACTIVE` 后启动实例。
5. 镜像选择 `CC-Ubuntu24.04-CUDA` 或 `CC-Ubuntu22.04-CUDA`。
6. 关联 floating IP 并使用 SSH 登录。

Chameleon 官方 CUDA 镜像已包含 NVIDIA GPU 所需的驱动和设置；`CC-Ubuntu24.04-CUDA-VGPU` 只用于特定 vGPU flavor，参见 [Supported Images](https://chameleoncloud.readthedocs.io/en/latest/technical/images/supported_images.html)。

### 4.3 SSH 登录

所有 Chameleon 官方实例默认用户名为 `cc`：

```bash
chmod 600 ~/.ssh/chameleon_key
ssh -i ~/.ssh/chameleon_key cc@<FLOATING_IP>
```

## 5. 传输代码、数据和模型

推荐把不同类型的内容放在不同位置：

```text
Git 仓库              → 源码、environment.yml、运行脚本、本文档
Hugging Face          → 官方 Z-Image 权重，固定 revision
Chameleon Object Store → demo_dataset.tar、私有 checkpoint、结果归档
Trovi                 → 轻量复现入口、Notebook、代码/数据链接和说明
```

Trovi 直接 launch 的 artifact 总大小通常限制为 500 MB，因此不应把 13 GB 的 Z-Image 或 624 MB 的 demo tar 直接塞进 Trovi。Trovi 更适合保存 Notebook、说明、manifest 和外部存储链接，参见 [Trovi artifact 文档](https://chameleoncloud.readthedocs.io/en/latest/technical/experiments/browsing_artifacts.html)。

### 5.1 克隆代码并固定 commit

在 Chameleon 实例内执行：

```bash
cd ~
git clone https://github.com/wxyww2049/inference.git freq-dit-inference
cd ~/freq-dit-inference

git fetch --all --tags
git checkout "$CODE_COMMIT"
git status --short
```

如果仓库为私有仓库，请改用已配置 deploy key 的 SSH URL：

```bash
git clone git@github.com:wxyww2049/inference.git freq-dit-inference
```

### 5.2 传输 demo 数据

#### 方法 A：直接 SCP

从原机器或本地工作站执行：

```bash
scp -i ~/.ssh/chameleon_key \
  demo_dataset.tar SHA256SUMS \
  cc@<FLOATING_IP>:~/freq-dit-inference/
```

#### 方法 B：Chameleon Object Store

Object Store 更适合长期复现和多人共享。Chameleon 的 Object Store 按站点隔离，应优先使用与计算实例同站点的存储。官方说明见 [Object Store](https://chameleoncloud.readthedocs.io/en/latest/technical/swift/index.html)。

在配置好 OpenStack RC/Application Credential 的机器上上传：

```bash
openstack container create freq-dit-repro
openstack object create freq-dit-repro demo_dataset.tar
openstack object create freq-dit-repro SHA256SUMS
```

在 Chameleon 实例上下载：

```bash
# KVM@TACC 本身没有独立 Object Store，需要生成跨站点凭据并使用 TACC store。
ccauth clouds-yaml --all-sites --output ~/.config/openstack/clouds.yaml
export OS_CLOUD=tacc

cd ~/freq-dit-inference
openstack object save freq-dit-repro demo_dataset.tar
openstack object save freq-dit-repro SHA256SUMS
```

OpenStack CLI 的普通对象接口只支持不超过 4 GB 的对象；更大的 checkpoint 或模型归档需要 `python-swiftclient>=3.11.1` 分段上传：

```bash
python -m pip install "python-swiftclient>=3.11.1"

swift --os-auth-type v3applicationcredential \
  --os-application-credential-id <CREDENTIAL_ID> \
  --os-application-credential-secret <CREDENTIAL_SECRET> \
  upload --changed --segment-size 4831838208 \
  freq-dit-repro <LARGE_CHECKPOINT_OR_ARCHIVE>
```

分段上传和 KVM@TACC 访问 TACC Object Store 的官方命令见 [Swift CLI 文档](https://chameleoncloud.readthedocs.io/en/latest/technical/swift/swift_cli.html)。不要把 credential secret 提交到 Git、Trovi 或日志。

### 5.3 解压并校验 demo 数据

```bash
cd ~/freq-dit-inference
sha256sum -c SHA256SUMS --ignore-missing
tar -xvf demo_dataset.tar

test -d demo_dataset/tiff
test -d demo_dataset/meta
test -d demo_dataset/vectors
```

### 5.4 下载并固定 Z-Image

先完成第 6 节的 Conda 环境安装，再执行本小节。

完整复现 README 行为：

```bash
cd ~/freq-dit-inference
source ~/miniconda3/etc/profile.d/conda.sh
conda activate freq_dit

python -m pip install -U huggingface_hub
hf download Tongyi-MAI/Z-Image \
  --revision 04cc4abb7c5069926f75c9bfde9ef43d49423021 \
  --local-dir ./z_image
```

当前推理脚本使用预计算的 `demo_dataset/vectors`，实际只访问 Z-Image 的 `transformer` 和 `scheduler`。磁盘或下载时间受限时可下载最小集合：

```bash
hf download Tongyi-MAI/Z-Image \
  --revision 04cc4abb7c5069926f75c9bfde9ef43d49423021 \
  --include "transformer/*" "scheduler/*" \
  --local-dir ./z_image
```

校验关键文件：

```bash
test -f z_image/transformer/config.json
test -f z_image/transformer/diffusion_pytorch_model.safetensors.index.json
test -f z_image/scheduler/scheduler_config.json

du -sh z_image
```

如果 Hugging Face 在实例上速度不稳定，也可以使用 ModelScope 的同名官方镜像下载，再保持本地目录名为 `z_image`。

### 5.5 放置可选 checkpoint

```bash
mkdir -p ~/freq-dit-inference/ckpts
```

将存在的 checkpoint 复制或从 Object Store 下载到 `ckpts/`。当前代码的规则是：

- 参数未提供：对应模块使用初始化权重；
- 参数提供且文件存在：加载该权重；
- 参数提供但文件不存在：立即报 `FileNotFoundError`；
- 三个 checkpoint 可以独立提供。

## 6. 安装运行环境

### 6.1 检查 GPU 和驱动

```bash
nvidia-smi
```

必须能看到 NVIDIA GPU；建议确认单卡显存约 80 GB 或以上。若命令不存在或看不到 GPU，检查是否选择 CUDA 镜像以及是否正确绑定了 GPU lease/flavor。

### 6.2 安装系统工具

```bash
sudo apt-get update
sudo apt-get install -y \
  git git-lfs wget curl tmux htop build-essential \
  libgl1 libglib2.0-0
```

### 6.3 在脚本预期路径安装 Miniconda

`scripts/inference.sh` 使用 `$HOME/miniconda3`，因此保持相同安装路径：

```bash
cd /tmp
wget -O Miniconda3.sh \
  https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3.sh -b -p "$HOME/miniconda3"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda config --set channel_priority strict
```

### 6.4 创建项目环境

```bash
cd ~/freq-dit-inference
source "$HOME/miniconda3/etc/profile.d/conda.sh"

conda env create -f environment.yml
conda activate freq_dit
```

验证关键版本：

```bash
python - <<'PY'
import torch
import diffusers
import transformers

print("torch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("diffusers:", diffusers.__version__)
print("transformers:", transformers.__version__)

assert torch.__version__.startswith("2.4.0")
assert torch.cuda.is_available()
PY
```

验证代码：

```bash
python -m py_compile \
  inference.py \
  src/models/z_image/model.py \
  src/models/z_image/module/attn.py

bash -n scripts/inference.sh
python inference.py --help
```

## 7. 配置 checkpoint 模式

编辑 `scripts/inference.sh` 中的数组：

```bash
checkpoint_args=()
# checkpoint_args+=(--comp_ckpt "ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar")
# checkpoint_args+=(--vae_ckpt "ckpts/epoch_000216_rec_0.098318.ckpt")
# checkpoint_args+=(--model_ckpt "ckpts/model.safetensors")
```

### 7.1 全部使用初始化权重

保持三行注释：

```bash
checkpoint_args=()
```

日志应出现：

```text
No --model_ckpt provided
No --comp_ckpt provided
No --vae_ckpt provided
```

### 7.2 加载已有 checkpoint

有哪个文件就取消哪一行注释，例如：

```bash
checkpoint_args=()
checkpoint_args+=(--comp_ckpt "ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar")
checkpoint_args+=(--vae_ckpt "ckpts/epoch_000216_rec_0.098318.ckpt")
checkpoint_args+=(--model_ckpt "ckpts/model.safetensors")
```

不要使用不存在的占位路径。

## 8. 运行推理

Chameleon 实例不是当前 A800 集群的 Slurm 作业节点。脚本中的 `#SBATCH` 行在使用 `bash` 执行时只是注释，不会影响 Chameleon 运行。

```bash
cd ~/freq-dit-inference
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate freq_dit

mkdir -p results

tmux new -s freq-dit
bash scripts/inference.sh 2>&1 | tee results/inference.log
```

离开 tmux 而不停止任务：按 `Ctrl-b`，再按 `d`。重新连接：

```bash
tmux attach -t freq-dit
```

当前脚本保持原始完整推理逻辑：

```text
batch_size = 8
num_inference_steps = 23
total_len = len(dataset) × 8 years × 16 spatial tiles
```

如果只需要调试，可临时把 `--num_inference_steps` 改成 1；正式复现时应恢复到 23，并在结果 manifest 中记录实际参数。

## 9. 判断是否复现成功

### 9.1 必须满足

```bash
grep -E "Device:|Loading checkpoint|No --|Finished|MSE:|PSNR:|LPIPS:|MS-SSIM:|NDVI:" \
  results/inference.log

if grep -E "Traceback|RuntimeError|TypeError|AttributeError|CUDA out of memory" \
  results/inference.log; then
  echo "FAILED"
else
  echo "NO KNOWN RUNTIME ERROR"
fi
```

成功日志应包含：

- `Device: cuda`；
- 两个 Z-Image transformer shard 加载完成；
- checkpoint 加载信息或明确的随机初始化 warning；
- 最后一条 `Finished <total> / <total>`；
- MSE、PSNR、LPIPS、MS-SSIM 和 NDVI；
- 没有 traceback。

无实验 checkpoint 时，指标只说明流程能够运行，不代表模型质量。即使固定随机种子，GPU、SDPA kernel 和底层库差异也可能造成轻微数值差异；复现验收应优先检查完整执行、tensor shape、无异常和指标量级，而不是要求每一位小数完全相同。

### 9.2 保存环境与硬件信息

```bash
cd ~/freq-dit-inference

git rev-parse HEAD > results/code_commit.txt
nvidia-smi -q > results/nvidia-smi.txt
conda list --explicit > results/conda-explicit.txt
python -m pip freeze > results/pip-freeze.txt

cat > results/run_manifest.txt <<EOF
date_utc=$(date -u +%FT%TZ)
code_commit=$(git rev-parse HEAD)
z_image_repo=Tongyi-MAI/Z-Image
z_image_revision=04cc4abb7c5069926f75c9bfde9ef43d49423021
checkpoint_mode=fill-me
num_inference_steps=23
batch_size=8
EOF

tar -czf freq-dit-results.tar.gz results/
sha256sum freq-dit-results.tar.gz
```

把 `checkpoint_mode=fill-me` 改成 `random` 或列出实际 checkpoint 及其 SHA-256。

### 9.3 上传结果

```bash
export OS_CLOUD=tacc
openstack object create freq-dit-repro freq-dit-results.tar.gz
```

也可以直接复制回本地：

```bash
scp -i ~/.ssh/chameleon_key \
  cc@<FLOATING_IP>:~/freq-dit-inference/freq-dit-results.tar.gz ./
```

## 10. 发布为 Trovi 复现实验

Chameleon 的 [Trovi](https://trovi.chameleoncloud.org/) 用于共享实验、Notebook、镜像和复现说明。建议创建一个轻量 artifact，包含：

```text
README.md 或本文件
Experiment.ipynb（可选，用 python-chi 创建 lease/instance）
代码仓库 URL + 固定 commit
environment.yml
SHA256SUMS
Z-Image repo + revision
Object Store container/object 名称
预期硬件、运行时间和输出说明
checkpoint 获取权限说明
```

不要把私有 application credential、SSH private key、Hugging Face token 或 GitHub token 放进 artifact。

如果需要让没有 Chameleon allocation 的评审者复现，可在 Trovi artifact 上启用 Daypass。Daypass 会为获批用户提供限时复现访问，配置方式见 [官方 Daypass 文档](https://chameleoncloud.readthedocs.io/en/v1.0/technical/daypass.html)。

## 11. 常见问题

### 11.1 `torch.cuda.is_available()` 为 `False`

- 确认实例绑定的是 GPU reservation flavor；
- 确认使用 `CC-Ubuntu24.04-CUDA`；
- 运行 `nvidia-smi`；
- KVM vGPU 必须使用专用 VGPU 镜像，但本项目不建议使用 12 GB vGPU。

### 11.2 `enable_gqa` 参数报错

必须使用包含本仓库 PyTorch 2.4 attention 兼容修复的 commit。修复位于：

```text
src/models/z_image/module/attn.py
```

不要只复制旧版 `inference.py` 而漏掉 `src/` 修改。

### 11.3 condition 出现 `64` 与 `768` 的矩阵乘法错误

必须包含：

```text
src/models/z_image/model.py 中 cond_channels=16
inference.py 创建 Z_Transformer 时传入 cond_channels=16
```

当前 condition 是 16 通道，2×2 patch 后为 64 维；`out_channel_N=192` 是压缩网络内部宽度，不是最终 condition 通道数。

### 11.4 `AutoencoderKL` 没有 `decode`

当前仓库使用自定义 VAE，调用应为：

```python
vqvae_encoder.decode_z(...)
```

### 11.5 checkpoint 没有加载

检查日志和脚本数组：

```bash
grep -E "Loading .* checkpoint|No --.*ckpt" results/inference.log
sed -n '15,35p' scripts/inference.sh
```

参数未提供时使用初始化权重是预期行为。

### 11.6 CUDA OOM

- 优先换用 80 GB 以上完整 GPU；
- 将 `--batch_size 8` 降到 `--batch_size 1`；
- 保持 BF16；
- 确认没有其他进程占用 GPU：`nvidia-smi`；
- 不要使用 12 GB vGPU flavor。

### 11.7 Object Store 中找不到文件

CHI@TACC、CHI@UC 的 Object Store 相互独立；KVM@TACC 需要使用 `ccauth --all-sites` 并选择 TACC cloud。确认：

```bash
echo "$OS_CLOUD"
openstack container list
openstack object list freq-dit-repro
```

## 12. 实验结束和资源清理

在终止实例前：

1. 上传 `results/`、日志和 manifest；
2. 确认 Object Store 中的对象可下载；
3. 如需快速复用环境，可创建实例 snapshot；
4. 从实例解除 floating IP；
5. 终止实例；
6. 不再使用时释放 lease。

GPU lease 最长通常为 7 天。实例磁盘不应被当作长期、唯一的数据副本；Object Store 虽有站点内复制，但官方也说明它不是跨数据中心备份，关键结果仍应在外部再保存一份。

## 13. 最终复现检查表

- [ ] 当前代码修改已提交并推送，记录了精确 commit。
- [ ] `environment.yml` 与代码属于同一 commit。
- [ ] 记录了 Z-Image repo 和 revision。
- [ ] `demo_dataset.tar` 与 checkpoint 有 SHA-256。
- [ ] 选择了不低于 80 GB 显存的 NVIDIA GPU。
- [ ] 使用 Chameleon CUDA 镜像。
- [ ] `nvidia-smi` 和 `torch.cuda.is_available()` 正常。
- [ ] demo 数据目录包含 `tiff/`、`meta/`、`vectors/`。
- [ ] checkpoint 模式在 manifest 中明确记录。
- [ ] 日志包含最终 `Finished total / total` 和全部指标。
- [ ] 日志没有 traceback 或 CUDA OOM。
- [ ] 保存了代码 commit、Conda/Pip 环境和 GPU 信息。
- [ ] 结果已上传到 Object Store 或复制到外部。
- [ ] Trovi artifact 不包含密钥和大模型本体。
