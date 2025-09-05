# 多显卡微调支持修复说明

## 问题分析

原始的微调脚本存在以下问题，导致不支持多显卡训练：

1. **torchrun配置不完整**：缺少必要的分布式训练参数
2. **环境变量缺失**：没有设置分布式训练所需的环境变量
3. **TrainingArguments缺少DDP支持**：没有配置分布式数据并行相关参数
4. **设备映射问题**：模型加载时没有正确处理多GPU设备分配
5. **保存逻辑问题**：所有进程都会保存模型，导致冲突

## 修复内容

### 1. 修复 `run_finetune.py`

#### 新增功能：
- 添加 `--use_multi_gpu` 参数，支持用户选择是否使用多GPU训练
- 自动检测GPU数量并智能选择训练模式
- 完善torchrun启动参数

#### 关键修改：
```python
# 检测GPU数量并设置分布式训练参数
gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
use_multi_gpu = args.use_multi_gpu.lower() == "true" and gpu_count > 1

# 设置分布式训练环境变量
if use_multi_gpu:
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(gpu_count)),
        "WORLD_SIZE": str(gpu_count),
        "RANK": "0",
        "LOCAL_RANK": "0",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
        "NCCL_DEBUG": "INFO",
        "NCCL_IB_DISABLE": "1",
        "NCCL_SOCKET_IFNAME": "lo",
    })

# 根据配置选择启动方式
if use_multi_gpu:
    cmd = ["torchrun", "--nproc_per_node", str(gpu_count), ...]
else:
    cmd = ["python", "finetune/finetune.py"]
```

### 2. 修复 `finetune/finetune.py`

#### 新增功能：
- 分布式环境检测和GPU设备设置
- 完善的TrainingArguments DDP配置
- 智能模型保存逻辑（仅主进程保存）

#### 关键修改：

**分布式环境检测：**
```python
# 检测分布式环境
local_rank = int(os.environ.get("LOCAL_RANK", 0))
world_size = int(os.environ.get("WORLD_SIZE", 1))
is_distributed = world_size > 1

if is_distributed:
    torch.cuda.set_device(local_rank)
```

**设备映射优化：**
```python
if is_distributed:
    model_kwargs["device_map"] = {"": local_rank}
else:
    model_kwargs["device_map"] = "auto"
```

**TrainingArguments DDP配置：**
```python
training_args = TrainingArguments(
    # ... 其他参数
    ddp_find_unused_parameters=False,  # 提高DDP性能
    ddp_backend="nccl",  # 使用NCCL后端
    local_rank=local_rank,  # 设置本地rank
    dataloader_drop_last=True,  # 丢弃最后一个不完整的batch
    save_only_model=True,  # 只保存模型，不保存优化器状态
    save_safetensors=True,  # 使用safetensors格式保存
)
```

**智能保存逻辑：**
```python
# 只在主进程中保存模型
if not is_distributed or local_rank == 0:
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
```

## 使用方法

### 1. 自动检测模式（推荐）
```bash
python run_finetune.py
```
- 自动检测GPU数量
- 多GPU时自动启用分布式训练
- 单GPU时使用普通训练

### 2. 强制单GPU训练
```bash
python run_finetune.py --use_multi_gpu false
```

### 3. 强制多GPU训练
```bash
python run_finetune.py --use_multi_gpu true
```

## 环境要求

### 必需依赖：
- PyTorch >= 1.12.0
- transformers >= 4.21.0
- accelerate >= 0.20.0
- NCCL（多GPU通信后端）

### 可选依赖：
- Unsloth（加速训练）
- FlashAttention2（注意力优化）

## 性能优化

### 1. NCCL配置
- 自动禁用InfiniBand（如果不可用）
- 使用本地回环接口进行通信
- 启用NCCL调试信息

### 2. 内存优化
- 限制DataLoader预取因子
- 减少DataLoader工作线程数
- 启用梯度检查点

### 3. 保存优化
- 只保存模型权重，不保存优化器状态
- 使用safetensors格式（更安全、更快）
- 仅主进程保存，避免冲突

## 故障排除

### 1. NCCL错误
如果遇到NCCL相关错误，可以尝试：
```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
```

### 2. 端口冲突
如果29500端口被占用，可以修改：
```python
"--master_port=29501"  # 或其他可用端口
```

### 3. 内存不足
- 减少 `per_device_train_batch_size`
- 增加 `gradient_accumulation_steps`
- 启用 `gradient_checkpointing`

## 验证方法

运行测试脚本验证配置：
```bash
python test_config.py
```

测试项目包括：
- Torchrun可用性
- 环境变量设置
- 命令构建逻辑
- 文件修改检查

## 总结

修复后的微调脚本现在完全支持多显卡训练，具有以下特点：

1. **智能检测**：自动检测GPU数量并选择最佳训练模式
2. **用户友好**：提供简单的命令行参数控制
3. **性能优化**：针对多GPU环境进行了多项优化
4. **稳定可靠**：处理了分布式训练中的各种边界情况
5. **向后兼容**：单GPU训练模式完全兼容原有功能

现在可以充分利用多GPU资源进行高效的模型微调训练。