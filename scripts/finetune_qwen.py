"""
Qwen2.5-3B-Instruct QLoRA 微调脚本

在 AutoDL 云 GPU 上运行。基于 transformers + peft + trl，
对 Qwen2.5-3B-Instruct 进行 4-bit QLoRA 微调，适配运动分析描述任务。
（匹配本地 Ollama 已有的 qwen2.5:3b 模型）

环境依赖（AutoDL）:
  pip install -r requirements_finetune.txt

运行示例:
  # 默认参数，对应本地 qwen2.5:3b
  python finetune_qwen.py --data training_data.jsonl

  # 自定义参数
  python finetune_qwen.py \\
      --data training_data.jsonl \\
      --model Qwen/Qwen2.5-3B-Instruct \\
      --output ./output_lora \\
      --epochs 3 \\
      --batch-size 8 \\
      --lr 2e-4 \\
      --lora-rank 64

  # 从 checkpoint 恢复训练
  python finetune_qwen.py --data training_data.jsonl --resume-from ./output_lora/checkpoint-500

输出: LoRA adapter 权重（output_lora/ 目录）
"""
import os
import json
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


def parse_args():
    """
    解析命令行参数，包括数据路径、模型配置、训练超参和 LoRA 参数等

    :return: 解析后的 argparse.Namespace 对象
    """
    p = argparse.ArgumentParser(description="Qwen2.5-3B QLoRA 微调")
    # 数据 & 模型
    p.add_argument("--data", type=str, required=True, help="训练数据 JSONL 路径")
    p.add_argument(
        "--model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="基座模型 (HuggingFace ID 或本地路径), 对应本地 Ollama qwen2.5:3b",
    )
    p.add_argument("--output", type=str, default="./output_lora", help="输出目录")
    # 训练超参
    p.add_argument("--epochs", type=int, default=3, help="训练轮数")
    p.add_argument("--batch-size", type=int, default=8, help="每卡 batch size (3B模型显存占用小，可开大)")
    p.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    p.add_argument("--lr", type=float, default=2e-4, help="学习率")
    p.add_argument("--max-len", type=int, default=2048, help="最大序列长度")
    p.add_argument("--warmup-ratio", type=float, default=0.05, help="warmup 比例")
    # LoRA 参数
    p.add_argument("--lora-rank", type=int, default=64, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    # 恢复训练
    p.add_argument("--resume-from", type=str, default="", help="从 checkpoint 恢复")
    # 验证集
    p.add_argument("--val-ratio", type=float, default=0.05, help="验证集比例")
    return p.parse_args()


def load_training_data(data_path: str) -> list[dict]:
    """
    加载 JSONL 训练数据

    :param data_path: 训练数据 JSONL 文件路径
    :return: 包含训练记录的字典列表
    """
    records = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(obj)
    print(f"加载训练数据: {len(records)} 条")
    return records


def format_messages(record: dict, tokenizer) -> str:
    """
    将 messages 格式化为模型的 chat template

    :param record: 包含 messages 字段的训练记录字典
    :param tokenizer: 用于应用 chat template 的 tokenizer 实例
    :return: 格式化后的文本字符串
    """
    messages = record["messages"]
    # 使用 tokenizer 内置的 chat template（Qwen2.5 支持）
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return text


def main():
    """
    微调主流程：加载数据、初始化模型与 LoRA、执行训练并保存权重

    :return: None
    """
    args = parse_args()

    print("=" * 60)
    print("Qwen2.5-3B-Instruct QLoRA 微调")
    print("=" * 60)
    print(f"基座模型: {args.model}")
    print(f"训练数据: {args.data}")
    print(f"输出目录: {args.output}")
    print(f"LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}")
    print(f"Epochs: {args.epochs}, LR: {args.lr}")
    print(f"Batch: {args.batch_size} × {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print()

    # ---- 1. 加载训练数据 ----
    print("[1/5] 加载训练数据...")
    records = load_training_data(args.data)

    # ---- 2. 加载 tokenizer ----
    print("[2/5] 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 格式化为 chat template
    texts = [format_messages(r, tokenizer) for r in records]
    dataset = Dataset.from_dict({"text": texts})

    # 划分训练/验证集
    if args.val_ratio > 0 and len(dataset) > 20:
        split = dataset.train_test_split(test_size=args.val_ratio, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        print(f"  训练集: {len(train_dataset)} 条, 验证集: {len(eval_dataset)} 条")
    else:
        train_dataset = dataset
        eval_dataset = None
        print(f"  训练集: {len(train_dataset)} 条 (无验证集)")

    # ---- 3. 加载模型 (4-bit 量化) ----
    print("[3/5] 加载基座模型 (4-bit QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # ---- 4. 配置 LoRA ----
    print("[4/5] 配置 LoRA adapter...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- 5. 训练 ----
    print("[5/5] 开始训练...")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=200 if eval_dataset else None,
        max_seq_length=args.max_len,
        dataset_text_field="text",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # 从 checkpoint 恢复
    resume_path = args.resume_from if args.resume_from else None
    trainer.train(resume_from_checkpoint=resume_path)

    # ---- 保存 ----
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print()
    print("=" * 60)
    print("训练完成!")
    print(f"  LoRA 权重: {final_dir}")
    print()
    print("后续流程:")
    print("  1. 下载 output_lora/final/ 目录到本地")
    print("  2. 运行 inference_local.py 验证效果")
    print("  3. 合并权重并转换为 GGUF 格式部署到 Ollama")
    print("=" * 60)


if __name__ == "__main__":
    main()
