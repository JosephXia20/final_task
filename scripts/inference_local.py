"""
本地推理测试 + GGUF 导出脚本

基座模型: Qwen2.5-3B-Instruct（匹配本地 Ollama qwen2.5:3b）

功能:
  1. 加载基座模型 + LoRA adapter，进行推理测试
  2. 合并 LoRA 权重到基座模型
  3. 导出为 GGUF 格式（供 Ollama 部署）
  4. 批量评估模式（对比微调前后效果）

运行示例:
  # 交互式推理测试（需要 GPU）
  python scripts/inference_local.py --mode interactive \\
      --adapter ./output_lora/final

  # 合并权重
  python scripts/inference_local.py --mode merge \\
      --adapter ./output_lora/final \\
      --merge-output ./merged_model

  # 批量评估（对比微调前后）
  python scripts/inference_local.py --mode eval \\
      --adapter ./output_lora/final \\
      --data scripts/training_data.jsonl \\
      --eval-samples 50

  # 导出 GGUF（需先完成 merge）
  python scripts/inference_local.py --mode gguf \\
      --merge-output ./merged_model
"""
import sys
import json
import argparse
import time
from pathlib import Path


def parse_args():
    """
    解析命令行参数，包括运行模式、模型路径、adapter 路径等

    :return: 解析后的 argparse.Namespace 对象
    """
    p = argparse.ArgumentParser(description="Qwen LoRA 推理测试与导出")
    p.add_argument(
        "--mode",
        choices=["interactive", "merge", "eval", "gguf"],
        default="interactive",
        help="运行模式",
    )
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="基座模型 (对应本地 Ollama qwen2.5:3b)")
    p.add_argument("--adapter", type=str, default="./output_lora/final", help="LoRA adapter 路径")
    p.add_argument("--merge-output", type=str, default="./merged_model", help="合并后模型保存路径")
    p.add_argument("--data", type=str, default="", help="评估数据 JSONL 路径")
    p.add_argument("--eval-samples", type=int, default=50, help="评估样本数")
    p.add_argument("--gguf-quant", type=str, default="q4_k_m", help="GGUF 量化类型")
    return p.parse_args()


def load_model_with_adapter(model_name: str, adapter_path: str):
    """
    加载基座模型 + LoRA adapter

    :param model_name: 基座模型的 HuggingFace ID 或本地路径
    :param adapter_path: LoRA adapter 权重目录路径
    :return: (model, tokenizer) 元组，分别为加载了 LoRA 的模型和 tokenizer
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"加载 tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    print(f"加载基座模型: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    print(f"加载 LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def load_base_model(model_name: str):
    """
    仅加载基座模型（用于对比评估）

    :param model_name: 基座模型的 HuggingFace ID 或本地路径
    :return: (model, tokenizer) 元组，分别为基座模型和 tokenizer
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, messages: list[dict], max_new_tokens=512) -> str:
    """
    单次推理

    :param model: 已加载的因果语言模型
    :param tokenizer: 对应的 tokenizer 实例

    :param messages: 对话消息列表，每项包含 role 和 content
    :param max_new_tokens: 最大生成 token 数
    :return: 模型生成的文本字符串
    """
    import torch

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    # 只取新生成的 tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ================================================================
# 模式 1: 交互式推理
# ================================================================
def run_interactive(args):
    """
    交互式推理测试

    :param args: 命令行参数对象，包含 model 和 adapter 路径
    :return: None
    """
    model, tokenizer = load_model_with_adapter(args.model, args.adapter)

    # 添加 backend 路径以获取 SYSTEM_PROMPT
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT / "backend"))
    from app.services.llm_service import SYSTEM_PROMPT

    print()
    print("=" * 60)
    print("交互式推理测试 (输入 quit 退出)")
    print("=" * 60)
    print("输入结构化的动作差异描述 prompt，模型将生成自然语言描述")
    print("输入 'demo' 可使用内置示例 prompt")
    print()

    demo_prompt = """动作类别：动作 022
样本A：0807-022-action-1
样本B：0815-022-action-1

【姿态A绝对状态】
  左肘: 微弯
  右肘: 弯曲
  左膝: 伸直
  右膝: 伸直
  躯干: 基本挺直
【姿态B绝对状态】
  左肘: 弯曲
  右肘: 非常弯曲
  左膝: 微弯
  右膝: 微弯
  躯干: 基本挺直

【聚合差异描述（按身体区域排列）】
  上肢:
    [significant] 双肘 — B的双肘弯曲程度明显增大
    [moderate] 双手 — B的双手之间距离有所缩短
  下肢:
    [moderate] 双膝 — B的双膝弯曲有所增大

【肌电激活差异】
  肱二头肌A激活强于B
  股四头肌B激活强于A

【姿态-肌电交叉关联分析】
  双膝变化增大与股四头肌激活增强一致，发力模式协调

参考摘要：主要差异——上肢：B的双肘弯曲程度明显增大。次要差异：双手靠近，双膝弯曲增大。

请综合以上信息，按照系统指令的结构要求（总评→关键差异→发力分析→改进建议）生成描述。"""

    while True:
        user_input = input("\n[User] > ").strip()
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "demo":
            user_input = demo_prompt
            print(f"[Demo prompt] {user_input[:80]}...")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ]

        start = time.time()
        response = generate_response(model, tokenizer, messages)
        elapsed = time.time() - start

        print(f"\n[Assistant] ({elapsed:.1f}s)")
        print(response)


# ================================================================
# 模式 2: 合并权重
# ================================================================
def run_merge(args):
    """
    合并 LoRA 权重到基座模型

    :param args: 命令行参数对象，包含 model、adapter 和 merge_output 路径
    :return: None
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    output_dir = Path(args.merge_output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载 tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f"加载基座模型: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="cpu",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    print(f"加载 LoRA adapter: {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter)

    print("合并权重...")
    model = model.merge_and_unload()

    print(f"保存合并后模型: {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print()
    print("合并完成!")
    print(f"模型保存在: {output_dir}")
    print()
    print("后续流程: 转换为 GGUF 格式")
    print(f"  python scripts/inference_local.py --mode gguf --merge-output {output_dir}")


# ================================================================
# 模式 3: 批量评估
# ================================================================
def run_eval(args):
    """
    批量评估：对比基座 vs 微调模型

    :param args: 命令行参数对象，包含 model、adapter、data 路径和 eval_samples 数量
    :return: None
    """
    import random

    if not args.data:
        print("错误: 评估模式需要指定 --data 参数")
        return

    # 加载评估数据
    records = []
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # 随机抽样
    if len(records) > args.eval_samples:
        random.seed(42)
        records = random.sample(records, args.eval_samples)

    print(f"评估样本数: {len(records)}")

    # 加载微调模型
    print("\n加载微调模型...")
    ft_model, tokenizer = load_model_with_adapter(args.model, args.adapter)

    results = []
    for i, record in enumerate(records):
        messages = record["messages"][:2]  # system + user
        reference = record["messages"][2]["content"]  # 参考答案

        print(f"\r评估进度: [{i+1}/{len(records)}]", end="", flush=True)

        # 微调模型生成
        start = time.time()
        ft_output = generate_response(ft_model, tokenizer, messages)
        ft_time = time.time() - start

        results.append({
            "action_id": record.get("action_id", ""),
            "sample_a": record.get("sample_a", ""),
            "sample_b": record.get("sample_b", ""),
            "reference": reference,
            "finetuned_output": ft_output,
            "finetuned_time": ft_time,
            "finetuned_length": len(ft_output),
            "reference_length": len(reference),
        })

    # 释放微调模型显存
    del ft_model
    import torch
    torch.cuda.empty_cache()

    # 加载基座模型（无 LoRA）
    print("\n\n加载基座模型（无微调）...")
    base_model, tokenizer = load_base_model(args.model)

    for i, record in enumerate(records):
        messages = record["messages"][:2]
        print(f"\r基座评估: [{i+1}/{len(records)}]", end="", flush=True)

        start = time.time()
        base_output = generate_response(base_model, tokenizer, messages)
        base_time = time.time() - start

        results[i]["base_output"] = base_output
        results[i]["base_time"] = base_time
        results[i]["base_length"] = len(base_output)

    # 保存评估结果
    eval_output = Path(args.data).parent / "eval_results.json"
    with open(eval_output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 打印统计
    print("\n")
    print("=" * 60)
    print("评估结果统计")
    print("=" * 60)
    ft_times = [r["finetuned_time"] for r in results]
    base_times = [r["base_time"] for r in results]
    ft_lens = [r["finetuned_length"] for r in results]
    base_lens = [r["base_length"] for r in results]

    print(f"{'指标':<20} {'基座模型':>12} {'微调模型':>12}")
    print("-" * 48)
    print(f"{'平均响应时间(s)':<20} {sum(base_times)/len(base_times):>12.2f} {sum(ft_times)/len(ft_times):>12.2f}")
    print(f"{'平均输出长度(字)':<20} {sum(base_lens)/len(base_lens):>12.0f} {sum(ft_lens)/len(ft_lens):>12.0f}")
    print()
    print(f"详细结果已保存: {eval_output}")

    # 打印几个对比样例
    print()
    print("=" * 60)
    print("对比样例 (前 3 条)")
    print("=" * 60)
    for i, r in enumerate(results[:3]):
        print(f"\n--- 样例 {i+1}: {r['sample_a']} vs {r['sample_b']} ---")
        print(f"[参考] {r['reference'][:150]}...")
        print(f"[基座] {r['base_output'][:150]}...")
        print(f"[微调] {r['finetuned_output'][:150]}...")


# ================================================================
# 模式 4: GGUF 导出指引
# ================================================================
def run_gguf(args):
    """
    生成 GGUF 转换和 Ollama 部署指令

    :param args: 命令行参数对象，包含 merge_output 路径和 gguf_quant 量化类型
    :return: None
    """
    merged_path = Path(args.merge_output)
    quant = args.gguf_quant

    if not merged_path.exists():
        print(f"错误: 合并后的模型目录不存在: {merged_path}")
        print(f"需先执行: python scripts/inference_local.py --mode merge ...")
        return

    print("=" * 60)
    print("GGUF 导出 & Ollama 部署指南")
    print("=" * 60)
    print()
    print("步骤 1: 安装 llama.cpp (如未安装)")
    print("  git clone https://github.com/ggerganov/llama.cpp")
    print("  cd llama.cpp && make")
    print()
    print("步骤 2: 转换为 GGUF 格式")
    print(f"  python llama.cpp/convert_hf_to_gguf.py \\")
    print(f"      {merged_path} \\")
    print(f"      --outfile qwen2.5-3b-motion-f16.gguf \\")
    print(f"      --outtype f16")
    print()
    print(f"步骤 3: 量化 ({quant})")
    print(f"  ./llama.cpp/llama-quantize \\")
    print(f"      qwen2.5-3b-motion-f16.gguf \\")
    print(f"      qwen2.5-3b-motion-{quant}.gguf {quant}")
    print()
    print("步骤 4: 创建 Ollama Modelfile")

    modelfile_content = f"""FROM ./qwen2.5-3b-motion-{quant}.gguf

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_ctx 4096

SYSTEM \"\"\"你是一位专业的运动分析师和运动康复专家。你的任务是基于结构化的动作差异分析数据，生成一段兼具客观评价与指导意义的中文描述。\"\"\"
"""
    modelfile_path = merged_path / "Modelfile"
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    print(f"  已生成: {modelfile_path}")
    print()
    print("步骤 5: 导入 Ollama")
    print(f"  ollama create qwen2.5-motion -f {modelfile_path}")
    print()
    print("步骤 6: 更新后端 .env 配置")
    print("  LLM_MODEL=qwen2.5-motion")
    print()
    print("步骤 7: 验证")
    print("  ollama run qwen2.5-motion")
    print()
    print("=" * 60)


def main():
    """
    根据命令行指定的模式分发执行对应功能

    :return: None
    """
    args = parse_args()

    if args.mode == "interactive":
        run_interactive(args)
    elif args.mode == "merge":
        run_merge(args)
    elif args.mode == "eval":
        run_eval(args)
    elif args.mode == "gguf":
        run_gguf(args)


if __name__ == "__main__":
    main()
