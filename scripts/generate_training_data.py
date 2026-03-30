"""
训练数据批量生成脚本

遍历数据集中的所有样本对，通过 PaircodeEngine + Aggregator 生成
结构化 prompt，再调用 LLM（或模板回退）产生参考描述，最终保存为 JSONL
格式供 QLoRA 微调使用。

运行示例（项目根目录下执行）:
  # 模板模式（无需 Ollama，秒出结果，适合验证流程）
  python scripts/generate_training_data.py --source template

  # Ollama 模式（需要 Ollama 运行 qwen2.5:3b，约 3-4 小时）
  python scripts/generate_training_data.py --source ollama

  # 指定配对模式和数量上限
  python scripts/generate_training_data.py --source ollama --mode all --max-pairs 200

输出: scripts/training_data.jsonl
"""
import sys
import json
import time
import asyncio
import argparse
from pathlib import Path

# ---- 让 Python 找到 backend 包 ----
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.services.data_service import data_service
from app.services.motion_analysis import MotionAnalysisService
from app.services.llm_service import LLMService, SYSTEM_PROMPT


def parse_args():
    """
    解析命令行参数，包括数据来源、配对模式、输出路径等

    :return: 解析后的 argparse.Namespace 对象
    """
    p = argparse.ArgumentParser(description="生成 Qwen LoRA 微调训练数据")
    p.add_argument(
        "--source",
        choices=["template", "ollama"],
        default="template",
        help="参考描述来源: template(规则模板,秒出) / ollama(本地LLM,需Ollama运行)",
    )
    p.add_argument(
        "--mode",
        choices=["cross_date", "same_day", "all"],
        default="all",
        help="配对模式: cross_date / same_day / all",
    )
    p.add_argument(
        "--max-pairs", type=int, default=0,
        help="最多生成多少对 (0=全部)",
    )
    p.add_argument(
        "--output", type=str, default="",
        help="输出文件路径 (默认 scripts/training_data.jsonl)",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="断点续生成: 跳过已有的样本对",
    )
    return p.parse_args()


def collect_pairs(mode: str, max_pairs: int) -> list[tuple[str, int, int]]:
    """
    收集要处理的样本对

    :param mode: 配对模式，可选 cross_date / same_day / all
    :param max_pairs: 最多返回的样本对数量，0 表示全部
    :return: 样本对列表，每项为 (action_id, idx_a, idx_b) 元组
    """
    pairs = []
    if mode in ("cross_date", "all"):
        pairs.extend(data_service._pairs_cross_date)
    if mode in ("same_day", "all"):
        pairs.extend(data_service._pairs_same_day)
    if max_pairs > 0:
        pairs = pairs[:max_pairs]
    return pairs


def compute_analysis(
    analysis_service: MotionAnalysisService, idx_a: int, idx_b: int
):
    """
    计算一对样本的完整分析结果

    :param analysis_service: 运动分析服务实例
    :param idx_a: 样本 A 的索引

    :param idx_b: 样本 B 的索引
    :return: 包含对比标注信息的分析结果对象
    """
    return analysis_service.compare_and_tag(idx_a, idx_b)


def build_user_prompt(annotations) -> str:
    """
    构建发送给 LLM 的用户 prompt（复用 LLMService 逻辑）

    :param annotations: 分析标注结果对象
    :return: 构建好的用户 prompt 字符串
    """
    structured = annotations.structured
    if structured:
        return LLMService._build_structured_prompt(
            structured.action_label, structured
        )
    return LLMService._build_legacy_prompt(
        "未知动作", annotations
    )


async def generate_reference_ollama(
    llm: LLMService, action_label: str, annotations
) -> str:
    """
    调用 Ollama 生成参考描述

    :param llm: LLMService 实例
    :param action_label: 动作类别标签

    :param annotations: 分析标注结果对象
    :return: Ollama 生成的参考描述字符串
    """
    return await llm.generate_description(action_label, annotations)


def generate_reference_template(action_label: str, annotations) -> str:
    """
    使用模板规则生成参考描述

    :param action_label: 动作类别标签
    :param annotations: 分析标注结果对象
    :return: 模板生成的参考描述字符串
    """
    if annotations.structured:
        return LLMService._structured_fallback(
            action_label, annotations.structured
        )
    return LLMService._fallback(action_label, annotations)


def make_pair_key(name_a: str, name_b: str) -> str:
    """
    生成样本对唯一标识

    :param name_a: 样本 A 的名称
    :param name_b: 样本 B 的名称
    :return: 由样本名称拼接而成的唯一 key 字符串
    """
    return f"{name_a}||{name_b}"


def load_existing_keys(output_path: Path) -> set[str]:
    """
    加载已生成的样本对 key，用于断点续生成

    :param output_path: 已有输出文件的路径
    :return: 已生成样本对 key 的集合
    """
    keys = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line.strip())
                    keys.add(obj.get("pair_key", ""))
                except json.JSONDecodeError:
                    continue
    return keys


async def main():
    """
    训练数据生成主流程：加载数据集、收集样本对、批量生成训练数据并保存为 JSONL

    :return: None
    """
    args = parse_args()

    # ---- 输出路径 ----
    output_path = Path(args.output) if args.output else (ROOT / "scripts" / "training_data.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- 加载数据集 ----
    print("=" * 60)
    print("训练数据生成器")
    print("=" * 60)
    print(f"数据来源: {args.source}")
    print(f"配对模式: {args.mode}")
    print(f"输出路径: {output_path}")
    print()

    print("[1/4] 加载数据集...")
    await data_service.load_dataset()

    # ---- 收集样本对 ----
    print("[2/4] 收集样本对...")
    pairs = collect_pairs(args.mode, args.max_pairs)
    print(f"  共 {len(pairs)} 对样本待处理")

    # ---- 断点续生成 ----
    existing_keys = set()
    if args.resume:
        existing_keys = load_existing_keys(output_path)
        print(f"  已有 {len(existing_keys)} 条记录，将跳过")

    # ---- 初始化服务 ----
    analysis_service = MotionAnalysisService()
    llm = LLMService()

    # ---- 生成训练数据 ----
    print(f"[3/4] 生成训练数据 (source={args.source})...")
    open_mode = "a" if args.resume else "w"
    generated = 0
    skipped = 0
    errors = 0
    start_time = time.time()

    with open(output_path, open_mode, encoding="utf-8") as fout:
        for i, (action_id, idx_a, idx_b) in enumerate(pairs):
            # 进度显示
            elapsed = time.time() - start_time
            if generated > 0:
                avg = elapsed / generated
                eta = avg * (len(pairs) - i)
                eta_str = f"  ETA: {eta/60:.0f}min"
            else:
                eta_str = ""
            print(
                f"\r  [{i+1}/{len(pairs)}] "
                f"已生成: {generated}  跳过: {skipped}  错误: {errors}"
                f"{eta_str}    ",
                end="", flush=True,
            )

            name_a = data_service.get_sample_name(idx_a)
            name_b = data_service.get_sample_name(idx_b)
            pair_key = make_pair_key(name_a, name_b)

            # 断点续生成：跳过已有
            if pair_key in existing_keys:
                skipped += 1
                continue

            try:
                # 计算分析
                annotations = compute_analysis(analysis_service, idx_a, idx_b)
                structured = annotations.structured
                action_label = structured.action_label if structured else f"动作 {action_id}"

                # 构建 user prompt
                user_prompt = build_user_prompt(annotations)

                # 生成参考描述
                if args.source == "ollama":
                    reference = await generate_reference_ollama(
                        llm, action_label, annotations
                    )
                else:
                    reference = generate_reference_template(
                        action_label, annotations
                    )

                # 质量过滤：跳过过短的描述
                if len(reference) < 20:
                    errors += 1
                    continue

                # 写入 JSONL
                record = {
                    "pair_key": pair_key,
                    "action_id": action_id,
                    "sample_a": name_a,
                    "sample_b": name_b,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": reference},
                    ],
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                generated += 1

            except Exception as e:
                errors += 1
                print(f"\n  [ERROR] pair ({name_a}, {name_b}): {e}")
                continue

    # ---- 统计 ----
    elapsed = time.time() - start_time
    print()
    print()
    print("[4/4] 生成完成!")
    print(f"  总对数: {len(pairs)}")
    print(f"  已生成: {generated}")
    print(f"  跳  过: {skipped}")
    print(f"  错  误: {errors}")
    print(f"  耗  时: {elapsed/60:.1f} 分钟")
    print(f"  输  出: {output_path}")
    print(f"  文件大小: {output_path.stat().st_size / 1024:.1f} KB")
    print()
    print("后续流程: 将 training_data.jsonl 上传到 AutoDL，运行 finetune_qwen.py")


if __name__ == "__main__":
    asyncio.run(main())
