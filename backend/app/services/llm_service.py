"""
LLM 语义化描述生成服务

将结构化 paircode 标注通过大语言模型转化为自然语言描述。
按身体区域组织 prompt（Code Ordering），融合姿态-肌电交叉关联分析。
"""
import httpx
from ..core.config import settings
from ..models.schemas import InitialAnnotations, StructuredAnnotations

# 身体区域排序（头颈 → 躯干 → 上肢 → 下肢 → 全身）
_REGION_ORDER = ["头颈", "躯干", "上肢", "下肢", "全身"]

# 身体部位 → 区域映射（与 paircode_aggregator.BODY_REGION_MAP 一致）
_PART_REGION = {
    "头部": "头颈", "头颈": "头颈", "颈部": "头颈",
    "躯干": "躯干", "躯干中心": "躯干", "双肩": "躯干",
    "双臂": "上肢", "双肘": "上肢", "双手": "上肢", "上肢": "上肢",
    "左肩": "上肢", "左臂": "上肢", "左肘": "上肢", "左腕": "上肢",
    "左手": "上肢", "左手与躯干": "上肢", "左手与头部": "上肢",
    "右肩": "上肢", "右臂": "上肢", "右肘": "上肢", "右腕": "上肢",
    "右手": "上肢", "右手与躯干": "上肢", "右手与头部": "上肢",
    "双腿": "下肢", "双膝": "下肢", "双脚": "下肢", "下肢": "下肢",
    "左髋": "下肢", "左腿": "下肢", "左膝": "下肢", "左踝": "下肢",
    "左脚": "下肢", "左脚与躯干": "下肢",
    "右髋": "下肢", "右腿": "下肢", "右膝": "下肢", "右踝": "下肢",
    "右脚": "下肢", "右脚与躯干": "下肢",
    "全身": "全身",
}


SYSTEM_PROMPT = """\
你是一位专业的运动分析师和运动康复专家。基于结构化的动作差异数据，生成有深度的分析描述。

重要要求：
- 不要简单复述数据，而是对数据进行解读和推理
- 分析差异背后的运动学原因（如重心转移、代偿机制、肌肉协同等）
- 将多个差异关联起来，揭示它们之间的因果关系
- 给出有针对性的、可操作的改进建议

输出结构（直接输出文本，不加标题或编号）：
1. 一句话总评概括差异程度和性质
2. 分析关键差异的运动学意义（不是复述差异，而是解释为什么会出现这些差异）
3. 结合肌电数据分析发力模式问题
4. 给出1-2条具体改进建议

控制在150-300字，使用专业但通俗的语言。"""


class LLMService:

    def __init__(self):
        """
        初始化 LLM 服务，从配置中读取 API 密钥、地址和模型名称

        :return: None
        """
        self.api_key = settings.LLM_API_KEY
        self.api_url = settings.LLM_API_URL
        self.model = settings.LLM_MODEL

    async def generate_description(
        self,
        action_label: str,
        annotations: InitialAnnotations,
    ) -> str:
        """
        调用 LLM 生成最终标注描述文本

        :param action_label: 动作类别标签
        :param annotations: 初始标注数据，包含姿态和肌电标签
        :return: LLM 生成的自然语言描述文本，失败时返回规则回退文本
        """
        if annotations.structured:
            prompt = self._build_structured_prompt(
                action_label, annotations.structured
            )
        else:
            prompt = self._build_legacy_prompt(action_label, annotations)

        if not self.api_key:
            return self._fallback(action_label, annotations)

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    self.api_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.5,
                        "max_tokens": 400,
                    },
                )
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"].strip()
                return self._clean_output(raw)
        except Exception as e:
            print(f"LLM API call failed: {e}")
            return self._fallback(action_label, annotations)

    @staticmethod
    def _clean_output(text: str) -> str:
        """
        清理微调模型输出中的指令泄漏和重复内容

        :param text: LLM 原始输出文本
        :return: 清理后的文本，去除指令泄漏、重复段落和首尾杂字符
        """
        import re

        # 1. 在任何指令性文本处截断
        cut_markers = [
            "英文描述", "English description", "请综合以上",
            "请注意", "请遵循", "请控制在", "请严格遵循",
            "输入数据包括", "你是一位专业", "参考摘要：",
            "—— 这是", "依然符合", "依然不符合",
        ]
        for marker in cut_markers:
            idx = text.find(marker)
            if idx >= 0:
                if idx < 20:
                    # 指令在开头，跳过到下一个句号后
                    end = text.find("。", idx)
                    if end > 0 and end < len(text) - 10:
                        text = text[end + 1:]
                else:
                    text = text[:idx]

        # 2. 去除重复段落（取第一次出现）
        sentences = re.split(r'(?<=。)', text)
        seen = set()
        unique = []
        for s in sentences:
            s_clean = s.strip()
            if s_clean and s_clean not in seen:
                seen.add(s_clean)
                unique.append(s)
        text = "".join(unique)

        # 3. 清理首尾
        text = text.strip("】【\n\r 」「")
        # 去掉开头的"中文描述："等标签
        text = re.sub(r'^(中文描述|描述|输出)[：:]\s*', '', text)

        return text.strip()

    @staticmethod
    def _build_structured_prompt(
        action_label: str,
        structured: StructuredAnnotations,
    ) -> str:
        """
        按身体区域组织的结构化 LLM prompt（Code Ordering）

        :param action_label: 动作类别标签
        :param structured: 结构化标注数据，包含姿态编码、聚合差异和肌电标签等
        :return: 组装好的完整 prompt 字符串
        """
        parts = [f"动作类别：{action_label}"]
        parts.append(f"样本A：{structured.sample_a_name}")
        parts.append(f"样本B：{structured.sample_b_name}\n")

        # ---- 姿态绝对状态（posecode，提供上下文）----
        parts.append("【姿态A绝对状态】")
        for pc in structured.posecodes_a:
            parts.append(f"  {pc.label}: {pc.category}")
        parts.append("【姿态B绝对状态】")
        for pc in structured.posecodes_b:
            parts.append(f"  {pc.label}: {pc.category}")

        # ---- 聚合差异（按身体区域分组，Code Ordering）----
        parts.append("\n【聚合差异描述（按身体区域排列）】")
        region_groups: dict[str, list] = {}
        for agg in structured.aggregated_differences:
            region = _PART_REGION.get(agg.body_part, "全身")
            region_groups.setdefault(region, []).append(agg)

        for region in _REGION_ORDER:
            if region not in region_groups:
                continue
            parts.append(f"  {region}:")
            for agg in region_groups[region]:
                parts.append(
                    f"    [{agg.severity}] {agg.body_part} — {agg.description}"
                )

        # ---- 高级语义推断（super-paircode）----
        if structured.super_paircodes:
            parts.append("\n【高级语义推断】")
            for sp in structured.super_paircodes:
                parts.append(f"  {sp.name}: {sp.interpretation}")

        # ---- 肌电差异 ----
        parts.append("\n【肌电激活差异】")
        # 区分纯 EMG 标签和交叉关联标签
        emg_pure = []
        cross_tags = []
        for tag in structured.emg_tags:
            if "关联" in tag or "协调" in tag or "代偿" in tag or "效率" in tag:
                cross_tags.append(tag)
            else:
                emg_pure.append(tag)
        for tag in emg_pure:
            parts.append(f"  {tag}")

        # ---- 姿态-肌电交叉关联 ----
        if cross_tags:
            parts.append("\n【姿态-肌电交叉关联分析】")
            for tag in cross_tags:
                parts.append(f"  {tag}")

        parts.append(
            "\n请深入分析以上数据，不要复述原始差异描述。"
            "重点解释差异背后的运动学原因，"
            "分析多个差异之间的关联性（如躯干旋转是否导致下肢代偿），"
            "并给出具体的改进建议。"
        )
        return "\n".join(parts)

    @staticmethod
    def _build_legacy_prompt(
        action_label: str,
        annotations: InitialAnnotations,
    ) -> str:
        """
        旧版 flat 标签 prompt（回退）

        :param action_label: 动作类别标签
        :param annotations: 初始标注数据，包含姿态和肌电标签列表
        :return: 拼接好的旧版 prompt 字符串
        """
        return f"""动作类别：{action_label}

姿态差异标注：{', '.join(annotations.pose_tags)}
肌电差异标注：{', '.join(annotations.emg_tags)}

请根据以上差异标注，生成一段描述两个动作执行差异的自然语言文本。"""

    @staticmethod
    def _fallback(
        action_label: str,
        annotations: InitialAnnotations,
    ) -> str:
        """
        无 LLM API 时的规则生成（按身体区域组织，含交叉关联）

        :param action_label: 动作类别标签
        :param annotations: 初始标注数据，包含结构化或扁平标签
        :return: 规则拼接的自然语言描述文本
        """
        if annotations.structured:
            return LLMService._structured_fallback(
                action_label, annotations.structured
            )

        # 旧版回退（无结构化数据）
        parts = [f"在执行「{action_label}」动作时，"]

        if annotations.pose_tags and annotations.pose_tags[0] != "姿态差异不明显":
            parts.append("姿态方面，" + "，".join(annotations.pose_tags) + "。")
        else:
            parts.append("两次动作的外在姿态基本一致。")

        if annotations.emg_tags and annotations.emg_tags[0] != "肌电激活水平相近":
            parts.append("肌肉发力方面，" + "，".join(annotations.emg_tags) + "。")
        else:
            parts.append("两次动作的肌肉激活模式相近。")

        parts.append("建议关注差异较大的部位，调整发力以提高一致性。")
        return "".join(parts)

    @staticmethod
    def _structured_fallback(
        action_label: str,
        s: StructuredAnnotations,
    ) -> str:
        """
        结构化规则回退：总评 → 区域差异 → 发力分析 → 建议

        :param action_label: 动作类别标签
        :param s: 结构化标注数据，包含聚合差异、肌电标签等
        :return: 按规则拼接的结构化回退描述文本
        """
        significant = [
            a for a in s.aggregated_differences if a.severity == "significant"
        ]
        moderate = [
            a for a in s.aggregated_differences if a.severity == "moderate"
        ]

        # 分离 EMG 标签和交叉关联标签
        emg_pure = []
        cross_tags = []
        for tag in s.emg_tags:
            if any(k in tag for k in ("协调", "代偿", "效率")):
                cross_tags.append(tag)
            else:
                emg_pure.append(tag)

        parts = []

        # ---- 总评 ----
        if not significant and not moderate:
            return (
                f"在执行「{action_label}」动作时，"
                "两次动作执行基本一致，姿态与肌电激活均未见显著差异。"
            )

        diff_count = len(significant) + len(moderate)
        if significant:
            parts.append(
                f"在执行「{action_label}」动作时，"
                f"两次执行存在{len(significant)}处显著差异"
            )
            if moderate:
                parts.append(f"和{len(moderate)}处次要差异。")
            else:
                parts.append("。")
        else:
            parts.append(
                f"在执行「{action_label}」动作时，"
                f"两次执行整体较为接近，但有{diff_count}处细微差异。"
            )

        # ---- 按身体区域描述关键差异 ----
        all_diffs = significant + moderate[:3]  # 最多取 3 条 moderate
        region_groups: dict[str, list[str]] = {}
        for agg in all_diffs:
            region = _PART_REGION.get(agg.body_part, "全身")
            region_groups.setdefault(region, []).append(agg.description)

        region_descs = []
        for region in _REGION_ORDER:
            if region in region_groups:
                descs = region_groups[region]
                region_descs.append(f"{region}方面，{'，'.join(descs)}")

        if region_descs:
            parts.append("；".join(region_descs) + "。")

        # ---- 发力分析（EMG + 交叉关联）----
        real_emg = [t for t in emg_pure if t != "肌电激活水平相近"]
        if real_emg or cross_tags:
            parts.append("发力模式上，")
            if real_emg:
                parts.append("，".join(real_emg))
            if cross_tags:
                if real_emg:
                    parts.append("；")
                parts.append("，".join(cross_tags[:2]))
            parts.append("。")

        # ---- 改进建议 ----
        if significant:
            # 取第一个显著差异的部位作为重点建议
            focus = significant[0].body_part
            parts.append(f"建议重点关注{focus}的动作控制，调整发力模式以提高动作质量。")
        else:
            parts.append("建议保持当前动作模式，注意细节一致性。")

        return "".join(parts)


llm_service = LLMService()
