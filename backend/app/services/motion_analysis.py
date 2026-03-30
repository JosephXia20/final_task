"""
动作差异分析服务

对比两个样本的骨架数据，通过 Paircode 引擎生成结构化标注。
包含姿态-EMG 交叉关联分析（开题报告创新点）。
"""
import numpy as np
from ..models.schemas import (
    InitialAnnotations,
    StructuredAnnotations,
    PaircodeItem,
    PosecodeItem,
    SuperPaircodeItem,
    AggregatedDifference,
)
from .data_service import data_service
from .paircode_engine import PaircodeEngine
from .paircode_aggregator import PaircodeAggregator, BODY_REGION_MAP


# 姿态部位 → EMG 肌群映射（交叉关联用，匹配 8 通道真实肌电数据）
POSE_EMG_MAPPING = {
    "左肩": "三角肌", "右肩": "三角肌", "双肩": "三角肌",
    "左肘": "肱二头肌", "右肘": "肱二头肌", "双肘": "肱二头肌",
    "左臂": "肱二头肌", "右臂": "肱二头肌", "双臂": "肱二头肌",
    "躯干": "腹直肌", "腰部": "腹直肌",
    "左膝": "股直肌", "右膝": "股直肌", "双膝": "股直肌",
    "左腿": "股直肌", "右腿": "股直肌", "双腿": "股直肌",
    "左踝": "胫骨前肌", "右踝": "胫骨前肌",
    "左脚": "腓肠肌外侧头", "右脚": "腓肠肌外侧头", "双脚": "腓肠肌外侧头",
    "背部": "斜方肌中束", "上背": "斜方肌中束",
    "左大腿后侧": "股二头肌", "右大腿后侧": "股二头肌",
}


class MotionAnalysisService:

    def __init__(self):
        """
        初始化动作分析服务，创建 Paircode 引擎和聚合器实例

        :return: None
        """
        self.engine = PaircodeEngine()
        self.aggregator = PaircodeAggregator()

    def compare_and_tag(self, index_a: int, index_b: int) -> InitialAnnotations:
        """
        完整对比：结构化 paircode + 姿态-EMG 交叉关联

        :param index_a: 样本A在数据集中的索引
        :param index_b: 样本B在数据集中的索引
        :return: 包含姿态标签、肌电标签和结构化标注的 InitialAnnotations 对象
        """
        sk_a = data_service.get_valid_skeleton(index_a)
        sk_b = data_service.get_valid_skeleton(index_b)

        # ---- Paircode 引擎 ----
        elementary, supers, posecodes_a, posecodes_b = self.engine.compute_all(
            sk_a, sk_b
        )
        aggregated = self.aggregator.aggregate(elementary, supers)

        # ---- EMG 分析（使用真实肌电数据）----
        emg_a = data_service.get_sample_emg(index_a)
        emg_b = data_service.get_sample_emg(index_b)
        emg_tags = self._emg_tags(emg_a, emg_b)
        emg_diffs = self._emg_diffs(emg_a, emg_b)

        # ---- 姿态-EMG 交叉关联分析（开题报告创新点）----
        cross_tags = self._cross_correlate(aggregated, emg_diffs)

        # ---- 按身体区域组织的模板摘要 ----
        template_summary = self._build_template_summary(
            aggregated, emg_tags, cross_tags
        )

        # ---- 旧版 pose_tags（向后兼容）----
        pose_tags = [
            agg.description for agg in aggregated
            if agg.severity != "mild"
        ]
        if not pose_tags:
            pose_tags = ["姿态差异不明显"]

        # 将交叉关联标签追加到 emg_tags
        all_emg_tags = emg_tags + cross_tags

        # ---- 构建结构化输出 ----
        structured = StructuredAnnotations(
            action_label=data_service.get_action_label_by_index(index_a),
            sample_a_name=data_service.get_sample_name(index_a),
            sample_b_name=data_service.get_sample_name(index_b),
            posecodes_a=[
                PosecodeItem(
                    operator_key=p.operator_key,
                    label=p.label,
                    body_part=p.body_part,
                    category=p.category,
                    raw_value=p.raw_value,
                )
                for p in posecodes_a
            ],
            posecodes_b=[
                PosecodeItem(
                    operator_key=p.operator_key,
                    label=p.label,
                    body_part=p.body_part,
                    category=p.category,
                    raw_value=p.raw_value,
                )
                for p in posecodes_b
            ],
            elementary_paircodes=[
                PaircodeItem(
                    kind=e.kind,
                    focus_body_part=e.focus_body_part,
                    limb_entity=e.limb_entity,
                    category=e.category,
                    raw_value=e.raw_value,
                    confidence=e.confidence,
                )
                for e in elementary
            ],
            super_paircodes=[
                SuperPaircodeItem(
                    name=s.name,
                    interpretation=s.interpretation,
                    focus_body_part=s.focus_body_part,
                )
                for s in supers
            ],
            aggregated_differences=[
                AggregatedDifference(
                    aggregation_type=a.aggregation_type,
                    body_part=a.body_part,
                    description=a.description,
                    severity=a.severity,
                )
                for a in aggregated
            ],
            template_summary=template_summary,
            emg_tags=all_emg_tags,
            pose_tags=pose_tags,
        )

        return InitialAnnotations(
            pose_tags=pose_tags,
            emg_tags=all_emg_tags,
            structured=structured,
        )

    # ----------------------------------------------------------
    # EMG 差异分析
    # ----------------------------------------------------------

    @staticmethod
    def _emg_tags(emg_a: dict, emg_b: dict) -> list[str]:
        """
        EMG 激活差异标签

        :param emg_a: 样本A的肌电数据字典，包含 channel_names 和 channels
        :param emg_b: 样本B的肌电数据字典，包含 channel_names 和 channels
        :return: 各肌群激活差异的描述标签列表
        """
        tags = []
        for i, muscle in enumerate(emg_a["channel_names"]):
            mean_a = float(np.mean(emg_a["channels"][i]))
            mean_b = float(np.mean(emg_b["channels"][i]))
            ratio = mean_a / (mean_b + 1e-8)
            if ratio > 1.3:
                tags.append(f"{muscle}A激活强于B")
            elif ratio < 0.7:
                tags.append(f"{muscle}B激活强于A")
        if not tags:
            tags.append("肌电激活水平相近")
        return tags

    @staticmethod
    def _emg_diffs(emg_a: dict, emg_b: dict) -> dict[str, float]:
        """
        各肌群激活差异比值 (B/A)，用于交叉关联

        :param emg_a: 样本A的肌电数据字典，包含 channel_names 和 channels
        :param emg_b: 样本B的肌电数据字典，包含 channel_names 和 channels
        :return: 肌群名称到激活差异比值的字典
        """
        diffs = {}
        for i, muscle in enumerate(emg_a["channel_names"]):
            mean_a = float(np.mean(emg_a["channels"][i]))
            mean_b = float(np.mean(emg_b["channels"][i]))
            diffs[muscle] = mean_b / (mean_a + 1e-8)
        return diffs

    # ----------------------------------------------------------
    # 姿态-EMG 交叉关联（开题报告创新点）
    # ----------------------------------------------------------

    @staticmethod
    def _cross_correlate(
        aggregated: list,
        emg_diffs: dict[str, float],
    ) -> list[str]:
        """
        对比姿态差异与对应肌群的 EMG 激活差异。
        当姿态变化与肌电激活方向一致时，说明发力模式支持了姿态变化；
        当方向不一致时，可能存在代偿或发力效率问题。

        :param aggregated: 聚合后的姿态差异列表
        :param emg_diffs: 各肌群激活差异比值字典
        :return: 姿态-肌电交叉关联的描述标签列表
        """
        cross_tags = []
        for agg in aggregated:
            if agg.severity == "mild":
                continue
            muscle = POSE_EMG_MAPPING.get(agg.body_part)
            if not muscle:
                continue
            ratio = emg_diffs.get(muscle, 1.0)

            # 判断姿态变化方向：描述中含"增大/增强/抬起/展开" → B 更大
            desc = agg.description
            pose_b_stronger = any(
                w in desc for w in ["增大", "增强", "抬起", "展开", "偏高", "加深"]
            )
            pose_b_weaker = any(
                w in desc for w in ["减小", "减弱", "放下", "收拢", "偏低"]
            )

            if not pose_b_stronger and not pose_b_weaker:
                continue

            emg_b_stronger = ratio > 1.2
            emg_b_weaker = ratio < 0.8

            if pose_b_stronger and emg_b_stronger:
                cross_tags.append(
                    f"{agg.body_part}变化增大与{muscle}激活增强一致，发力模式协调"
                )
            elif pose_b_weaker and emg_b_weaker:
                cross_tags.append(
                    f"{agg.body_part}变化减小与{muscle}激活减弱一致，发力模式协调"
                )
            elif pose_b_stronger and emg_b_weaker:
                cross_tags.append(
                    f"{agg.body_part}变化增大但{muscle}激活反而减弱，可能存在代偿"
                )
            elif pose_b_weaker and emg_b_stronger:
                cross_tags.append(
                    f"{agg.body_part}变化减小但{muscle}激活反而增强，发力效率待优化"
                )

        return cross_tags

    # ----------------------------------------------------------
    # 模板摘要（按身体区域组织）
    # ----------------------------------------------------------

    @staticmethod
    def _build_template_summary(
        aggregated: list,
        emg_tags: list[str],
        cross_tags: list[str],
    ) -> str:
        """
        从聚合结果构建按身体区域组织的模板摘要

        :param aggregated: 聚合后的姿态差异列表
        :param emg_tags: 肌电激活差异标签列表

        :param cross_tags: 姿态-肌电交叉关联标签列表
        :return: 按身体区域组织的模板摘要字符串
        """
        significant = [a for a in aggregated if a.severity == "significant"]
        moderate = [a for a in aggregated if a.severity == "moderate"]

        parts = []

        # 按身体区域分组描述主要差异
        if significant:
            region_groups: dict[str, list] = {}
            for a in significant:
                region = BODY_REGION_MAP.get(a.body_part, "其他")
                region_groups.setdefault(region, []).append(a.description)
            region_descs = []
            for region in ["头颈", "躯干", "上肢", "下肢", "全身", "其他"]:
                if region in region_groups:
                    region_descs.append(
                        f"{region}：{'，'.join(region_groups[region])}"
                    )
            parts.append("主要差异——" + "；".join(region_descs))

        if moderate:
            parts.append(
                "次要差异：" + "，".join(a.description for a in moderate[:5])
            )

        # 肌电差异
        real_emg = [t for t in emg_tags if t != "肌电激活水平相近"]
        if real_emg:
            parts.append("肌电方面：" + "，".join(real_emg))

        # 交叉关联
        if cross_tags:
            parts.append("姿态-肌电关联：" + "；".join(cross_tags[:3]))

        if parts:
            return "。".join(parts) + "。"
        return "两次动作执行基本一致，姿态与肌电激活均未见显著差异。"


motion_analysis_service = MotionAnalysisService()
