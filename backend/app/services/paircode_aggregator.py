"""
Paircode 聚合器

五种聚合策略（参考 PoseFix 论文 Fig.A3）：
1. Super-paircode 聚合：已推断的 super-paircode 消耗其基本 paircode
2. Symmetry-based：左右相同变化 → "双侧" 描述
3. Keypoint-based：同一关节多轴位移 → 组合方向描述
4. Entity-based：同一肢体多条 paircode → 肢体级描述
5. Interpretation-based：不同部位相同动作类型 → 合并列举

最终按身体部位动力学链排序输出（Code Ordering，参考 PoseFix §A.2）。
"""
import random
from collections import defaultdict
from dataclasses import dataclass

from ..core.paircode_def import (
    SYMMETRIC_ENTITY_PAIRS,
    PAIRCODE_TEMPLATES,
)
from .paircode_engine import ComputedPaircode, ComputedSuperPaircode


# ============================================================
# 身体部位动力学链排序（参考 PoseFix 的 Code Ordering）
# 按人体从上到下、从中心到末端的顺序排列
# ============================================================
BODY_PART_ORDER = {
    # 头颈 (优先级 0-9)
    "头部": 0, "头颈": 1, "颈部": 2,
    # 躯干 (10-19)
    "躯干": 10, "躯干中心": 11, "双肩": 12,
    # 上肢 - 双侧 (20-29)
    "双臂": 20, "双肘": 21, "双手": 22, "上肢": 23,
    # 左臂 (30-39)
    "左肩": 30, "左臂": 31, "左肘": 32, "左腕": 33,
    "左手": 34, "左手与躯干": 35, "左手与头部": 36,
    # 右臂 (40-49)
    "右肩": 40, "右臂": 41, "右肘": 42, "右腕": 43,
    "右手": 44, "右手与躯干": 45, "右手与头部": 46,
    # 下肢 - 双侧 (50-59)
    "双腿": 50, "双膝": 51, "双脚": 52, "下肢": 53,
    # 左腿 (60-69)
    "左髋": 60, "左腿": 61, "左膝": 62, "左踝": 63,
    "左脚": 64, "左脚与躯干": 65,
    # 右腿 (70-79)
    "右髋": 70, "右腿": 71, "右膝": 72, "右踝": 73,
    "右脚": 74, "右脚与躯干": 75,
    # 全身 (90+)
    "全身": 90,
}

# 身体区域分组（用于按区域组织输出）
BODY_REGION_MAP = {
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


@dataclass
class AggregatedCode:
    """聚合后的描述单元"""
    aggregation_type: str
    body_part: str
    description: str
    source_paircodes: list
    severity: str
    body_region: str = ""   # 所属身体区域（头颈/躯干/上肢/下肢）


class PaircodeAggregator:
    """Paircode 聚合器"""

    def aggregate(
        self,
        elementary: list[ComputedPaircode],
        super_paircodes: list[ComputedSuperPaircode],
    ) -> list[AggregatedCode]:
        """
        主聚合流程，返回按身体部位排序的描述列表

        :param elementary: 基本 paircode 列表
        :param super_paircodes: 已推断的 super-paircode 列表
        :return: 按身体部位动力学链排序的聚合描述列表
        """
        codes = list(elementary)
        used_ids: set[int] = set()
        result: list[AggregatedCode] = []

        # ---- 优先级 1: Super-paircode ----
        for sp in super_paircodes:
            result.append(AggregatedCode(
                aggregation_type="super",
                body_part=sp.focus_body_part,
                description=sp.interpretation,
                source_paircodes=sp.supporting_paircodes,
                severity=self._judge_severity(sp.supporting_paircodes),
            ))
            for pc in sp.supporting_paircodes:
                used_ids.add(id(pc))

        remaining = [c for c in codes if id(c) not in used_ids]

        # ---- 优先级 2: 对称聚合 ----
        remaining, sym_agg = self._symmetry_aggregate(remaining)
        result.extend(sym_agg)

        # ---- 优先级 3: 关键点聚合（X+Y+Z → 方向）----
        remaining, kp_agg = self._keypoint_aggregate(remaining)
        result.extend(kp_agg)

        # ---- 优先级 4: 实体聚合 ----
        remaining, ent_agg = self._entity_aggregate(remaining)
        result.extend(ent_agg)

        # ---- 优先级 5: Interpretation 聚合（跨部位同动作合并）----
        remaining, interp_agg = self._interpretation_aggregate(remaining)
        result.extend(interp_agg)

        # ---- 优先级 6: 剩余单独输出 ----
        for code in remaining:
            result.append(AggregatedCode(
                aggregation_type="none",
                body_part=code.focus_body_part,
                description=self._to_text(code),
                source_paircodes=[code],
                severity=self._severity_from_category(code.category),
            ))

        # ---- Code Ordering：按身体部位动力学链排序 ----
        for agg in result:
            agg.body_region = BODY_REGION_MAP.get(agg.body_part, "全身")
        result.sort(key=lambda a: BODY_PART_ORDER.get(a.body_part, 99))

        return result

    # ----------------------------------------------------------
    # 对称聚合
    # ----------------------------------------------------------

    def _symmetry_aggregate(
        self,
        codes: list[ComputedPaircode],
    ) -> tuple[list[ComputedPaircode], list[AggregatedCode]]:
        """
        左右相同变化 → "双侧" 描述
        :param codes: 待聚合的基本 paircode 列表
        :return: (未被对称聚合消耗的剩余 paircode 列表, 对称聚合结果列表)
        """
        aggregated: list[AggregatedCode] = []
        used_ids: set[int] = set()

        for left_name, right_name, both_name in SYMMETRIC_ENTITY_PAIRS:
            left_codes = [
                c for c in codes
                if c.focus_body_part == left_name and id(c) not in used_ids
            ]
            right_codes = [
                c for c in codes
                if c.focus_body_part == right_name and id(c) not in used_ids
            ]

            for lc in left_codes:
                for rc in right_codes:
                    if (lc.kind == rc.kind
                            and lc.category == rc.category
                            and id(lc) not in used_ids
                            and id(rc) not in used_ids):
                        aggregated.append(AggregatedCode(
                            aggregation_type="symmetry",
                            body_part=both_name,
                            description=self._to_text_with_part(
                                both_name, lc.kind, lc.category
                            ),
                            source_paircodes=[lc, rc],
                            severity=self._severity_from_category(lc.category),
                        ))
                        used_ids.add(id(lc))
                        used_ids.add(id(rc))

        remaining = [c for c in codes if id(c) not in used_ids]
        return remaining, aggregated

    # ----------------------------------------------------------
    # 关键点聚合
    # ----------------------------------------------------------

    def _keypoint_aggregate(
        self,
        codes: list[ComputedPaircode],
    ) -> tuple[list[ComputedPaircode], list[AggregatedCode]]:
        """
        同一关节的 X/Y/Z 位移 → 组合方向
        :param codes: 待聚合的基本 paircode 列表
        :return: (未被关键点聚合消耗的剩余 paircode 列表, 关键点聚合结果列表)
        """
        groups: dict[str, list[ComputedPaircode]] = defaultdict(list)
        non_pos: list[ComputedPaircode] = []

        for c in codes:
            if c.kind.startswith("rel_pos"):
                groups[c.focus_body_part].append(c)
            else:
                non_pos.append(c)

        aggregated: list[AggregatedCode] = []
        remaining_pos: list[ComputedPaircode] = []

        axis_label = {
            "rel_pos_x": "左右",
            "rel_pos_y": "上下",
            "rel_pos_z": "前后",
        }

        for part, group in groups.items():
            non_trivial = [c for c in group if c.category != "基本不变"]
            if len(non_trivial) >= 2:
                directions = []
                for c in non_trivial:
                    al = axis_label.get(c.kind, "")
                    directions.append(f"{al}{c.category}")
                desc = f"B的{part}相比A在{'、'.join(directions)}"
                aggregated.append(AggregatedCode(
                    aggregation_type="keypoint",
                    body_part=part,
                    description=desc,
                    source_paircodes=group,
                    severity=self._best_severity(non_trivial),
                ))
            else:
                remaining_pos.extend(group)

        return non_pos + remaining_pos, aggregated

    # ----------------------------------------------------------
    # 实体聚合
    # ----------------------------------------------------------

    def _entity_aggregate(
        self,
        codes: list[ComputedPaircode],
    ) -> tuple[list[ComputedPaircode], list[AggregatedCode]]:
        """
        同一肢体 2+ 条 paircode → 肢体级描述
        :param codes: 待聚合的基本 paircode 列表
        :return: (未被实体聚合消耗的剩余 paircode 列表, 实体聚合结果列表)
        """
        groups: dict[str, list[ComputedPaircode]] = defaultdict(list)
        for c in codes:
            groups[c.limb_entity].append(c)

        aggregated: list[AggregatedCode] = []
        remaining: list[ComputedPaircode] = []

        for entity, group in groups.items():
            if len(group) >= 2:
                descs = [self._to_text(c) for c in group]
                aggregated.append(AggregatedCode(
                    aggregation_type="entity",
                    body_part=entity,
                    description=f"{entity}方面：{'，'.join(descs)}",
                    source_paircodes=group,
                    severity=self._best_severity(group),
                ))
            else:
                remaining.extend(group)

        return remaining, aggregated

    # ----------------------------------------------------------
    # Interpretation 聚合（参考 PoseFix 第四种聚合）
    # 不同身体部位的相同动作类型合并列举
    # ----------------------------------------------------------

    def _interpretation_aggregate(
        self,
        codes: list[ComputedPaircode],
    ) -> tuple[list[ComputedPaircode], list[AggregatedCode]]:
        """
        不同身体部位但相同变化类型 → 合并列举
        例: 左肘弯曲增大 + 右膝弯曲增大 → "左肘和右膝弯曲增大"
        :param codes: 待聚合的基本 paircode 列表
        :return: (未被 interpretation 聚合消耗的剩余 paircode 列表, interpretation 聚合结果列表)
        """
        groups: dict[tuple[str, str], list[ComputedPaircode]] = defaultdict(list)
        for c in codes:
            groups[(c.kind, c.category)].append(c)

        aggregated: list[AggregatedCode] = []
        used_ids: set[int] = set()

        for (kind, category), group in groups.items():
            if len(group) >= 2 and category != "基本不变":
                parts = [c.focus_body_part for c in group]
                desc = self._to_text_with_part(
                    "和".join(parts), kind, category
                )
                aggregated.append(AggregatedCode(
                    aggregation_type="interpretation",
                    body_part=parts[0],
                    description=desc,
                    source_paircodes=group,
                    severity=self._severity_from_category(category),
                ))
                for c in group:
                    used_ids.add(id(c))

        remaining = [c for c in codes if id(c) not in used_ids]
        return remaining, aggregated

    # ----------------------------------------------------------
    # 文本生成辅助
    # ----------------------------------------------------------

    @staticmethod
    def _to_text(code: ComputedPaircode) -> str:
        """
        单条 paircode → 中文描述
        :param code: 待转换的单条 paircode
        :return: 生成的中文描述文本
        """
        templates = PAIRCODE_TEMPLATES.get(code.kind, {})
        options = templates.get(
            code.category,
            [f"B的{code.focus_body_part}{code.category}"],
        )
        template = random.choice(options)
        if "%s" in template:
            return template % f"B的{code.focus_body_part}"
        return template

    @staticmethod
    def _to_text_with_part(part: str, kind: str, category: str) -> str:
        """
        带指定部位名的模板填充
        :param part: 身体部位名称
        :param kind: paircode 类型
        :param category: paircode 分类
        :return: 填充部位名后的中文描述文本
        """
        templates = PAIRCODE_TEMPLATES.get(kind, {})
        options = templates.get(category, [f"B的{part}{category}"])
        template = random.choice(options)
        if "%s" in template:
            return template % f"B的{part}"
        return template

    # ----------------------------------------------------------
    # 严重度判断
    # ----------------------------------------------------------

    @staticmethod
    def _severity_from_category(category: str) -> str:
        """
        根据 paircode 分类判断严重度
        :param category: paircode 分类名称
        :return: 严重度字符串（"significant" / "moderate" / "mild"）
        """
        if "明显" in category:
            return "significant"
        if "基本不变" in category:
            return "mild"
        return "moderate"

    def _judge_severity(self, paircodes: list) -> str:
        """
        综合判断一组 paircode 的严重度
        :param paircodes: paircode 列表
        :return: 严重度字符串（"significant" / "moderate"）
        """
        severities = [self._severity_from_category(c.category) for c in paircodes]
        if "significant" in severities:
            return "significant"
        return "moderate"

    def _best_severity(self, paircodes: list) -> str:
        """
        取列表中最高严重度
        :param paircodes: paircode 列表
        :return: 最高严重度字符串（"significant" / "moderate" / "mild"）
        """
        severities = [self._severity_from_category(c.category) for c in paircodes]
        for level in ["significant", "moderate", "mild"]:
            if level in severities:
                return level
        return "mild"
