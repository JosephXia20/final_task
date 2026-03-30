"""
Paircode 计算引擎

输入两个骨架序列，输出结构化 paircode 标注。
时间维度策略：对序列取均值姿态进行对比，同时计算帧间一致性置信度。
"""
import numpy as np
from dataclasses import dataclass

from ..core.paircode_def import (
    ALL_ELEMENTARY_PAIRCODES,
    ALL_POSECODES,
    PAIRCODE_OPERATORS,
    POSECODE_OPERATORS,
    SUPER_PAIRCODE_RULES,
    PaircodeKind,
    PosecodeKind,
    PaircodeEntry,
    PosecodeEntry,
    SuperPaircodeRule,
)


@dataclass
class ComputedPaircode:
    """单条计算完毕的 elementary paircode"""
    kind: str
    focus_body_part: str
    limb_entity: str
    category: str
    raw_value: float
    confidence: float
    joints: tuple


@dataclass
class ComputedSuperPaircode:
    """super-paircode"""
    name: str
    interpretation: str
    focus_body_part: str
    supporting_paircodes: list[ComputedPaircode]


@dataclass
class ComputedPosecode:
    """单条计算完毕的 posecode（单姿态绝对描述）"""
    operator_key: str
    label: str
    body_part: str
    category: str
    raw_value: float
    joints: tuple


class PaircodeEngine:
    """Paircode 计算主引擎"""

    def __init__(self):
        """
        初始化 Paircode 计算引擎，加载所有算子定义和规则。

        :return: None
        """
        self.operators = PAIRCODE_OPERATORS
        self.elementary_defs = ALL_ELEMENTARY_PAIRCODES
        self.super_rules = SUPER_PAIRCODE_RULES
        self.posecode_defs = ALL_POSECODES
        self.posecode_operators = POSECODE_OPERATORS

    def compute_all(
        self,
        skeleton_a: np.ndarray,
        skeleton_b: np.ndarray,
    ) -> tuple[list[ComputedPaircode], list[ComputedSuperPaircode],
               list[ComputedPosecode], list[ComputedPosecode]]:
        """
        主入口：计算所有 paircodes 和 posecodes。

        :param skeleton_a: (T, 25, 3) 去零帧后的骨架序列 A
        :param skeleton_b: (T, 25, 3) 去零帧后的骨架序列 B
        :return: (elementary_list, super_list, posecodes_a, posecodes_b) 四元组
        """
        repr_a = self._build_repr(skeleton_a)
        repr_b = self._build_repr(skeleton_b)

        # ---- Elementary paircodes ----
        elementary = []
        for pdef in self.elementary_defs:
            code = self._compute_single(pdef, repr_a, repr_b)
            if code is not None and code.category != "基本不变":
                elementary.append(code)

        # ---- Posecodes (绝对描述) ----
        posecodes_a = self._compute_posecodes(repr_a)
        posecodes_b = self._compute_posecodes(repr_b)

        # ---- Super-paircodes (带 posecode 条件) ----
        supers = self._infer_super_paircodes(
            elementary, posecodes_a, posecodes_b
        )
        return elementary, supers, posecodes_a, posecodes_b

    # ----------------------------------------------------------
    # 时间维度处理
    # ----------------------------------------------------------

    @staticmethod
    def _build_repr(skeleton: np.ndarray) -> dict:
        """
        构建序列的统计表示

        :param skeleton: (T, 25, 3) 骨架序列数组
        :return: 包含 mean_pose、skeleton、joint_std 的字典
        """
        return {
            "mean_pose": skeleton.mean(axis=0),      # (25, 3)
            "skeleton": skeleton,                     # (T, 25, 3)
            "joint_std": skeleton.std(axis=0),        # (25, 3)
        }

    # ----------------------------------------------------------
    # 单条 paircode 计算
    # ----------------------------------------------------------

    def _compute_single(
        self,
        pdef: PaircodeEntry,
        repr_a: dict,
        repr_b: dict,
    ) -> ComputedPaircode | None:
        """
        计算单条 paircode 的差值和置信度，并离散化。

        :param pdef: paircode 定义条目
        :param repr_a: 姿态 A 的统计表示

        :param repr_b: 姿态 B 的统计表示
        :return: 计算完毕的 ComputedPaircode 对象，无法计算时返回 None
        """
        kind = pdef.kind
        joints = pdef.joints

        if kind == PaircodeKind.ANGLE:
            raw_diff, confidence = self._compute_angle_diff(
                repr_a, repr_b, joints
            )
        elif kind == PaircodeKind.DISTANCE:
            raw_diff, confidence = self._compute_distance_diff(
                repr_a, repr_b, joints[0], joints[1]
            )
        elif kind in (PaircodeKind.RELATIVE_POS_X,
                      PaircodeKind.RELATIVE_POS_Y,
                      PaircodeKind.RELATIVE_POS_Z):
            raw_diff, confidence = self._compute_position_diff(
                repr_a, repr_b, joints[0], kind
            )
        elif kind in (PaircodeKind.BODY_INCLINE_X,
                      PaircodeKind.BODY_INCLINE_Y):
            raw_diff, confidence = self._compute_incline_diff(
                repr_a, repr_b, kind
            )
        else:
            return None

        operator = self.operators[kind]
        category = self._discretize(raw_diff, operator)

        return ComputedPaircode(
            kind=kind.value,
            focus_body_part=pdef.focus_body_part,
            limb_entity=pdef.limb_entity,
            category=category,
            raw_value=float(raw_diff),
            confidence=confidence,
            joints=joints,
        )

    # ----------------------------------------------------------
    # 角度 paircode
    # ----------------------------------------------------------

    def _compute_angle_diff(
        self,
        repr_a: dict,
        repr_b: dict,
        joints: tuple,
    ) -> tuple[float, float]:
        """
        计算关节角度差值（B - A）及置信度

        :param repr_a: 姿态 A 的统计表示
        :param repr_b: 姿态 B 的统计表示

        :param joints: 三个关节索引的元组
        :return: (raw_diff, confidence) 角度差值和置信度的元组
        """
        mean_angle_a = self._calc_angle(repr_a["mean_pose"], joints)
        mean_angle_b = self._calc_angle(repr_b["mean_pose"], joints)
        raw_diff = mean_angle_b - mean_angle_a

        # 逐帧置信度
        n = min(len(repr_a["skeleton"]), len(repr_b["skeleton"]))
        if n > 0:
            idx_a = np.linspace(0, len(repr_a["skeleton"]) - 1, n, dtype=int)
            idx_b = np.linspace(0, len(repr_b["skeleton"]) - 1, n, dtype=int)
            frame_diffs = []
            for ia, ib in zip(idx_a, idx_b):
                aa = self._calc_angle(repr_a["skeleton"][ia], joints)
                ab = self._calc_angle(repr_b["skeleton"][ib], joints)
                frame_diffs.append(ab - aa)
            frame_diffs = np.array(frame_diffs)
            if abs(raw_diff) > 1e-6:
                confidence = float(np.mean(
                    np.sign(frame_diffs) == np.sign(raw_diff)
                ))
            else:
                confidence = 0.5
        else:
            confidence = 0.5

        return raw_diff, confidence

    @staticmethod
    def _calc_angle(pose: np.ndarray, joints: tuple) -> float:
        """
        三点夹角（度）

        :param pose: (25, 3) 单帧姿态数组
        :param joints: 三个关节索引的元组 (j1, jv, j2)
        :return: 三点夹角的角度值（浮点数）
        """
        j1, jv, j2 = joints
        v1 = pose[j1] - pose[jv]
        v2 = pose[j2] - pose[jv]
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    # ----------------------------------------------------------
    # 距离 paircode
    # ----------------------------------------------------------

    def _compute_distance_diff(
        self,
        repr_a: dict,
        repr_b: dict,
        j1: int,
        j2: int,
    ) -> tuple[float, float]:
        """
        计算两关节间距离差值（B - A）

        :param repr_a: 姿态 A 的统计表示
        :param repr_b: 姿态 B 的统计表示

        :param j1: 第一个关节索引
        :param j2: 第二个关节索引
        :return: (raw_diff, confidence) 距离差值和置信度的元组
        """
        dist_a = float(np.linalg.norm(
            repr_a["mean_pose"][j1] - repr_a["mean_pose"][j2]
        ))
        dist_b = float(np.linalg.norm(
            repr_b["mean_pose"][j1] - repr_b["mean_pose"][j2]
        ))
        raw_diff = dist_b - dist_a

        # 逐帧置信度
        n = min(len(repr_a["skeleton"]), len(repr_b["skeleton"]))
        if n > 0:
            idx_a = np.linspace(0, len(repr_a["skeleton"]) - 1, n, dtype=int)
            idx_b = np.linspace(0, len(repr_b["skeleton"]) - 1, n, dtype=int)
            frame_diffs = []
            for ia, ib in zip(idx_a, idx_b):
                da = np.linalg.norm(
                    repr_a["skeleton"][ia][j1] - repr_a["skeleton"][ia][j2]
                )
                db = np.linalg.norm(
                    repr_b["skeleton"][ib][j1] - repr_b["skeleton"][ib][j2]
                )
                frame_diffs.append(db - da)
            frame_diffs = np.array(frame_diffs)
            if abs(raw_diff) > 1e-6:
                confidence = float(np.mean(
                    np.sign(frame_diffs) == np.sign(raw_diff)
                ))
            else:
                confidence = 0.5
        else:
            confidence = 0.5

        return raw_diff, confidence

    # ----------------------------------------------------------
    # 相对位置 paircode
    # ----------------------------------------------------------

    def _compute_position_diff(
        self,
        repr_a: dict,
        repr_b: dict,
        joint_idx: int,
        kind: PaircodeKind,
    ) -> tuple[float, float]:
        """
        计算关键点相对于脊柱底部(joint 0)在某轴上的位移差（B - A）。
        对于 joint 0 本身，使用绝对位置差。

        :param repr_a: 姿态 A 的统计表示
        :param repr_b: 姿态 B 的统计表示

        :param joint_idx: 关节索引
        :param kind: PaircodeKind 枚举，指定轴向
        :return: (raw_diff, confidence) 位移差值和置信度的元组
        """
        axis_map = {
            PaircodeKind.RELATIVE_POS_X: 0,
            PaircodeKind.RELATIVE_POS_Y: 1,
            PaircodeKind.RELATIVE_POS_Z: 2,
        }
        axis = axis_map[kind]

        if joint_idx == 0:
            # 躯干中心用绝对位置
            val_a = float(repr_a["mean_pose"][0][axis])
            val_b = float(repr_b["mean_pose"][0][axis])
        else:
            # 其他关节相对于脊柱底部
            val_a = float(
                repr_a["mean_pose"][joint_idx][axis]
                - repr_a["mean_pose"][0][axis]
            )
            val_b = float(
                repr_b["mean_pose"][joint_idx][axis]
                - repr_b["mean_pose"][0][axis]
            )

        raw_diff = val_b - val_a

        # 简化置信度：基于标准差判断
        std_a = float(repr_a["joint_std"][joint_idx][axis])
        std_b = float(repr_b["joint_std"][joint_idx][axis])
        avg_std = (std_a + std_b) / 2
        if avg_std > 1e-6 and abs(raw_diff) > 1e-6:
            # 差值相对于波动的比值越大，置信度越高
            snr = abs(raw_diff) / avg_std
            confidence = float(min(1.0, snr / 3.0))
        else:
            confidence = 0.5 if abs(raw_diff) < 1e-6 else 0.8

        return raw_diff, confidence

    # ----------------------------------------------------------
    # 躯干倾斜 paircode
    # ----------------------------------------------------------

    def _compute_incline_diff(
        self,
        repr_a: dict,
        repr_b: dict,
        kind: PaircodeKind,
    ) -> tuple[float, float]:
        """
        计算躯干倾斜角变化

        :param repr_a: 姿态 A 的统计表示
        :param repr_b: 姿态 B 的统计表示

        :param kind: PaircodeKind 枚举，BODY_INCLINE_X 或 BODY_INCLINE_Y
        :return: (raw_diff, confidence) 倾斜角差值和置信度的元组
        """
        angle_a = self._calc_incline(repr_a["mean_pose"], kind)
        angle_b = self._calc_incline(repr_b["mean_pose"], kind)
        raw_diff = angle_b - angle_a
        return raw_diff, 0.8  # 简化置信度

    @staticmethod
    def _calc_incline(pose: np.ndarray, kind: PaircodeKind) -> float:
        """
        计算躯干倾斜角。
        incline_x（前后倾斜）：脊柱方向与 Y 轴在 YZ 平面的夹角
        incline_y（左右旋转）：双肩连线在 XZ 平面相对于 X 轴的角度

        :param pose: (25, 3) 单帧姿态数组
        :param kind: PaircodeKind 枚举，BODY_INCLINE_X 或 BODY_INCLINE_Y
        :return: 倾斜角的角度值（浮点数）
        """
        spine_base = pose[0]   # 脊柱底部
        spine_top = pose[20]   # 脊柱肩部
        spine_vec = spine_top - spine_base

        if kind == PaircodeKind.BODY_INCLINE_X:
            # 在 YZ 平面：前后倾斜
            # 角度 = atan2(Z分量, Y分量)，正值为前倾
            angle = float(np.degrees(np.arctan2(spine_vec[2], spine_vec[1] + 1e-8)))
            return angle
        else:
            # 双肩连线在 XZ 平面的角度
            l_shoulder = pose[4]
            r_shoulder = pose[8]
            shoulder_vec = r_shoulder - l_shoulder
            angle = float(np.degrees(
                np.arctan2(shoulder_vec[2], shoulder_vec[0] + 1e-8)
            ))
            return angle

    # ----------------------------------------------------------
    # Posecode 计算（单姿态绝对描述）
    # ----------------------------------------------------------

    def _compute_posecodes(
        self,
        repr_data: dict,
    ) -> list[ComputedPosecode]:
        """
        为单个姿态计算所有 posecodes

        :param repr_data: 姿态的统计表示字典
        :return: ComputedPosecode 对象列表
        """
        pose = repr_data["mean_pose"]  # (25, 3)
        results = []
        for pdef in self.posecode_defs:
            op = self.posecode_operators[pdef.operator_key]
            raw_value = self._compute_posecode_value(pose, pdef, op)
            category = self._discretize_posecode(raw_value, op)
            results.append(ComputedPosecode(
                operator_key=pdef.operator_key,
                label=pdef.label,
                body_part=pdef.body_part,
                category=category,
                raw_value=float(raw_value),
                joints=pdef.joints,
            ))
        return results

    def _compute_posecode_value(
        self,
        pose: np.ndarray,
        pdef: PosecodeEntry,
        op: "PosecodeOperator",
    ) -> float:
        """
        计算单条 posecode 的原始值

        :param pose: (25, 3) 单帧姿态数组
        :param pdef: posecode 定义条目

        :param op: PosecodeOperator 算子配置
        :return: 计算得到的原始浮点值
        """
        kind = op.kind

        if kind == PosecodeKind.JOINT_ANGLE:
            return self._calc_angle(pose, pdef.joints)

        elif kind == PosecodeKind.JOINT_DISTANCE:
            j1, j2 = pdef.joints
            return float(np.linalg.norm(pose[j1] - pose[j2]))

        elif kind == PosecodeKind.JOINT_HEIGHT:
            # 手高度：关节 Y 相对于身体高度的比例
            joint_idx = pdef.joints[0]
            spine_base_y = pose[0][1]
            head_y = pose[3][1]
            body_h = abs(head_y - spine_base_y) + 1e-6
            joint_y = pose[joint_idx][1]
            return float((joint_y - spine_base_y) / body_h)

        elif kind == PosecodeKind.BODY_INCLINE:
            # 躯干倾斜角（与垂直方向的夹角）
            spine_base = pose[pdef.joints[0]]
            spine_top = pose[pdef.joints[1]]
            spine_vec = spine_top - spine_base
            # 与 Y 轴正方向的夹角
            y_axis = np.array([0.0, 1.0, 0.0])
            cos_a = np.dot(spine_vec, y_axis) / (
                np.linalg.norm(spine_vec) + 1e-8
            )
            return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

        elif kind == PosecodeKind.BODY_HEIGHT:
            # 身体高度比：当前脊柱底部 Y 相对站立时的比例
            # 用脊柱底部到头部的距离 / 全身最大 Y 跨度近似
            spine_base_y = pose[0][1]
            head_y = pose[3][1]
            foot_y = min(pose[15][1], pose[19][1])
            full_height = abs(head_y - foot_y) + 1e-6
            current_height = abs(spine_base_y - foot_y)
            return float(current_height / full_height)

        return 0.0

    @staticmethod
    def _discretize_posecode(value: float, operator) -> str:
        """
        将连续值映射到 posecode 离散类别

        :param value: 连续原始值
        :param operator: PosecodeOperator 算子配置
        :return: 离散类别标签字符串
        """
        for i, threshold in enumerate(operator.thresholds):
            if value < threshold:
                return operator.categories[i]
        return operator.categories[-1]

    # ----------------------------------------------------------
    # 离散化
    # ----------------------------------------------------------

    @staticmethod
    def _add_noise(value: float, noise_tolerance: float) -> float:
        """
        添加随机噪声以模拟人类主观性（参考 PoseFix 源码）。
        在测量值上添加 [-noise_tolerance, +noise_tolerance] 范围内的随机偏移。

        :param value: 原始测量值
        :param noise_tolerance: 最大随机偏移量
        :return: 添加噪声后的值
        """
        if noise_tolerance > 0:
            offset = (np.random.rand() * 2 - 1) * noise_tolerance
            return value + offset
        return value

    @staticmethod
    def _discretize(value: float, operator, add_noise: bool = True) -> str:
        """
        将连续值映射到离散类别。

        :param value: 连续值
        :param operator: PaircodeOperator 配置

        :param add_noise: 是否添加随机噪声（默认 True）
        :return: 离散类别标签
        """
        # 添加随机噪声模拟人类主观性
        if add_noise:
            value = PaircodeEngine._add_noise(value, operator.noise_tolerance)

        # 阈值分类
        for i, threshold in enumerate(operator.thresholds):
            if value < threshold:
                return operator.categories[i]
        return operator.categories[-1]

    # ----------------------------------------------------------
    # Super-paircode 推理
    # ----------------------------------------------------------

    def _infer_super_paircodes(
        self,
        elementary: list[ComputedPaircode],
        posecodes_a: list[ComputedPosecode],
        posecodes_b: list[ComputedPosecode],
    ) -> list[ComputedSuperPaircode]:
        """
        根据规则从 elementary paircodes + posecodes 推理 super-paircodes

        :param elementary: 已计算的 elementary paircode 列表
        :param posecodes_a: 姿态 A 的 posecode 列表

        :param posecodes_b: 姿态 B 的 posecode 列表
        :return: 推理得到的 ComputedSuperPaircode 列表
        """
        # 构建 posecode 索引便于快速查找
        pc_index_a = {(p.label, p.operator_key): p for p in posecodes_a}
        pc_index_b = {(p.label, p.operator_key): p for p in posecodes_b}

        supers = []
        for rule in self.super_rules:
            # 检查 paircode 条件
            matched = []
            all_matched = True
            for req in rule.required_paircodes:
                found = False
                for code in elementary:
                    if (code.focus_body_part == req["focus"]
                            and code.kind == req["kind"]
                            and req["category_contains"] in code.category):
                        matched.append(code)
                        found = True
                        break
                if not found:
                    all_matched = False
                    break

            if not all_matched:
                continue

            # 检查 posecode 条件（PoseFix 的 super-paircode 核心增强）
            posecode_ok = True
            for preq in rule.required_posecodes:
                pose_target = preq.get("pose", "b")
                if pose_target == "a":
                    index = pc_index_a
                elif pose_target == "b":
                    index = pc_index_b
                else:  # "both"
                    # 两者都需满足
                    key = (preq["label"], preq["operator_key"])
                    pa = pc_index_a.get(key)
                    pb = pc_index_b.get(key)
                    if (pa is None or pa.category not in preq["category_in"]
                            or pb is None
                            or pb.category not in preq["category_in"]):
                        posecode_ok = False
                        break
                    continue

                key = (preq["label"], preq["operator_key"])
                pc = index.get(key)
                if pc is None or pc.category not in preq["category_in"]:
                    posecode_ok = False
                    break

            if not posecode_ok:
                continue

            supers.append(ComputedSuperPaircode(
                name=rule.name,
                interpretation=rule.result_interpretation,
                focus_body_part=rule.focus_body_part,
                supporting_paircodes=matched,
            ))
        return supers
