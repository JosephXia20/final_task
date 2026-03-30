"""
Paircode 分类体系定义

参考 PoseFix 论文的 Automatic Comparative Pipeline，
定义三种基本 paircode（角度/距离/位置）、离散化阈值、
关节组合、肢体分组、对称映射、super-paircode 规则和中文模板句。
"""
from dataclasses import dataclass, field
from enum import Enum


# ============================================================
# 1. Paircode 算子类型
# ============================================================

class PaircodeKind(str, Enum):
    ANGLE = "angle"
    DISTANCE = "distance"
    RELATIVE_POS_X = "rel_pos_x"
    RELATIVE_POS_Y = "rel_pos_y"
    RELATIVE_POS_Z = "rel_pos_z"
    BODY_INCLINE_X = "incline_x"     # 躯干前后倾斜变化
    BODY_INCLINE_Y = "incline_y"     # 躯干左右旋转变化


# ============================================================
# 2. 离散化配置
# ============================================================

@dataclass
class PaircodeOperator:
    """一个 paircode 算子的离散化配置"""
    kind: PaircodeKind
    unit: str
    categories: list[str]
    thresholds: list[float]
    noise_tolerance: float = 0.0


PAIRCODE_OPERATORS: dict[PaircodeKind, PaircodeOperator] = {
    # 参考 PoseFix 源码 corrective_data.py
    # 角度：7级分类，阈值 [-80, -45, -18, 18, 45, 80]，随机偏移 ±5°
    PaircodeKind.ANGLE: PaircodeOperator(
        kind=PaircodeKind.ANGLE,
        unit="deg",
        categories=["弯曲大幅减小", "弯曲明显减小", "弯曲略微减小", "基本不变",
                   "弯曲略微增大", "弯曲明显增大", "弯曲大幅增大"],
        thresholds=[-80.0, -45.0, -18.0, 18.0, 45.0, 80.0],
        noise_tolerance=5.0,
    ),
    # 距离：5级分类，阈值 [-0.40, -0.1, 0.1, 0.40]，随机偏移 ±0.05m
    PaircodeKind.DISTANCE: PaircodeOperator(
        kind=PaircodeKind.DISTANCE,
        unit="m",
        categories=["明显靠近", "靠近", "基本不变", "远离", "明显远离"],
        thresholds=[-0.40, -0.10, 0.10, 0.40],
        noise_tolerance=0.05,
    ),
    # 相对位置X：5级分类，阈值 [-0.40, -0.15, 0.15, 0.40]，随机偏移 ±0.05m
    PaircodeKind.RELATIVE_POS_X: PaircodeOperator(
        kind=PaircodeKind.RELATIVE_POS_X,
        unit="m",
        categories=["明显偏左", "偏左", "基本不变", "偏右", "明显偏右"],
        thresholds=[-0.40, -0.15, 0.15, 0.40],
        noise_tolerance=0.05,
    ),
    # 相对位置Y：5级分类，阈值 [-0.40, -0.15, 0.15, 0.40]，随机偏移 ±0.05m
    PaircodeKind.RELATIVE_POS_Y: PaircodeOperator(
        kind=PaircodeKind.RELATIVE_POS_Y,
        unit="m",
        categories=["明显偏低", "偏低", "基本不变", "偏高", "明显偏高"],
        thresholds=[-0.40, -0.15, 0.15, 0.40],
        noise_tolerance=0.05,
    ),
    # 相对位置Z：5级分类，阈值 [-0.40, -0.15, 0.15, 0.40]，随机偏移 ±0.05m
    PaircodeKind.RELATIVE_POS_Z: PaircodeOperator(
        kind=PaircodeKind.RELATIVE_POS_Z,
        unit="m",
        categories=["明显偏后", "偏后", "基本不变", "偏前", "明显偏前"],
        thresholds=[-0.40, -0.15, 0.15, 0.40],
        noise_tolerance=0.05,
    ),
    # 躯干倾斜X：5级分类，阈值 [-45, -20, 20, 45]，随机偏移 ±5°
    PaircodeKind.BODY_INCLINE_X: PaircodeOperator(
        kind=PaircodeKind.BODY_INCLINE_X,
        unit="deg",
        categories=["后仰明显增大", "后仰略微增大", "基本不变", "前倾略微增大", "前倾明显增大"],
        thresholds=[-45.0, -20.0, 20.0, 45.0],
        noise_tolerance=5.0,
    ),
    # 躯干倾斜Y：5级分类，阈值 [-45, -20, 20, 45]，随机偏移 ±5°
    PaircodeKind.BODY_INCLINE_Y: PaircodeOperator(
        kind=PaircodeKind.BODY_INCLINE_Y,
        unit="deg",
        categories=["左旋明显增大", "左旋略微增大", "基本不变", "右旋略微增大", "右旋明显增大"],
        thresholds=[-45.0, -20.0, 20.0, 45.0],
        noise_tolerance=5.0,
    ),
}


# ============================================================
# 3. Elementary Paircode 定义
# ============================================================

@dataclass
class PaircodeEntry:
    """单条 paircode 定义"""
    kind: PaircodeKind
    joints: tuple
    focus_body_part: str
    limb_entity: str


# --- 角度 paircode (9 条) ---
ANGLE_PAIRCODES: list[PaircodeEntry] = [
    PaircodeEntry(PaircodeKind.ANGLE, (4, 5, 6),    "左肘", "左臂"),
    PaircodeEntry(PaircodeKind.ANGLE, (8, 9, 10),   "右肘", "右臂"),
    PaircodeEntry(PaircodeKind.ANGLE, (20, 4, 5),   "左肩", "左臂"),
    PaircodeEntry(PaircodeKind.ANGLE, (20, 8, 9),   "右肩", "右臂"),
    PaircodeEntry(PaircodeKind.ANGLE, (12, 13, 14), "左膝", "左腿"),
    PaircodeEntry(PaircodeKind.ANGLE, (16, 17, 18), "右膝", "右腿"),
    PaircodeEntry(PaircodeKind.ANGLE, (0, 12, 13),  "左髋", "左腿"),
    PaircodeEntry(PaircodeKind.ANGLE, (0, 16, 17),  "右髋", "右腿"),
    PaircodeEntry(PaircodeKind.ANGLE, (0, 1, 20),   "躯干", "躯干"),
]

# --- 距离 paircode (11 条) ---
DISTANCE_PAIRCODES: list[PaircodeEntry] = [
    PaircodeEntry(PaircodeKind.DISTANCE, (7, 11),  "双手",       "上肢"),
    PaircodeEntry(PaircodeKind.DISTANCE, (5, 9),   "双肘",       "上肢"),
    PaircodeEntry(PaircodeKind.DISTANCE, (4, 8),   "双肩",       "躯干"),
    PaircodeEntry(PaircodeKind.DISTANCE, (13, 17), "双膝",       "下肢"),
    PaircodeEntry(PaircodeKind.DISTANCE, (15, 19), "双脚",       "下肢"),
    PaircodeEntry(PaircodeKind.DISTANCE, (7, 0),   "左手与躯干", "左臂"),
    PaircodeEntry(PaircodeKind.DISTANCE, (11, 0),  "右手与躯干", "右臂"),
    PaircodeEntry(PaircodeKind.DISTANCE, (15, 0),  "左脚与躯干", "左腿"),
    PaircodeEntry(PaircodeKind.DISTANCE, (19, 0),  "右脚与躯干", "右腿"),
    PaircodeEntry(PaircodeKind.DISTANCE, (7, 3),   "左手与头部", "左臂"),
    PaircodeEntry(PaircodeKind.DISTANCE, (11, 3),  "右手与头部", "右臂"),
]

# --- 相对位置 paircode (30 条 = 10 关节 × 3 轴) ---
POSITION_TRACKED_JOINTS: list[tuple[int, str, str]] = [
    (4,  "左肩",   "左臂"),
    (8,  "右肩",   "右臂"),
    (7,  "左手",   "左臂"),
    (11, "右手",   "右臂"),
    (13, "左膝",   "左腿"),
    (17, "右膝",   "右腿"),
    (15, "左脚",   "左腿"),
    (19, "右脚",   "右腿"),
    (3,  "头部",   "头颈"),
    (0,  "躯干中心", "躯干"),
]

POSITION_PAIRCODES: list[PaircodeEntry] = []
for _jidx, _pname, _limb in POSITION_TRACKED_JOINTS:
    for _axis_kind in [PaircodeKind.RELATIVE_POS_X,
                       PaircodeKind.RELATIVE_POS_Y,
                       PaircodeKind.RELATIVE_POS_Z]:
        POSITION_PAIRCODES.append(
            PaircodeEntry(_axis_kind, (_jidx,), _pname, _limb)
        )

# --- 躯干倾斜 paircode (2 条) ---
INCLINE_PAIRCODES: list[PaircodeEntry] = [
    PaircodeEntry(PaircodeKind.BODY_INCLINE_X, (4, 8, 0, 14, 18), "躯干", "躯干"),
    PaircodeEntry(PaircodeKind.BODY_INCLINE_Y, (4, 8, 0, 14, 18), "躯干", "躯干"),
]

# 全部 elementary paircode
ALL_ELEMENTARY_PAIRCODES: list[PaircodeEntry] = (
    ANGLE_PAIRCODES + DISTANCE_PAIRCODES +
    POSITION_PAIRCODES + INCLINE_PAIRCODES
)


# ============================================================
# 4. 对称映射（Symmetry-based aggregation）
# ============================================================

SYMMETRIC_ENTITY_PAIRS: list[tuple[str, str, str]] = [
    ("左臂", "右臂", "双臂"),
    ("左腿", "右腿", "双腿"),
    ("左肩", "右肩", "双肩"),
    ("左肘", "右肘", "双肘"),
    ("左膝", "右膝", "双膝"),
    ("左手", "右手", "双手"),
    ("左脚", "右脚", "双脚"),
    ("左髋", "右髋", "双髋"),
]


# ============================================================
# 6. Super-paircode 规则
# ============================================================

@dataclass
class SuperPaircodeRule:
    """
    从 elementary paircodes + posecodes 推理 super-paircode 的规则。

    PoseFix 论文的 super-paircode 同时检查:
    - posecode 条件（绝对状态，如"膝盖处于弯曲状态"）
    - paircode 条件（相对变化，如"膝盖弯曲增大"）
    """
    name: str
    required_paircodes: list[dict]
    result_interpretation: str
    focus_body_part: str
    required_posecodes: list[dict] = field(default_factory=list)
    # required_posecodes 格式:
    # {"label": "左膝", "operator_key": "knee_angle",
    #  "category_in": ["弯曲", "非常弯曲"], "pose": "b"}
    # pose: "a" 检查姿态A, "b" 检查姿态B, "both" 两者都需满足


SUPER_PAIRCODE_RULES: list[SuperPaircodeRule] = [
    SuperPaircodeRule(
        name="左腿伸直",
        required_paircodes=[
            {"focus": "左膝", "kind": "angle", "category_contains": "减小"},
        ],
        result_interpretation="B的左腿比A更伸直",
        focus_body_part="左腿",
        required_posecodes=[
            {"label": "左膝", "operator_key": "knee_angle",
             "category_in": ["伸直", "微弯"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="右腿伸直",
        required_paircodes=[
            {"focus": "右膝", "kind": "angle", "category_contains": "减小"},
        ],
        result_interpretation="B的右腿比A更伸直",
        focus_body_part="右腿",
        required_posecodes=[
            {"label": "右膝", "operator_key": "knee_angle",
             "category_in": ["伸直", "微弯"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="左臂伸直",
        required_paircodes=[
            {"focus": "左肘", "kind": "angle", "category_contains": "减小"},
        ],
        result_interpretation="B的左臂比A更伸直",
        focus_body_part="左臂",
        required_posecodes=[
            {"label": "左肘", "operator_key": "elbow_angle",
             "category_in": ["伸直", "微弯"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="右臂伸直",
        required_paircodes=[
            {"focus": "右肘", "kind": "angle", "category_contains": "减小"},
        ],
        result_interpretation="B的右臂比A更伸直",
        focus_body_part="右臂",
        required_posecodes=[
            {"label": "右肘", "operator_key": "elbow_angle",
             "category_in": ["伸直", "微弯"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="双手举高",
        required_paircodes=[
            {"focus": "左手", "kind": "rel_pos_y", "category_contains": "偏高"},
            {"focus": "右手", "kind": "rel_pos_y", "category_contains": "偏高"},
        ],
        result_interpretation="B的双手比A举得更高",
        focus_body_part="上肢",
        required_posecodes=[
            {"label": "左手高度", "operator_key": "hand_height",
             "category_in": ["胸部附近", "高于头部"], "pose": "b"},
            {"label": "右手高度", "operator_key": "hand_height",
             "category_in": ["胸部附近", "高于头部"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="躯干前倾",
        required_paircodes=[
            {"focus": "躯干", "kind": "incline_x", "category_contains": "前倾"},
        ],
        result_interpretation="B的躯干比A更前倾",
        focus_body_part="躯干",
        required_posecodes=[
            {"label": "躯干倾斜", "operator_key": "trunk_incline",
             "category_in": ["微前倾", "前倾", "大幅前倾"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="深蹲加深",
        required_paircodes=[
            {"focus": "左膝", "kind": "angle", "category_contains": "增大"},
            {"focus": "右膝", "kind": "angle", "category_contains": "增大"},
            {"focus": "躯干中心", "kind": "rel_pos_y", "category_contains": "偏低"},
        ],
        result_interpretation="B比A蹲得更深",
        focus_body_part="全身",
        required_posecodes=[
            {"label": "左膝", "operator_key": "knee_angle",
             "category_in": ["弯曲", "非常弯曲"], "pose": "b"},
            {"label": "右膝", "operator_key": "knee_angle",
             "category_in": ["弯曲", "非常弯曲"], "pose": "b"},
            {"label": "身体高度", "operator_key": "body_height",
             "category_in": ["深蹲状态", "半蹲状态"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="双手放低",
        required_paircodes=[
            {"focus": "左手", "kind": "rel_pos_y", "category_contains": "偏低"},
            {"focus": "右手", "kind": "rel_pos_y", "category_contains": "偏低"},
        ],
        result_interpretation="B的双手比A放得更低",
        focus_body_part="上肢",
        required_posecodes=[
            {"label": "左手高度", "operator_key": "hand_height",
             "category_in": ["低于腰部", "腰部附近"], "pose": "b"},
            {"label": "右手高度", "operator_key": "hand_height",
             "category_in": ["低于腰部", "腰部附近"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="步幅增大",
        required_paircodes=[
            {"focus": "双脚", "kind": "distance", "category_contains": "远离"},
        ],
        result_interpretation="B的步幅/站距比A更大",
        focus_body_part="下肢",
        required_posecodes=[
            {"label": "双脚距离", "operator_key": "feet_distance",
             "category_in": ["双脚分开", "双脚大幅分开"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="双臂展开",
        required_paircodes=[
            {"focus": "双手", "kind": "distance", "category_contains": "远离"},
            {"focus": "双肘", "kind": "distance", "category_contains": "远离"},
        ],
        result_interpretation="B的双臂比A展开更多",
        focus_body_part="上肢",
        required_posecodes=[
            {"label": "双手距离", "operator_key": "hands_distance",
             "category_in": ["双手分开", "双手大幅分开"], "pose": "b"},
        ],
    ),
    # --- 新增：结合 posecode 的 super-paircode ---
    SuperPaircodeRule(
        name="从弯曲变为深蹲",
        required_paircodes=[
            {"focus": "左膝", "kind": "angle", "category_contains": "增大"},
            {"focus": "右膝", "kind": "angle", "category_contains": "增大"},
        ],
        result_interpretation="B从站立进入深蹲，膝盖弯曲加深",
        focus_body_part="全身",
        required_posecodes=[
            {"label": "左膝", "operator_key": "knee_angle",
             "category_in": ["伸直", "微弯"], "pose": "a"},
            {"label": "左膝", "operator_key": "knee_angle",
             "category_in": ["弯曲", "非常弯曲"], "pose": "b"},
            {"label": "身体高度", "operator_key": "body_height",
             "category_in": ["站立状态"], "pose": "a"},
            {"label": "身体高度", "operator_key": "body_height",
             "category_in": ["深蹲状态", "半蹲状态"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="举臂过头",
        required_paircodes=[
            {"focus": "左手", "kind": "rel_pos_y", "category_contains": "偏高"},
            {"focus": "右手", "kind": "rel_pos_y", "category_contains": "偏高"},
        ],
        result_interpretation="B将双手从低处举过头顶",
        focus_body_part="上肢",
        required_posecodes=[
            {"label": "左手高度", "operator_key": "hand_height",
             "category_in": ["低于腰部", "腰部附近"], "pose": "a"},
            {"label": "左手高度", "operator_key": "hand_height",
             "category_in": ["高于头部"], "pose": "b"},
            {"label": "右手高度", "operator_key": "hand_height",
             "category_in": ["低于腰部", "腰部附近"], "pose": "a"},
            {"label": "右手高度", "operator_key": "hand_height",
             "category_in": ["高于头部"], "pose": "b"},
        ],
    ),
    SuperPaircodeRule(
        name="前倾触地",
        required_paircodes=[
            {"focus": "躯干", "kind": "incline_x", "category_contains": "前倾"},
            {"focus": "左手", "kind": "rel_pos_y", "category_contains": "偏低"},
        ],
        result_interpretation="B躯干前倾弯腰、手部接近地面",
        focus_body_part="全身",
        required_posecodes=[
            {"label": "躯干倾斜", "operator_key": "trunk_incline",
             "category_in": ["前倾", "大幅前倾"], "pose": "b"},
            {"label": "左手高度", "operator_key": "hand_height",
             "category_in": ["低于腰部"], "pose": "b"},
            {"label": "躯干", "operator_key": "spine_angle",
             "category_in": ["弯曲", "明显弯曲"], "pose": "b"},
        ],
    ),
]


# ============================================================
# 7. 中文模板句
# ============================================================

PAIRCODE_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "angle": {
        "弯曲明显减小": ["%s弯曲程度明显减小", "%s变得更加伸直"],
        "弯曲减小":     ["%s弯曲有所减小", "%s略微伸直"],
        "弯曲增大":     ["%s弯曲有所增大", "%s弯曲更深"],
        "弯曲明显增大": ["%s弯曲程度明显增大", "%s弯曲显著加深"],
    },
    "distance": {
        "明显靠近": ["%s之间距离明显缩短", "%s明显靠近"],
        "靠近":     ["%s之间距离有所缩短", "%s略有靠近"],
        "远离":     ["%s之间距离有所增大", "%s略有分开"],
        "明显远离": ["%s之间距离明显增大", "%s明显分开"],
    },
    "rel_pos_x": {
        "明显偏左": ["%s明显偏向左侧"],
        "偏左":     ["%s略偏向左侧"],
        "偏右":     ["%s略偏向右侧"],
        "明显偏右": ["%s明显偏向右侧"],
    },
    "rel_pos_y": {
        "明显偏低": ["%s位置明显偏低"],
        "偏低":     ["%s位置略低"],
        "偏高":     ["%s位置略高"],
        "明显偏高": ["%s位置明显偏高"],
    },
    "rel_pos_z": {
        "明显偏后": ["%s明显偏向后方"],
        "偏后":     ["%s略偏向后方"],
        "偏前":     ["%s略偏向前方"],
        "明显偏前": ["%s明显偏向前方"],
    },
    "incline_x": {
        "后仰增大": ["躯干后仰程度增大"],
        "前倾增大": ["躯干前倾程度增大"],
    },
    "incline_y": {
        "左旋增大": ["躯干向左旋转程度增大"],
        "右旋增大": ["躯干向右旋转程度增大"],
    },
}


# ============================================================
# 8. Posecode 体系（单姿态绝对描述，参考 PoseScript）
# ============================================================

class PosecodeKind(str, Enum):
    """Posecode 算子类型"""
    JOINT_ANGLE = "joint_angle"           # 关节弯曲程度
    JOINT_DISTANCE = "joint_distance"     # 两关节间距离
    JOINT_HEIGHT = "joint_height"         # 关节相对高度
    BODY_INCLINE = "body_incline"         # 躯干倾斜
    BODY_HEIGHT = "body_height"           # 身体整体高度（蹲/站）


@dataclass
class PosecodeOperator:
    """Posecode 离散化配置"""
    kind: PosecodeKind
    unit: str
    categories: list[str]
    thresholds: list[float]


POSECODE_OPERATORS: dict[str, PosecodeOperator] = {
    # --- 关节角度：四档 ---
    "elbow_angle": PosecodeOperator(
        kind=PosecodeKind.JOINT_ANGLE, unit="deg",
        categories=["非常弯曲", "弯曲", "微弯", "伸直"],
        thresholds=[80.0, 120.0, 160.0],
    ),
    "knee_angle": PosecodeOperator(
        kind=PosecodeKind.JOINT_ANGLE, unit="deg",
        categories=["非常弯曲", "弯曲", "微弯", "伸直"],
        thresholds=[80.0, 120.0, 160.0],
    ),
    "hip_angle": PosecodeOperator(
        kind=PosecodeKind.JOINT_ANGLE, unit="deg",
        categories=["非常弯曲", "弯曲", "微弯", "伸直"],
        thresholds=[90.0, 120.0, 150.0],
    ),
    "shoulder_angle": PosecodeOperator(
        kind=PosecodeKind.JOINT_ANGLE, unit="deg",
        categories=["下垂", "侧方", "抬起", "举过头"],
        thresholds=[60.0, 100.0, 140.0],
    ),
    "spine_angle": PosecodeOperator(
        kind=PosecodeKind.JOINT_ANGLE, unit="deg",
        categories=["明显弯曲", "弯曲", "基本挺直"],
        thresholds=[130.0, 160.0],
    ),
    # --- 关节间距：三/四档 ---
    "hands_distance": PosecodeOperator(
        kind=PosecodeKind.JOINT_DISTANCE, unit="m",
        categories=["双手靠拢", "双手中等距离", "双手分开", "双手大幅分开"],
        thresholds=[0.15, 0.40, 0.70],
    ),
    "feet_distance": PosecodeOperator(
        kind=PosecodeKind.JOINT_DISTANCE, unit="m",
        categories=["双脚并拢", "双脚适中", "双脚分开", "双脚大幅分开"],
        thresholds=[0.10, 0.30, 0.50],
    ),
    "hand_body_distance": PosecodeOperator(
        kind=PosecodeKind.JOINT_DISTANCE, unit="m",
        categories=["靠近躯干", "中等距离", "远离躯干"],
        thresholds=[0.20, 0.40],
    ),
    "hand_head_distance": PosecodeOperator(
        kind=PosecodeKind.JOINT_DISTANCE, unit="m",
        categories=["靠近头部", "中等距离", "远离头部"],
        thresholds=[0.20, 0.40],
    ),
    # --- 关节高度（Y 轴相对位置）---
    "hand_height": PosecodeOperator(
        kind=PosecodeKind.JOINT_HEIGHT, unit="ratio",
        categories=["低于腰部", "腰部附近", "胸部附近", "高于头部"],
        thresholds=[0.3, 0.55, 0.85],
    ),
    # --- 躯干倾斜 ---
    "trunk_incline": PosecodeOperator(
        kind=PosecodeKind.BODY_INCLINE, unit="deg",
        categories=["直立", "微前倾", "前倾", "大幅前倾"],
        thresholds=[10.0, 25.0, 45.0],
    ),
    # --- 身体高度（蹲站）---
    "body_height": PosecodeOperator(
        kind=PosecodeKind.BODY_HEIGHT, unit="ratio",
        categories=["深蹲状态", "半蹲状态", "站立状态"],
        thresholds=[0.65, 0.85],
    ),
}


@dataclass
class PosecodeEntry:
    """单条 posecode 定义"""
    operator_key: str       # 对应 POSECODE_OPERATORS 的 key
    joints: tuple           # 涉及的关节
    label: str              # 描述标签（如"左肘"、"双手距离"）
    body_part: str          # 所属身体部位


# --- Posecode 定义列表 ---
ALL_POSECODES: list[PosecodeEntry] = [
    # 角度 posecodes
    PosecodeEntry("elbow_angle",    (4, 5, 6),    "左肘", "左臂"),
    PosecodeEntry("elbow_angle",    (8, 9, 10),   "右肘", "右臂"),
    PosecodeEntry("knee_angle",     (12, 13, 14), "左膝", "左腿"),
    PosecodeEntry("knee_angle",     (16, 17, 18), "右膝", "右腿"),
    PosecodeEntry("hip_angle",      (0, 12, 13),  "左髋", "左腿"),
    PosecodeEntry("hip_angle",      (0, 16, 17),  "右髋", "右腿"),
    PosecodeEntry("shoulder_angle", (20, 4, 5),   "左肩", "左臂"),
    PosecodeEntry("shoulder_angle", (20, 8, 9),   "右肩", "右臂"),
    PosecodeEntry("spine_angle",    (0, 1, 20),   "躯干", "躯干"),
    # 距离 posecodes
    PosecodeEntry("hands_distance",     (7, 11),  "双手距离",     "上肢"),
    PosecodeEntry("feet_distance",      (15, 19), "双脚距离",     "下肢"),
    PosecodeEntry("hand_body_distance", (7, 0),   "左手与躯干距离", "左臂"),
    PosecodeEntry("hand_body_distance", (11, 0),  "右手与躯干距离", "右臂"),
    PosecodeEntry("hand_head_distance", (7, 3),   "左手与头部距离", "左臂"),
    PosecodeEntry("hand_head_distance", (11, 3),  "右手与头部距离", "右臂"),
    # 高度 posecodes
    PosecodeEntry("hand_height", (7,),  "左手高度", "左臂"),
    PosecodeEntry("hand_height", (11,), "右手高度", "右臂"),
    # 躯干倾斜 posecode
    PosecodeEntry("trunk_incline", (0, 20), "躯干倾斜", "躯干"),
    # 身体高度 posecode
    PosecodeEntry("body_height", (0,), "身体高度", "全身"),
]
