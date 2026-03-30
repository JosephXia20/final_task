"""
Pydantic 数据模型定义
"""
from pydantic import BaseModel


class SkeletonData(BaseModel):
    """骨架帧序列数据"""
    frames: list[list[list[float]]]  # (T, 25, 3)
    num_frames: int


class EmgData(BaseModel):
    """EMG 波形数据（8通道真实肌电信号，0=最弱 12=最强）"""
    channels: list[list[float]]  # (C, T) 多通道波形
    channel_names: list[str]
    num_samples: int


class SampleData(BaseModel):
    """单个样本的完整数据"""
    index: int
    name: str
    action_class: int
    action_label: str
    skeleton: SkeletonData
    emg: EmgData


class PairData(BaseModel):
    """一对样本的数据"""
    action_label: str
    sample_a: SampleData
    sample_b: SampleData


# ============================================================
# 结构化 Paircode 标注模型
# ============================================================

class PaircodeItem(BaseModel):
    """单条 elementary paircode"""
    kind: str                     # "angle" / "distance" / "rel_pos_x" / ...
    focus_body_part: str          # 描述主体（如"左肘"、"双手"）
    limb_entity: str              # 所属肢体（如"左臂"、"上肢"）
    category: str                 # 离散语义类别（如"弯曲增大"）
    raw_value: float              # 原始数值差（B - A）
    confidence: float             # 帧间一致性置信度 [0, 1]


class PosecodeItem(BaseModel):
    """单条 posecode（单姿态绝对描述，参考 PoseScript）"""
    operator_key: str             # 算子类型（如"elbow_angle"）
    label: str                    # 描述标签（如"左肘"）
    body_part: str                # 所属身体部位
    category: str                 # 离散语义类别（如"弯曲"、"伸直"）
    raw_value: float              # 原始计算值


class SuperPaircodeItem(BaseModel):
    """super-paircode（高级语义推断）"""
    name: str                     # 规则名称
    interpretation: str           # 推断语义
    focus_body_part: str


class AggregatedDifference(BaseModel):
    """聚合后的差异描述单元"""
    aggregation_type: str         # "super"/"symmetry"/"keypoint"/"entity"/"none"
    body_part: str                # 聚合后的描述主体
    description: str              # 中文描述片段
    severity: str                 # "significant"/"moderate"/"mild"


class StructuredAnnotations(BaseModel):
    """完整的结构化标注（用于 Qwen 训练数据）"""
    action_label: str
    sample_a_name: str
    sample_b_name: str
    posecodes_a: list[PosecodeItem]         # 姿态A的绝对描述
    posecodes_b: list[PosecodeItem]         # 姿态B的绝对描述
    elementary_paircodes: list[PaircodeItem]
    super_paircodes: list[SuperPaircodeItem]
    aggregated_differences: list[AggregatedDifference]
    template_summary: str
    emg_tags: list[str]
    pose_tags: list[str]


# ============================================================
# 初始标注（向后兼容 + 可选结构化数据）
# ============================================================

class InitialAnnotations(BaseModel):
    """初始标注（自动生成的差异标签）"""
    pose_tags: list[str]
    emg_tags: list[str]
    structured: StructuredAnnotations | None = None


class GenerateRequest(BaseModel):
    """生成描述请求"""
    index_a: int
    index_b: int
    initial_annotations: InitialAnnotations | None = None


class GeneratedReport(BaseModel):
    """LLM 生成的最终标注文本"""
    text: str


class DatasetOverview(BaseModel):
    """数据集概览"""
    total_samples: int
    num_classes: int
    action_labels: dict[str, str]
    total_pairs: int
    pairs_cross_date: int
    pairs_same_day: int
    action_ids: list[str] = []
