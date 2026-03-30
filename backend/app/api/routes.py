"""
API 路由
"""
from fastapi import APIRouter, HTTPException
from ..models.schemas import (
    PairData, SampleData, SkeletonData, EmgData,
    InitialAnnotations, GenerateRequest, GeneratedReport,
    DatasetOverview, StructuredAnnotations,
)
from ..services.data_service import data_service
from ..services.motion_analysis import motion_analysis_service
from ..services.llm_service import llm_service

router = APIRouter()


def _build_sample_data(index: int) -> SampleData:
    """
    构建单个样本的完整数据

    :param index: 样本在数据集中的索引
    :return: 包含骨架、肌电等完整信息的 SampleData 对象
    """
    skeleton = data_service.get_valid_skeleton(index)
    # 降采样，最多保留 300 帧
    if len(skeleton) > 300:
        step = len(skeleton) // 300
        skeleton = skeleton[::step]

    emg = data_service.get_sample_emg(index)
    _, action_id, _ = data_service.get_parsed_name(index)

    return SampleData(
        index=index,
        name=data_service.get_sample_name(index),
        action_class=int(action_id),
        action_label=f"动作 {action_id}",
        skeleton=SkeletonData(
            frames=skeleton.tolist(),
            num_frames=len(skeleton),
        ),
        emg=EmgData(**emg),
    )


@router.get("/dataset/info", response_model=DatasetOverview)
async def get_dataset_info(action_id: str = ""):
    """
    获取数据集概览

    :param action_id: 筛选特定动作ID，空字符串表示全部
    :return: 数据集概览信息，包括样本总数、类别数、配对数等
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    return DatasetOverview(
        total_samples=data_service.num_samples,
        num_classes=data_service.num_classes,
        action_labels={aid: f"动作 {aid}" for aid in data_service.get_all_action_ids()},
        total_pairs=data_service.num_pairs,
        pairs_cross_date=data_service.num_pairs_by_mode("cross_date", action_id),
        pairs_same_day=data_service.num_pairs_by_mode("same_day", action_id),
        action_ids=data_service.get_all_action_ids(),
    )


@router.get("/pair")
async def get_pair(page: int = 0, mode: str = "cross_date", action_id: str = ""):
    """
    按页获取一对样本用于对比标注。
    mode: cross_date = 跨日期对比同一动作ID
          same_day   = 同日期对比同一动作的不同完成序数
    action_id: 筛选特定动作ID（三位数编号），空字符串表示全部

    :param page: 页码，从0开始
    :param mode: 配对模式，cross_date 或 same_day

    :param action_id: 筛选特定动作ID，空字符串表示全部
    :return: 包含两个样本完整数据的 PairData 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    total = data_service.num_pairs_by_mode(mode, action_id)
    if total == 0:
        raise HTTPException(status_code=404, detail="该模式下无可用样本对")

    aid, idx_a, idx_b = data_service.get_pair(page, mode, action_id)

    sample_a = _build_sample_data(idx_a)
    sample_b = _build_sample_data(idx_b)

    return PairData(
        action_label=f"动作 {aid}",
        sample_a=sample_a,
        sample_b=sample_b,
    )


@router.get("/sample/{index}")
async def get_sample(index: int):
    """
    获取单个样本数据

    :param index: 样本在数据集中的索引
    :return: 该样本的完整 SampleData 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    if index < 0 or index >= data_service.num_samples:
        raise HTTPException(status_code=404, detail="样本不存在")
    return _build_sample_data(index)


@router.get("/actions_for_date")
async def get_actions_for_date(date: str = ""):
    """
    获取某日期下所有可用的动作 ID

    :param date: 日期字符串，空字符串表示全部
    :return: 包含日期和对应动作ID列表的字典
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    return {"date": date, "action_ids": data_service.get_actions_for_date(date)}


@router.get("/dates_for_action")
async def get_dates_for_action(action_id: str = ""):
    """
    获取某动作下所有可用的日期

    :param action_id: 动作ID，空字符串表示全部
    :return: 包含动作ID和对应日期列表的字典
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    return {"action_id": action_id, "dates": data_service.get_dates_for_action(action_id)}


@router.get("/find_sample")
async def find_sample(date: str = "", action_id: str = "", order: int = 0):
    """
    查找匹配条件的样本并返回完整数据

    :param date: 日期字符串筛选条件
    :param action_id: 动作ID筛选条件

    :param order: 完成序数筛选条件
    :return: 匹配样本的完整 SampleData 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    idx = data_service.find_sample_index(date, action_id, order)
    if idx is None:
        raise HTTPException(status_code=404, detail="未找到匹配的样本")
    return _build_sample_data(idx)


@router.get("/ordinals_for_date_action")
async def get_ordinals_for_date_action(date: str = "", action_id: str = ""):
    """
    获取某日期某动作下所有可用的完成序数

    :param date: 日期字符串
    :param action_id: 动作ID
    :return: 包含日期、动作ID和对应序数列表的字典
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    return {"date": date, "action_id": action_id, "ordinals": data_service.get_ordinals_for_date_action(date, action_id)}


@router.post("/annotate/initial", response_model=InitialAnnotations)
async def get_initial_annotations(req: GenerateRequest):
    """
    自动生成初始差异标注标签（含结构化 paircode 数据）

    :param req: 包含 index_a 和 index_b 的请求体
    :return: 初始差异标注结果 InitialAnnotations 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    try:
        return motion_analysis_service.compare_and_tag(req.index_a, req.index_b)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/annotate/structured", response_model=StructuredAnnotations)
async def get_structured_annotations(req: GenerateRequest):
    """
    获取完整的结构化 paircode 差异标注

    :param req: 包含 index_a 和 index_b 的请求体
    :return: 结构化差异标注 StructuredAnnotations 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")
    try:
        result = motion_analysis_service.compare_and_tag(req.index_a, req.index_b)
        if result.structured is None:
            raise HTTPException(status_code=500, detail="结构化标注生成失败")
        return result.structured
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/annotate/generate", response_model=GeneratedReport)
async def generate_final_text(req: GenerateRequest):
    """
    基于初始标注，生成最终自然语言描述

    :param req: 包含 index_a、index_b 及可选初始标注的请求体
    :return: 生成的自然语言描述报告 GeneratedReport 对象
    """
    if not data_service.is_loaded:
        raise HTTPException(status_code=503, detail="数据集尚未加载")

    try:
        # 如果没有传入初始标注，先生成
        annotations = req.initial_annotations
        if annotations is None:
            annotations = motion_analysis_service.compare_and_tag(req.index_a, req.index_b)

        label_a = data_service.get_action_label_by_index(req.index_a)
        action_label = label_a

        text = await llm_service.generate_description(action_label, annotations)
        return GeneratedReport(text=text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
