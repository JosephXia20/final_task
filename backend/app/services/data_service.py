"""
数据加载与预处理服务
"""
import numpy as np
from pathlib import Path
from ..core.config import settings


class DataService:
    """动作数据集加载与管理"""

    def __init__(self):
        """
        初始化数据服务，设置所有内部状态为空

        :return: None
        """
        self._x_test = None
        self._y_test = None
        self._name_test = None
        self._token_test = None
        # name 解析结果: index -> (date, action_id, completion_order)
        self._parsed_names = {}
        # 两种模式的配对列表
        self._pairs_cross_date = []   # 跨日期: 同 action_id 不同 date
        self._pairs_same_day = []     # 同日期: 同 date+action_id 不同序数

    @staticmethod
    def _parse_name(name: str) -> tuple[str, str, int]:
        """
        解析样本名称: 日期-动作ID-action-完成序数

        :param name: 样本名称字符串
        :return: 解析后的元组 (date, action_id, completion_order)
        """
        parts = name.split("-")
        date = parts[0]
        action_id = parts[1]
        completion_order = int(parts[3])
        return date, action_id, completion_order

    async def load_dataset(self, path: Path | None = None):
        """
        加载 npz 数据集并分类样本。
        解析 name 字段，按两种模式预计算配对。

        :param path: 数据集文件路径，为 None 时使用默认配置路径
        :return: None
        """
        dataset_path = path or settings.DATASET_PATH
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        data = np.load(str(dataset_path), allow_pickle=True)
        self._x_test = data["x_test"]       # (N, T, 75)
        self._y_test = data["y_test"]        # (N, 43)
        self._name_test = data["name_test"]  # (N,)
        self._token_test = data["token_test"]  # (N, 8, 1165)

        n_samples = len(self._x_test)
        print(f"Dataset loaded: {n_samples} samples")

        # ---- 解析 name 字段 ----
        from collections import defaultdict
        self._parsed_names = {}
        group_by_action_id = defaultdict(list)        # action_id -> [(idx, date, order)]
        group_by_date_action = defaultdict(list)      # (date, action_id) -> [(idx, order)]

        for i in range(n_samples):
            name = str(self._name_test[i])
            date, action_id, order = self._parse_name(name)
            self._parsed_names[i] = (date, action_id, order)
            group_by_action_id[action_id].append((i, date, order))
            group_by_date_action[(date, action_id)].append((i, order))

        print(f"  Parsed names: {len(self._parsed_names)} samples")
        print(f"  Unique action_ids: {len(group_by_action_id)}")
        print(f"  Unique (date, action_id) groups: {len(group_by_date_action)}")

        # ---- 模式1: 跨日期对比 (同 action_id, 不同 date) ----
        self._pairs_cross_date = []
        for action_id, samples in sorted(group_by_action_id.items()):
            # 按 date 分组
            by_date = defaultdict(list)
            for idx, date, order in samples:
                by_date[date].append(idx)
            dates = sorted(by_date.keys())
            # 不同日期间两两配对
            for di in range(len(dates)):
                for dj in range(di + 1, len(dates)):
                    list_a = by_date[dates[di]]
                    list_b = by_date[dates[dj]]
                    # 取较短列表的长度，逐个配对
                    for k in range(min(len(list_a), len(list_b))):
                        self._pairs_cross_date.append((action_id, list_a[k], list_b[k]))

        # ---- 模式2: 同日期对比 (同 date+action_id, 不同完成序数) ----
        self._pairs_same_day = []
        for (date, action_id), samples in sorted(group_by_date_action.items()):
            if len(samples) < 2:
                continue
            # 按完成序数排序
            samples_sorted = sorted(samples, key=lambda x: x[1])
            # 相邻序数两两配对
            for k in range(len(samples_sorted) - 1):
                idx_a = samples_sorted[k][0]
                idx_b = samples_sorted[k + 1][0]
                self._pairs_same_day.append((action_id, idx_a, idx_b))

        # ---- 按 action_id 索引配对，方便筛选 ----
        self._pairs_by_action_cross = defaultdict(list)
        for item in self._pairs_cross_date:
            self._pairs_by_action_cross[item[0]].append(item)
        self._pairs_by_action_same = defaultdict(list)
        for item in self._pairs_same_day:
            self._pairs_by_action_same[item[0]].append(item)

        print(f"  Pairs (cross_date): {len(self._pairs_cross_date)}")
        print(f"  Pairs (same_day):   {len(self._pairs_same_day)}")

    @property
    def is_loaded(self) -> bool:
        """
        判断数据集是否已加载

        :return: 数据集是否已加载的布尔值
        """
        return self._x_test is not None

    @property
    def num_samples(self) -> int:
        """
        获取数据集中的样本总数

        :return: 样本数量，未加载时返回 0
        """
        return self._x_test.shape[0] if self.is_loaded else 0

    @property
    def num_classes(self) -> int:
        """
        获取数据集中不同动作类别的数量

        :return: 动作类别数量，未加载时返回 0
        """
        return len(set(v[1] for v in self._parsed_names.values())) if self.is_loaded else 0

    @property
    def num_pairs(self) -> int:
        """
        获取跨日期配对的总数

        :return: 跨日期配对数量
        """
        return len(self._pairs_cross_date)

    def num_pairs_by_mode(self, mode: str, action_id: str = "") -> int:
        """
        按模式和可选的动作ID获取配对数量

        :param mode: 配对模式，"same_day" 或 "cross_date"
        :param action_id: 动作ID，为空时返回该模式下所有配对数量
        :return: 符合条件的配对数量
        """
        pairs = self._get_pairs(mode, action_id)
        return len(pairs)

    def _get_pairs(self, mode: str, action_id: str = "") -> list:
        """
        根据模式和动作ID获取配对列表

        :param mode: 配对模式，"same_day" 或 "cross_date"
        :param action_id: 动作ID，为空时返回该模式下所有配对
        :return: 符合条件的配对列表
        """
        if action_id:
            if mode == "same_day":
                return self._pairs_by_action_same.get(action_id, [])
            return self._pairs_by_action_cross.get(action_id, [])
        if mode == "same_day":
            return self._pairs_same_day
        return self._pairs_cross_date

    def get_pair(self, page: int, mode: str = "cross_date", action_id: str = "") -> tuple[str, int, int]:
        """
        获取第 page 对样本，返回 (action_id, idx_a, idx_b)

        :param page: 页码，用于索引配对列表（自动取模）
        :param mode: 配对模式，"same_day" 或 "cross_date"

        :param action_id: 动作ID，为空时从所有配对中获取
        :return: 元组 (action_id, idx_a, idx_b)
        """
        pairs = self._get_pairs(mode, action_id)
        if not pairs:
            return ("000", 0, 0)
        return pairs[page % len(pairs)]

    def get_all_action_ids(self) -> list[str]:
        """
        获取所有不同的 action_id（三位数编号），已排序

        :return: 排序后的 action_id 列表
        """
        return sorted(set(v[1] for v in self._parsed_names.values()))

    def get_parsed_name(self, index: int) -> tuple[str, str, int]:
        """
        获取样本解析后的 (date, action_id, completion_order)

        :param index: 样本索引
        :return: 元组 (date, action_id, completion_order)，未找到时返回默认值
        """
        return self._parsed_names.get(index, ("", "", 0))

    def get_actions_for_date(self, date: str) -> list[str]:
        """
        获取某个日期下所有可用的 action_id，已排序

        :param date: 日期字符串
        :return: 排序后的 action_id 列表
        """
        actions = set()
        for _, (d, aid, _) in self._parsed_names.items():
            if d == date:
                actions.add(aid)
        return sorted(actions)

    def get_dates_for_action(self, action_id: str) -> list[str]:
        """
        获取某个动作下所有可用的日期，已排序

        :param action_id: 动作ID
        :return: 排序后的日期列表
        """
        dates = set()
        for _, (d, aid, _) in self._parsed_names.items():
            if aid == action_id:
                dates.add(d)
        return sorted(dates)

    def find_sample_index(self, date: str, action_id: str, order: int = 0) -> int | None:
        """
        查找匹配条件的样本 index。order=0 表示返回第一个匹配的样本

        :param date: 日期字符串
        :param action_id: 动作ID

        :param order: 完成序数，为 0 时返回第一个匹配的样本
        :return: 匹配的样本索引，未找到时返回 None
        """
        for idx, (d, aid, o) in self._parsed_names.items():
            if d == date and aid == action_id:
                if order == 0 or o == order:
                    return idx
        return None

    def get_ordinals_for_date_action(self, date: str, action_id: str) -> list[int]:
        """
        获取某日期某动作下所有可用的完成序数，已排序

        :param date: 日期字符串
        :param action_id: 动作ID
        :return: 排序后的完成序数列表
        """
        ordinals = set()
        for _, (d, aid, o) in self._parsed_names.items():
            if d == date and aid == action_id:
                ordinals.add(o)
        return sorted(ordinals)

    def get_sample_skeleton(self, index: int) -> np.ndarray:
        """
        获取骨架数据，返回 (T, 25, 3)

        :param index: 样本索引
        :return: 形状为 (T, 25, 3) 的骨架数组
        """
        raw = self._x_test[index]  # (T, 75)
        return raw.reshape(raw.shape[0], settings.NUM_JOINTS, settings.JOINT_DIMS)

    def get_sample_name(self, index: int) -> str:
        """
        获取样本的原始名称字符串

        :param index: 样本索引
        :return: 样本名称字符串
        """
        return str(self._name_test[index])

    def get_action_label_by_index(self, index: int) -> str:
        """
        获取样本对应的动作标签（基于 name 解析的 action_id）

        :param index: 样本索引
        :return: 格式为 "动作 {action_id}" 的标签字符串
        """
        _, action_id, _ = self.get_parsed_name(index)
        return f"动作 {action_id}"

    def get_valid_skeleton(self, index: int) -> np.ndarray:
        """
        获取去除全零帧后的骨架数据

        :param index: 样本索引
        :return: 去除全零帧后的骨架数组
        """
        skeleton = self.get_sample_skeleton(index)
        frame_norms = np.linalg.norm(skeleton.reshape(skeleton.shape[0], -1), axis=1)
        return skeleton[frame_norms > 0.001]

    # 8 通道肌电名称（顺序：正面从上到下，背面从上到下）
    EMG_CHANNEL_NAMES = [
        "三角肌",          # L deltoid
        "肱二头肌",        # L Biceps brachii
        "腹直肌",          # L Rectus abdominis
        "股直肌",          # L Rectus femoris
        "胫骨前肌",        # L Tibialis anterior
        "斜方肌中束",      # L Trapezius middle fibers
        "股二头肌",        # L Biceps femoris
        "腓肠肌外侧头",    # L Gastrocnemius lateral head
    ]

    def get_sample_emg(self, index: int, smooth_window: int = 5) -> dict:
        """
        获取真实 EMG 数据（来自 token_test）。
        原始值 0=最强, 12=最弱；转换为 0=最弱, 12=最强 便于展示。
        去除 -1 填充帧，并可选高斯平滑。

        :param index: 样本索引
        :param smooth_window: 平滑窗口大小，大于 1 时启用均值平滑
        :return: 字典 {"channels": [...], "channel_names": [...], "num_samples": T}
        """
        raw = self._token_test[index]  # (8, 1165)

        # 去除 -1 填充：取第一个通道确定有效长度
        valid_mask = raw[0] >= 0
        valid_len = int(np.sum(valid_mask))
        if valid_len == 0:
            valid_len = raw.shape[1]
            valid_mask = np.ones(raw.shape[1], dtype=bool)

        channels = []
        for ch_idx in range(8):
            ch_data = raw[ch_idx, :valid_len].astype(float)
            # 反转：0(最强)→12, 12(最弱)→0
            ch_data = 12.0 - np.clip(ch_data, 0, 12)
            # 高斯平滑
            if smooth_window > 1 and len(ch_data) > smooth_window:
                kernel = np.ones(smooth_window) / smooth_window
                ch_data = np.convolve(ch_data, kernel, mode='same')
            channels.append(ch_data.tolist())

        return {
            "channels": channels,
            "channel_names": list(self.EMG_CHANNEL_NAMES),
            "num_samples": valid_len,
        }


# 全局单例
data_service = DataService()
