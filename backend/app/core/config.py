"""
配置管理模块
"""
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # 项目基本配置
    PROJECT_NAME: str = "动作执行差异自动描述系统"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    DEBUG: bool = True

    # 数据路径
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    DATASET_PATH: Path = BASE_DIR / "data" / "NTU_CS_TEST (1).npz"

    # LLM 配置（Ollama 本地 Qwen2.5，兼容 OpenAI 接口格式）
    LLM_API_KEY: str = "ollama"
    LLM_API_URL: str = "http://localhost:11434/v1/chat/completions"
    LLM_MODEL: str = "qwen2.5:3b"

    # 骨架定义：25个关节点
    NUM_JOINTS: int = 25
    JOINT_DIMS: int = 3  # x, y, z

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
