"""
FastAPI 应用入口
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .core.config import settings
from .api.routes import router
from .services.data_service import data_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理，启动时加载数据集，关闭时执行清理

    :param app: FastAPI 应用实例
    :return: 异步生成器，yield 前为启动逻辑，yield 后为关闭逻辑
    """
    print(f"正在加载数据集: {settings.DATASET_PATH}")
    await data_service.load_dataset()
    print(f"数据集加载完成: {data_service.num_samples} 个样本, {data_service.num_classes} 个类别")
    yield
    print("应用关闭")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan,
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router, prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    """
    根路由，返回项目基本信息和文档地址

    :return: 包含项目名称、版本号和文档路径的字典
    """
    return {
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
    }
