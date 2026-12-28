"""集中配置：路径、字段、随机种子与数据校验值。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/2/adult"
SOURCE_ZIP_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SOURCE_DOI = "https://doi.org/10.24432/C5XW20"
RETRIEVED_ON = "2026-12-28"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
NUMERIC_COLUMNS = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]
CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital-status", "occupation", "relationship",
    "race", "sex", "native-country",
]
TARGET = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

# 建模字段：剔除抽样权重 fnlwgt 与和 education-num 重复的文本 education。
NUMERIC_FEATURES = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_FEATURES = [
    "workclass", "marital-status", "occupation", "relationship",
    "race", "sex", "native-country",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RAW_SHA256 = {
    "adult.zip": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    "adult.names": "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a",
}


@dataclass(frozen=True)
class AnalysisConfig:
    """一次分析运行的不可变配置。"""

    seed: int = 2026
    validation_fraction: float = 0.20
    test_fraction: float = 0.20
    cv_folds: int = 5
    n_jobs: int = -1
    raw_dir: Path = RAW_DIR
    processed_dir: Path = PROCESSED_DIR
    results_dir: Path = RESULTS_DIR
    figures_dir: Path = FIGURES_DIR


def ensure_output_dirs(config: AnalysisConfig) -> None:
    """创建输出目录；原始数据目录由获取步骤管理。"""
    for directory in (config.processed_dir, config.results_dir, config.figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
