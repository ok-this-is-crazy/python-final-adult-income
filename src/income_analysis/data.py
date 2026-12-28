"""数据获取、完整性校验、清洗与分层划分。"""
from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    CATEGORICAL_COLUMNS, COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS,
    NEGATIVE_LABEL, POSITIVE_LABEL, RAW_SHA256, SOURCE_ZIP_URL, TARGET,
    AnalysisConfig, ensure_output_dirs,
)
from .exceptions import DataSchemaError, DataSourceError, ModelingError

ALLOWED_LABELS = {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
NUMERIC_RANGES = {
    "age": (0, 120), "fnlwgt": (1, None), "education-num": (0, 20),
    "capital-gain": (0, None), "capital-loss": (0, None), "hours-per-week": (1, 168),
}


def sha256_file(path: Path) -> str:
    """分块计算文件校验值，避免一次读入大文件。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_data(raw_dir: Path) -> dict[str, str]:
    """校验原始压缩包与解压文件；任何缺失或不一致都抛出 DataSourceError。"""
    verified: dict[str, str] = {}
    for filename, expected in RAW_SHA256.items():
        path = raw_dir / filename
        if not path.is_file():
            raise DataSourceError(f"缺少原始数据文件：{path}。请保留随仓库提供的数据，或运行 download_raw_data() 下载。")
        actual = sha256_file(path)
        if actual != expected:
            raise DataSourceError(f"文件 {filename} 的 SHA-256 不匹配：期望 {expected}，实际 {actual}。")
        verified[filename] = actual
    return verified


def download_raw_data(raw_dir: Path, timeout: int = 90) -> dict[str, str]:
    """从 UCI 下载官方压缩包并解压；网络异常或归档异常转为 DataSourceError。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "adult.zip"
    if not archive.is_file():
        request = urllib.request.Request(SOURCE_ZIP_URL, headers={"User-Agent": "Mozilla/5.0 (academic-analysis)"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            archive.unlink(missing_ok=True)
            raise DataSourceError(f"下载 {SOURCE_ZIP_URL} 失败：{exc}") from exc
    try:
        with zipfile.ZipFile(archive) as bundle:
            for name in ("adult.data", "adult.test", "adult.names"):
                with bundle.open(name) as source, (raw_dir / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise DataSourceError(f"解压原始归档失败：{exc}") from exc
    return verify_raw_data(raw_dir)


def normalize_income(series: pd.Series) -> pd.Series:
    """去空格与测试集末尾句点，再映射为二分类整数标签。"""
    cleaned = series.astype("string").str.strip().str.rstrip(".")
    unknown = sorted(set(cleaned.dropna().unique()) - set(ALLOWED_LABELS))
    if cleaned.isna().any() or unknown:
        raise DataSchemaError(f"收入标签含缺失或未知取值：{unknown or ['<缺失>']}；允许值为 {sorted(ALLOWED_LABELS)}。")
    return cleaned.map(ALLOWED_LABELS).astype("int8")


def _convert_numeric(work: pd.DataFrame) -> None:
    for column in NUMERIC_COLUMNS:
        converted = pd.to_numeric(work[column], errors="coerce")
        invalid = converted.isna() & work[column].notna()
        if invalid.any():
            examples = work.loc[invalid, column].astype(str).head(3).tolist()
            raise DataSchemaError(f"数值列 {column} 含非法文本（示例：{examples}）。")
        low, high = NUMERIC_RANGES[column]
        bad = converted.notna() & (((converted < low) if low is not None else False) | ((converted > high) if high is not None else False))
        if bad.any():
            raise DataSchemaError(f"数值列 {column} 越界，合法范围为 [{low}, {high}]。")
        work[column] = converted


@dataclass
class DatasetBundle:
    """清洗后的数据及其质量记录。"""
    clean: pd.DataFrame
    quality: dict[str, Any]


@dataclass
class DataSplit:
    """固定随机种子得到的训练、验证与测试划分。"""
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


class AdultIncomeData:
    """封装 Adult 数据的加载、校验、清洗与划分。"""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.raw_dir = Path(config.raw_dir)

    def _read_file(self, filename: str, source: str) -> pd.DataFrame:
        path = self.raw_dir / filename
        if not path.is_file():
            raise DataSourceError(f"缺少原始数据文件：{path}")
        try:
            with path.open("r", encoding="utf-8") as handle:
                first_line = handle.readline()
            skiprows = 1 if first_line.lstrip().startswith("|") else 0
            frame = pd.read_csv(
                path, header=None, names=COLUMNS, skiprows=skiprows, dtype=str,
                keep_default_na=False, skipinitialspace=True, skip_blank_lines=True,
                on_bad_lines="error",
            )
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataSchemaError(f"解析 {filename} 失败：{exc}") from exc
        frame = frame[COLUMNS].copy()
        frame["source_split"] = source
        return frame

    def load_raw(self) -> pd.DataFrame:
        """核对校验值后合并官方训练/测试文件，保留来源标记。"""
        verify_raw_data(self.raw_dir)
        train = self._read_file("adult.data", "train")
        test = self._read_file("adult.test", "test")
        if len(train) == 0 or len(test) == 0:
            raise DataSchemaError("官方训练或测试文件为空，无法继续分析。")
        return pd.concat([train, test], ignore_index=True)

    def prepare(self, save: bool = True) -> DatasetBundle:
        """清洗数据、记录质量指标，并按需写出处理后 CSV。"""
        raw = self.load_raw()
        missing_columns = [c for c in COLUMNS if c not in raw.columns]
        if missing_columns:
            raise DataSchemaError(f"缺少必要字段：{missing_columns}")
        work = raw.copy()
        raw_by_source = {str(k): int(v) for k, v in work["source_split"].value_counts().sort_index().items()}
        missing_before = {}
        for column in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS:
            stripped = work[column].astype("string").str.strip().replace({"": pd.NA, "?": pd.NA})
            work[column] = stripped
            missing_before[column] = int(stripped.isna().sum())
        _convert_numeric(work)
        target_int = normalize_income(work[TARGET])
        work["income_label"] = target_int.map({0: NEGATIVE_LABEL, 1: POSITIVE_LABEL}).astype(str)
        work["income_high"] = target_int
        before_dedupe = len(work)
        dedupe_columns = [c for c in COLUMNS if c != TARGET] + ["income_label"]
        work = work.drop_duplicates(subset=dedupe_columns, keep="first").reset_index(drop=True)
        duplicates_removed = before_dedupe - len(work)
        for column in CATEGORICAL_COLUMNS:
            work[column] = work[column].fillna("Unknown").astype(str)
        work = work.drop(columns=[TARGET])
        ordered = COLUMNS[:-1] + ["income_label", "income_high", "source_split"]
        work = work[ordered]
        income_counts = {str(k): int(v) for k, v in work["income_high"].value_counts().sort_index().items()}
        quality: dict[str, Any] = {
            "source_url": SOURCE_ZIP_URL,
            "raw_rows": int(before_dedupe),
            "raw_by_source": raw_by_source,
            "duplicate_rows_removed": int(duplicates_removed),
            "clean_rows": int(len(work)),
            "income_counts": income_counts,
            "income_high_rate": float(work["income_high"].mean()),
            "missing_before_fill": missing_before,
            "feature_columns": FEATURE_COLUMNS,
        }
        if save:
            ensure_output_dirs(self.config)
            work.to_csv(Path(self.config.processed_dir) / "adult_clean.csv", index=False)
        return DatasetBundle(clean=work, quality=quality)

    def split(self, bundle: DatasetBundle) -> DataSplit:
        """分层划分为 60% 训练、20% 验证与 20% 测试。"""
        frame = bundle.clean
        X = frame[FEATURE_COLUMNS].copy()
        y = frame["income_high"].astype(int).copy()
        if len(X) < 30 or y.nunique() != 2 or min(int(y.sum()), int((1 - y).sum())) < 10:
            raise ModelingError("样本量不足或某一类别过少，不能进行分层训练与评价。")
        X_rest, X_test, y_rest, y_test = train_test_split(
            X, y, test_size=self.config.test_fraction, random_state=self.config.seed, stratify=y,
        )
        relative_val = self.config.validation_fraction / (1.0 - self.config.test_fraction)
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest, test_size=relative_val, random_state=self.config.seed, stratify=y_rest,
        )
        return DataSplit(X_train=X_train, X_val=X_val, X_test=X_test, y_train=y_train, y_val=y_val, y_test=y_test)
