#!/usr/bin/env python3
"""一键复现：校验数据 -> 清洗 -> EDA -> 调参建模 -> 保存结果与图。"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from income_analysis.config import (
    AnalysisConfig, RAW_DIR, RAW_SHA256, RETRIEVED_ON, SOURCE_DOI, SOURCE_PAGE, SOURCE_ZIP_URL,
)
from income_analysis.data import AdultIncomeData, download_raw_data, verify_raw_data
from income_analysis.eda import run_eda
from income_analysis.exceptions import AdultAnalysisError
from income_analysis.modeling import run_modeling
from income_analysis.utils import write_json


def main() -> int:
    warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="仅在本地无完整原始数据时从 UCI 下载")
    parser.add_argument("--n-jobs", type=int, default=-1, help="sklearn 并行进程数，默认使用全部可用核")
    args = parser.parse_args()
    config = AnalysisConfig(n_jobs=args.n_jobs)
    started = time.perf_counter()
    try:
        if args.download:
            download_raw_data(RAW_DIR)
        else:
            verify_raw_data(RAW_DIR)
        data = AdultIncomeData(config)
        print("[1/4] 验证并清洗数据 ...", flush=True)
        bundle = data.prepare(save=True)
        split = data.split(bundle)
        print(f"      原始 {bundle.quality['raw_rows']} 行，去重后 {bundle.quality['clean_rows']} 行；"
              f"训练/验证/测试 = {len(split.X_train)}/{len(split.X_val)}/{len(split.X_test)}", flush=True)
        print("[2/4] 探索性分析与作图 ...", flush=True)
        eda = run_eda(bundle, config)
        print("[3/4] 交叉验证调参与测试集评价（可能需要数分钟）...", flush=True)
        models = run_modeling(split, bundle, config)
        print("[4/4] 写出汇总 ...", flush=True)
        summary = {
            "source": {"page": SOURCE_PAGE, "zip_url": SOURCE_ZIP_URL, "doi": SOURCE_DOI,
                       "retrieved_on": RETRIEVED_ON, "sha256": RAW_SHA256},
            "data_quality": bundle.quality, "split_sizes": {
                "train": len(split.X_train), "validation": len(split.X_val), "test": len(split.X_test)},
            "eda": eda, "models": models, "elapsed_seconds": time.perf_counter() - started,
        }
        write_json(ROOT / "results" / "analysis_summary.json", summary)
        primary = models["primary_model"]
        print(f"      Primary model (by CV PR-AUC): {primary}")
        for name in ["Majority baseline", "Logistic Regression", "Random Forest", "HistGradientBoosting"]:
            m = models[name]["metrics"]
            print(f"      {name:22s} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} F1={m['f1']:.4f} Recall={m['recall']:.4f} Precision={m['precision']:.4f} threshold={m['threshold']:.3f}")
        print(f"完成，用时 {time.perf_counter() - started:.1f} 秒。", flush=True)
        return 0
    except AdultAnalysisError as exc:
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"[未预期错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
