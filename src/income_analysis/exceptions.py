"""项目自定义异常：区分数据获取、数据质量与建模阶段的问题。"""


class AdultAnalysisError(Exception):
    """所有业务异常的基类。"""


class DataSourceError(AdultAnalysisError):
    """原始文件缺失、下载失败或完整性校验失败。"""


class DataSchemaError(AdultAnalysisError):
    """字段、类型、取值范围或标签不符合约定。"""


class ModelingError(AdultAnalysisError):
    """训练样本、标签分布或模型输出不满足建模前置条件。"""
