import json
import pandas as pd
from pathlib import Path


def convert_json_to_parquet(json_file_path, output_dir="."):
    """
    将 JSON 数据转换为 Parquet 格式
    前 30 条保存为 test.parquet，其余保存为 train.parquet

    Args:
        json_file_path: 输入的 JSON 文件路径
        output_dir: 输出目录，默认为当前目录
    """

    # 读取 JSON 文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 确保数据是列表格式
    if not isinstance(data, list):
        raise ValueError("JSON 数据应该是一个列表")

    # 转换为 DataFrame
    df = pd.DataFrame(data)

    # 检查必要的列是否存在
    expected_columns = ['question', 'answer_only', 'answer', 'question_zh', 'answer_zh', 'split']
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        print(f"警告: 缺少以下列: {missing_columns}")
        print(f"实际列: {df.columns.tolist()}")

    # 分割数据：前 30 条为 test，其余为 train
    test_df = df.head(30).copy()
    train_df = df.iloc[30:].copy()

    # 更新 split 列的值
    test_df['split'] = 'test'
    train_df['split'] = 'train'

    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存为 Parquet 文件
    test_output = output_path / "test.parquet"
    train_output = output_path / "train.parquet"

    test_df.to_parquet(test_output, index=False, engine='pyarrow')
    train_df.to_parquet(train_output, index=False, engine='pyarrow')

    print(f"转换完成！")
    print(f"Test 集: {len(test_df)} 条数据 -> {test_output}")
    print(f"Train 集: {len(train_df)} 条数据 -> {train_output}")

    return test_df, train_df


def convert_jsonl_to_parquet(jsonl_file_path, output_dir="."):
    """
    如果数据是 JSONL 格式（每行一个 JSON 对象），使用此函数
    """

    data = []
    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    # 后续逻辑与上面相同
    df = pd.DataFrame(data)

    test_df = df.head(30).copy()
    train_df = df.iloc[30:].copy()

    test_df['split'] = 'test'
    train_df['split'] = 'train'

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    test_df.to_parquet(output_path / "test.parquet", index=False, engine='pyarrow')
    train_df.to_parquet(output_path / "train.parquet", index=False, engine='pyarrow')

    print(f"转换完成！Test: {len(test_df)} 条, Train: {len(train_df)} 条")

    return test_df, train_df


# ==================== 使用示例 ====================

# 方式 1: JSON 格式（整个文件是一个 JSON 数组）
convert_json_to_parquet("GSM8K_zh.json", output_dir=".")

# 方式 2: JSONL 格式（每行一个 JSON 对象）
# convert_jsonl_to_parquet("data.jsonl", output_dir="./output")

# 方式 3: 如果你有原始数据列表，直接使用 pandas
"""
import pandas as pd

# 假设 data 是你的数据列表
data = [
    {
        "question": "Natalia sold clips to 48 of her friends...",
        "answer_only": "72",
        "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips...",
        "question_zh": "Natalia在四月份向她的48个朋友出售了夹子...",
        "answer_zh": "Natalia在五月份卖出了48/2 = 24个夹子...",
        "split": "train"
    },
    # ... 更多数据
]

df = pd.DataFrame(data)
test_df = df.head(30).copy()
train_df = df.iloc[30:].copy()

test_df['split'] = 'test'
train_df['split'] = 'train'

test_df.to_parquet("test.parquet", index=False)
train_df.to_parquet("train.parquet", index=False)
"""
