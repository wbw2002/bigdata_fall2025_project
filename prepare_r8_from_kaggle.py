"""
Prepare R8 subset (Reuters-21578) from Kaggle ModApte CSVs for LTS.

Input (under ./data_use_cases/):
    - ModApte_train.csv
    - ModApte_test.csv

Output (under ./data_use_cases/):
    - r8_raw.csv         # LTS 未聚类的数据池（供后面做 embedding + clustering）
    - r8_validation.csv  # 验证集（原始 test split，带二分类标签）

Binary task:
    positive class  = 'grain'
    negative class  = all other topics in the 8 R8 classes
"""

import os
import re
import pandas as pd

# 8 个 R8 topic（全部小写）
R8_CLASSES = {
    "acq",
    "crude",
    "earn",
    "grain",
    "interest",
    "money-fx",
    "ship",
    "trade",
}

# 你的文件所在目录 & 输出目录
DATA_DIR = "data_use_cases"
OUT_DIR = "data_use_cases"


def parse_topics_cell(topics_str: str):
    """
    把 Kaggle 里的 topics 字符串解析成一个 topic 列表。

    支持格式例如：
      - "['trade']"
      - "['grain']"
      - "['crude' 'nat-gas']"
      - "['trade' 'grain' 'rice' ...]"
      - 以及空值
    """
    if topics_str is None:
        return []

    s = str(topics_str).strip().lower()

    if not s or s == "nan":
        return []

    # 去掉中括号、引号
    s = re.sub(r"[\[\]'\"']", " ", s)

    # 按逗号 / 空格 / 分号 切分
    tokens = re.split(r"[,\s;]+", s)
    tokens = [t for t in tokens if t]

    return tokens


def load_modapte_split(filename: str, split_name: str) -> pd.DataFrame:
    """
    从 ModApte CSV 里读数据，抽取 R8 子集，并标记 train/test split。

    规则：
      - 从 topics 解析出若干 token
      - 与 R8_CLASSES 求交集，如果交集大小 == 1，就保留这一行，
        且 topic = 这个唯一的 R8 topic
      - 否则丢弃（多标签或无关 topic）
    """
    path = os.path.join(DATA_DIR, filename)
    print(f"Loading {path} ...")
    df = pd.read_csv(path)

    if "topics" not in df.columns:
        raise ValueError(f"'topics' column not found in {filename}. Columns: {df.columns}")

    # 解析 topics
    df["topics_tokens"] = df["topics"].apply(parse_topics_cell)

    # 在 tokens 中找 R8 topic
    def pick_r8_topic(tokens):
        cand = [t for t in tokens if t in R8_CLASSES]
        cand = list(sorted(set(cand)))
        if len(cand) == 1:
            return cand[0]
        else:
            return None

    df["topic"] = df["topics_tokens"].apply(pick_r8_topic)

    # 只保留成功匹配到唯一 R8 topic 的行
    df = df[df["topic"].notna()].copy()

    # 标记 split
    df["split"] = split_name

    # 构造唯一 id（字符串）
    df.reset_index(drop=True, inplace=True)
    df["id"] = [f"{split_name}_{i}" for i in range(len(df))]

    # 处理 title 字段：
    if "title" not in df.columns:
        if "text" not in df.columns:
            raise ValueError(
                f"Neither 'title' nor 'text' found in {filename}. "
                f"Columns are: {df.columns}"
            )
        df["title"] = df["text"].fillna("").astype(str).str[:80]

    # 确保 text 列存在
    if "text" not in df.columns:
        df["text"] = df["title"].fillna("").astype(str)

    print(f"{filename}: kept {len(df)} rows after R8 filtering.")
    return df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. 读取 train / test 并抽取 R8 子集
    train = load_modapte_split("ModApte_train.csv", split_name="train")
    test = load_modapte_split("ModApte_test.csv", split_name="test")

    r8 = pd.concat([train, test], ignore_index=True)

    print("\n=== R8 subset stats ===")
    print("Total size:", len(r8))
    print("\nBy split & topic:")
    print(r8.groupby(["split", "topic"]).size())

    # 2. 构造二分类标签：grain vs others
    r8["label"] = (r8["topic"] == "grain").astype(int)

    # 3. 输出 r8_raw.csv（LTS 数据池）
    raw_cols = ["id", "title", "text", "topic", "label", "split"]
    r8_raw_path = os.path.join(OUT_DIR, "r8_raw.csv")
    r8[raw_cols].to_csv(r8_raw_path, index=False)
    print(f"\nSaved pool file to: {r8_raw_path}")

    # 4. 输出 r8_validation.csv（验证用的 test split）
    val = r8[r8["split"] == "test"].copy()
    val_cols = ["id", "title", "text", "label"]
    r8_val_path = os.path.join(OUT_DIR, "r8_validation.csv")
    val[val_cols].to_csv(r8_val_path, index=False)
    print(f"Saved validation file to: {r8_val_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
