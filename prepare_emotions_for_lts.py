import pandas as pd
from pathlib import Path

# 1. 路径设置
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_use_cases"

train_path = DATA_DIR / "train.txt"
val_path   = DATA_DIR / "val.txt"
test_path  = DATA_DIR / "test.txt"

# 2. 读入原始 emotions 数据（分号分隔：text;label）
df_train = pd.read_csv(
    train_path,
    sep=";",
    header=None,
    names=["text", "emotion"],
    encoding="utf-8",
)
df_val = pd.read_csv(
    val_path,
    sep=";",
    header=None,
    names=["text", "emotion"],
    encoding="utf-8",
)
df_test = pd.read_csv(
    test_path,
    sep=";",
    header=None,
    names=["text", "emotion"],
    encoding="utf-8",
)

print("Train size:", df_train.shape)
print("Val size  :", df_val.shape)
print("Test size :", df_test.shape)
print(df_train.head())

# 3. 合并三份数据，统一处理
df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)

# 情绪标签统一小写、去空格
df_all["emotion"] = df_all["emotion"].astype(str).str.strip().str.lower()

print("\nEmotion counts (original multi-class):")
print(df_all["emotion"].value_counts())

# 4. 定义二分类 triage 任务：正类 = surprise
POS_CLASS = "surprise"
df_all["label_gt"] = (df_all["emotion"] == POS_CLASS).astype(int)

print("\nBinary label counts (label_gt, 1 = surprise):")
print(df_all["label_gt"].value_counts())

# 5. 打乱一次，方便后面划分
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

# 6. 分层抽样：20% 做 validation，其余做 pool
# 注意：这里用 index 做划分，保持 pool 和 val 不重叠
pos = df_all[df_all["label_gt"] == 1]
neg = df_all[df_all["label_gt"] == 0]

val_pos_idx = pos.sample(frac=0.2, random_state=42).index
val_neg_idx = neg.sample(frac=0.2, random_state=42).index

val_idx = val_pos_idx.union(val_neg_idx)

df_val_lts = df_all.loc[val_idx].copy()
df_pool = df_all.drop(index=val_idx).copy()

# 再各自打乱一下顺序
df_val_lts = df_val_lts.sample(frac=1, random_state=42).reset_index(drop=True)
df_pool = df_pool.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nPool size:", df_pool.shape)
print("Validation size:", df_val_lts.shape)
print("Validation label_gt counts:")
print(df_val_lts["label_gt"].value_counts())

# 7. 按 LTS 需要的格式整理，并加 id / title / label 列

# ---- pool 部分 ----
df_pool = df_pool.reset_index(drop=True)
df_pool["id"] = df_pool.index.astype(str)      # 唯一 id
df_pool["title"] = df_pool["text"]             # LTS 预处理需要的列名
df_pool["label"] = df_pool["label_gt"]         # 方便 labeling="file" 使用

df_pool = df_pool[["id", "title", "emotion", "label", "label_gt"]]

# ---- validation 部分 ----
df_val_lts = df_val_lts.reset_index(drop=True)
df_val_lts["id"] = df_val_lts.index.astype(str)
df_val_lts["title"] = df_val_lts["text"]
df_val_lts["label"] = df_val_lts["label_gt"]

df_val_lts = df_val_lts[["id", "title", "emotion", "label", "label_gt"]]

# 8. 写出到 csv
pool_csv_path = DATA_DIR / "emotions_lts.csv"
val_csv_path = DATA_DIR / "emotions_validation.csv"

df_pool.to_csv(pool_csv_path, index=False)
df_val_lts.to_csv(val_csv_path, index=False)

print("\nSaved pool to:", pool_csv_path)
print("Saved validation to:", val_csv_path)
