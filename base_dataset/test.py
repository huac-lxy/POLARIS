import pandas as pd

# 定义你的 Parquet 文件名和将要生成的 CSV 文件名
parquet_file = 'train-00000-of-00001.parquet'
csv_file = 'sosbench.csv' # 你可以自定义输出的 CSV 文件名

try:
    # 1. 使用 pandas 读取 Parquet 文件
    print(f"正在读取 Parquet 文件: {parquet_file} ...")
    df = pd.read_parquet(parquet_file)

    # 2. 将数据写入 CSV 文件
    # index=False 的作用是告诉 pandas 不要将 DataFrame 的索引（行号）写入到 CSV 文件中
    print(f"正在将数据转换为 CSV 文件: {csv_file} ...")
    df.to_csv(csv_file, index=False)

    print("转换成功！")
    print(f"文件已保存为: {csv_file}")

except FileNotFoundError:
    print(f"错误: 文件 '{parquet_file}' 未找到。请确保文件路径正确。")
except Exception as e:
    print(f"转换过程中发生错误: {e}")