import pandas as pd

def reorder_dataframe(df):
    """
    一个辅助函数，用于重新排序DataFrame的行和列，将'Ours'放在末尾。
    
    参数:
    df (pd.DataFrame): 需要重新排序的DataFrame。
    
    返回:
    pd.DataFrame: 重新排序后的DataFrame。
    """
    # 获取所有行标签和列标签
    rows = df.index.tolist()
    cols = df.columns.tolist()
    
    special_labels_list = ['Ours', 'no_logic', 'no_graph']

    # --- 处理 rows ---
    found_label = None
    for label in special_labels_list:
        if label in rows:
            found_label = label
            break  # 找到了，停止搜索

    if found_label:
        # 找到了一个特殊标签
        rows.remove(found_label)
        rows.sort()
        rows.append(found_label)
    else:
        # 没找到任何特殊标签，但仍然排序
        rows.sort()

    # --- 处理 cols (逻辑相同) ---
    found_label = None
    for label in special_labels_list:
        if label in cols:
            found_label = label
            break

    if found_label:
        cols.remove(found_label)
        cols.sort()
        cols.append(found_label)
    else:
        cols.sort()
            
    # 使用.reindex()方法应用新的行和列顺序
    return df.reindex(index=rows, columns=cols)


def process_and_save_data(csv_filepath='data.csv', output_excel_path='analysis_results.xlsx'):
    """
    一个完整的函数，用于读取、处理数据，并将结果打印到屏幕和保存到Excel文件。
    【新功能】: 
    - 会将'Ours'数据集放在表格的最后一行和最后一列。
    - 新颖度矩阵的格式为：行是基线数据集，列是对比数据集。
    """
    
    # 步骤 1: 读取CSV文件
    try:
        df = pd.read_csv(csv_filepath)
        print(f"成功读取数据文件: '{csv_filepath}'\n")
    except FileNotFoundError:
        print(f"错误：无法找到文件 '{csv_filepath}'。请确保文件存在且路径正确。")
        return
    except Exception as e:
        print(f"读取或处理文件时发生错误: {e}")
        return

    # 步骤 2: 获取所有唯一的阈值
    try:
        thresholds = sorted(df['固定阈值'].unique())
    except KeyError:
        print("错误：CSV文件中未找到名为'固定阈值'的列。")
        return
        
    # 步骤 3: 创建一个Excel写入对象
    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        print(f"准备将结果写入到Excel文件: '{output_excel_path}' ...")
        
        # 步骤 4: 遍历每一个阈值，生成表格并写入Excel
        for threshold in thresholds:
            print(f"\n--- 正在处理阈值: {threshold} ---")
            df_for_threshold = df[df['固定阈值'] == threshold]

            # --- 处理覆盖率矩阵 (格式不变: 行=对比(A), 列=基线(B)) ---
            try:
                coverage_matrix = df_for_threshold.pivot(
                    index='对比数据集 (A)',
                    columns='基线数据集 (B)',
                    values='密度加权覆盖率 (%)'
                )
                
                # 对矩阵进行重新排序，将'Ours'置于末尾
                coverage_matrix = reorder_dataframe(coverage_matrix)
                
                print("已生成: 覆盖率矩阵")
                sheet_name_cov = f'覆盖率_阈值_{threshold}'
                coverage_matrix.to_excel(writer, sheet_name=sheet_name_cov)
                
            except KeyError as e:
                print(f"生成覆盖率矩阵失败，缺少列：{e}。")
                continue

            # --- 处理新颖度矩阵 (【新格式】: 行=基线(B), 列=对比(A)) ---
            try:
                # 【修改点】: 交换了 index 和 columns 的值，实现行列转置
                novelty_matrix = df_for_threshold.pivot(
                    index='基线数据集 (B)',      # 行设置为基线数据集
                    columns='对比数据集 (A)',  # 列设置为对比数据集
                    values='密度加权覆盖率 (%)'
                )
                novelty_matrix_percent = novelty_matrix
                
                # 对转置后的矩阵进行重新排序，将'Ours'置于末尾
                novelty_matrix_percent = reorder_dataframe(novelty_matrix_percent)

                print("已生成: 新颖度矩阵 (行列已转置)")
                sheet_name_nov = f'新颖度_阈值_{threshold}'
                novelty_matrix_percent.to_excel(writer, sheet_name=sheet_name_nov, float_format="%.2f")

            except KeyError as e:
                print(f"生成新颖度矩阵失败，缺少列：{e}。")
                continue

    print(f"\n============================================================")
    print(f"处理完成！所有结果已成功保存到 '{output_excel_path}' 文件中。")
    print(f"============================================================")


# --- 程序主入口 ---
if __name__ == "__main__":
    # 调用主函数，开始执行数据处理和保存流程
    process_and_save_data('/home/data/luxy/yang/regulation2testcase/src_no_action/test_question/do_not/128/coverage_report_pointwise.csv', '/home/data/luxy/yang/regulation2testcase/src_no_action/test_question/do_not/128/coverage_report_pointwise.xlsx')