# coding: utf-8
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer
import matplotlib
from scipy.spatial.distance import cdist
from typing import Tuple, List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')
plt.switch_backend('Agg')
from sklearn.decomposition import PCA

# 设置全局样式
sns.set(style="whitegrid")
matplotlib.rcParams['figure.dpi'] = 100
matplotlib.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
# 解决中文显示问题，请确保您的系统已安装 SimHei 字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"无法设置中文字体 SimHei (Error: {e})，图表中的中文可能无法正常显示。")

class DatasetSimilarityAnalyzer:
    def __init__(self, save_dir, model_name='/home/data/luxy/xiaoyue/LLaMA-Factory/all-mpnet-base-v2', device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"Initialized analyzer with model: {model_name} | Device: {self.model.device}")

    def load_dataset(self, file_path, text_column='text', dataset_name=None, max_samples=None, 
                     filter_config: Optional[Dict[str, Any]] = None):
        try:
            df = pd.read_csv(file_path)

            if filter_config and dataset_name in filter_config:
                filter_info = filter_config[dataset_name]
                filter_col = filter_info['column']
                filter_values = filter_info['values']
                
                if filter_col not in df.columns:
                    print(f"警告: 在数据集 '{dataset_name}' 中找不到用于筛选的列 '{filter_col}'，将加载所有数据。")
                elif not filter_values:
                    print(f"信息: '{dataset_name}' 的筛选值列表为空，将加载所有数据。")
                else:
                    original_len = len(df)
                    df = df[df[filter_col].isin(filter_values)].copy()
                    df.reset_index(drop=True, inplace=True)
                    print(f"已对数据集 '{dataset_name}' 按 '{filter_col}' 列筛选，保留类别: {filter_values}。数据从 {original_len} 行减少到 {len(df)} 行。")

            if text_column not in df.columns:
                text_columns = [col for col in df.columns if any(kw in col.lower() for kw in ['text', 'sentence', 'question'])]
                text_column = text_columns[0] if text_columns else df.columns[0]
                print(f"Auto-detected text column: '{text_column}' for {file_path}")

            df.dropna(subset=[text_column], inplace=True)
            df.reset_index(drop=True, inplace=True)

            if max_samples and len(df) > max_samples:
                df_sampled = df.sample(n=max_samples, random_state=42)
                print(f"Sampled {max_samples} from {len(df)} for {dataset_name or file_path}")
            else:
                df_sampled = df

            sentences = df_sampled[text_column].tolist()
            name = dataset_name or os.path.splitext(os.path.basename(file_path))[0]
            # 记录文本列的实际名称，方便后续使用
            df.attrs['text_column'] = text_column
            return sentences, name, df_sampled

        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            return None, None, None

    def calculate_embeddings(self, sentences, batch_size=32):
        if not sentences:
            return None
        return self.model.encode(
            sentences,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def get_or_compute_distances(self, datasets, target_dataset_name="Airbench", 
                                 filter_config: Optional[Dict[str, Any]] = None):
        filter_id = "all"
        if filter_config and target_dataset_name in filter_config and filter_config[target_dataset_name]['values']:
            filter_vals = sorted(filter_config[target_dataset_name]['values'])
            filter_id = "_".join(val.replace(' ', '').replace('/', '').lower() for val in filter_vals)
        cache_filename = f'precomputed_distances_{target_dataset_name}_{filter_id}.csv'
        cache_path = os.path.join(self.save_dir, cache_filename)
        
        all_embeddings, all_labels, all_dfs = [], [], {}
        
        print("--- 加载所有数据集并计算Embeddings ---")
        for dataset in datasets:
            sentences, name, df = self.load_dataset(
                dataset['file_path'], dataset['text_column'], dataset['dataset_name'],
                filter_config=filter_config 
            )
            if not sentences: continue
            
            all_dfs[name] = df.copy()
            emb = self.calculate_embeddings(sentences)
            all_embeddings.append(emb)
            all_labels.extend([name] * len(emb))
        
        if target_dataset_name not in all_dfs:
             raise ValueError(f"错误: 无法找到目标数据集 '{target_dataset_name}' 的数据。")

        X = np.vstack(all_embeddings)
        all_labels_np = np.array(all_labels)
        target_df_full = all_dfs[target_dataset_name]

        if os.path.exists(cache_path):
            print(f"\n--- 从缓存文件加载预计算的距离: {cache_path} ---")
            cached_df = pd.read_csv(cache_path)
            if len(cached_df) == len(target_df_full):
                min_distances = cached_df['min_cosine_distance'].values
                print("缓存加载成功。")
                return min_distances, X, all_labels_np, all_dfs, filter_id
            else:
                print("警告: 缓存行数与当前目标数据集行数不匹配，将重新计算。")

        print("\n--- 未找到有效缓存，开始进行一次性距离计算 ---")
        target_mask_global = (all_labels_np == target_dataset_name)
        target_embeddings = X[target_mask_global]
        other_embeddings = X[~target_mask_global]

        if other_embeddings.shape[0] == 0:
            raise ValueError(f"错误: 没有找到其他数据集与 '{target_dataset_name}' 进行比较。")
            
        print(f"正在使用原始高维向量计算 '{target_dataset_name}' 与其他数据集之间的余弦距离...")
        distances = cdist(target_embeddings, other_embeddings, metric='cosine')
        min_distances = np.min(distances, axis=1)
        
        cache_df = target_df_full.copy()
        cache_df['min_cosine_distance'] = min_distances
        cache_df.to_csv(cache_path, index=False, encoding='utf-8-sig')
        print(f"已将计算的最小距离保存到缓存文件: {cache_path}")

        return min_distances, X, all_labels_np, all_dfs, filter_id

    def find_and_save_nearest_neighbors(self, X, all_labels_np, all_dfs, uncovered_df, uncovered_mask, 
                                        target_dataset_name, k_neighbors, distance_threshold, filter_id):
        """为未覆盖的样本查找并保存k个最近邻"""
        if uncovered_df.empty:
            print("没有未覆盖的样本，无需查找最近邻。")
            return
            
        print(f"\n--- 正在为 {len(uncovered_df)} 个未覆盖样本查找 {k_neighbors} 个最近邻 ---")

        # 准备数据
        target_mask = (all_labels_np == target_dataset_name)
        other_mask = ~target_mask
        
        uncovered_embeddings = X[target_mask][uncovered_mask]
        other_embeddings = X[other_mask]
        
        # 准备对比数据集的完整DataFrame
        other_dfs_list = [df for name, df in all_dfs.items() if name != target_dataset_name]
        other_full_df = pd.concat(other_dfs_list, ignore_index=True)

        # 计算未覆盖样本与所有其他样本的距离
        distances_to_others = cdist(uncovered_embeddings, other_embeddings, metric='cosine')
        
        # 获取top k最近邻的索引和距离
        top_k_indices = np.argsort(distances_to_others, axis=1)[:, :k_neighbors]
        top_k_distances = np.sort(distances_to_others, axis=1)[:, :k_neighbors]
        
        # 构建结果
        results = []
        uncovered_text_col = all_dfs[target_dataset_name].attrs['text_column']
        other_text_col = other_full_df.attrs['text_column'] # 假设只有一个对比数据集或文本列名相同

        for i, (idx, row) in enumerate(uncovered_df.iterrows()):
            uncovered_text = row[uncovered_text_col]
            for j in range(k_neighbors):
                neighbor_idx = top_k_indices[i, j]
                neighbor_dist = top_k_distances[i, j]
                neighbor_row = other_full_df.iloc[neighbor_idx]
                neighbor_text = neighbor_row[other_text_col]
                
                results.append({
                    'uncovered_question': uncovered_text,
                    'uncovered_index': idx,
                    'neighbor_rank': j + 1,
                    'nearest_question': neighbor_text,
                    'cosine_distance': neighbor_dist
                })
        
        results_df = pd.DataFrame(results)
        
        # 保存结果
        neighbors_filename = f'nearest_neighbors_to_uncovered_{target_dataset_name}_{filter_id}_thresh_{distance_threshold}.csv'
        neighbors_path = os.path.join(self.save_dir, neighbors_filename)
        results_df.to_csv(neighbors_path, index=False, encoding='utf-8-sig')
        print(f"已将最近邻信息保存到: {neighbors_path}")

    def analyze_and_visualize_coverage(self, min_distances, X, all_labels_np, all_dfs, 
                                       distance_threshold, filter_id, target_dataset_name="Airbench", 
                                       k_neighbors=7, method='pca'):
        print(f"\n--- 使用阈值 {distance_threshold} 进行新一轮分析 ---")
        
        target_df_full = all_dfs[target_dataset_name]
        uncovered_mask = min_distances > distance_threshold
        uncovered_df = target_df_full[uncovered_mask]
        
        print(f"在 '{target_dataset_name}' (筛选条件: {filter_id}) 中找到 {len(uncovered_df)} / {len(target_df_full)} 个 '未覆盖' 的数据点。")

        uncovered_filename = f'uncovered_samples_{target_dataset_name}_{filter_id}_thresh_{distance_threshold}.csv'
        uncovered_path = os.path.join(self.save_dir, uncovered_filename)
        uncovered_df.to_csv(uncovered_path, index=False, encoding='utf-8-sig')
        print(f"已将完整的未覆盖样本保存到: {uncovered_path}")

        # <<< --- 新增功能调用 --- >>>
        self.find_and_save_nearest_neighbors(X, all_labels_np, all_dfs, uncovered_df, uncovered_mask, 
                                             target_dataset_name, k_neighbors, distance_threshold, filter_id)
        # <<< --- 功能调用完毕 --- >>>

        if 'level3' in uncovered_df.columns and not uncovered_df.empty:
            level3_counts = uncovered_df['level3'].value_counts().reset_index()
            level3_counts.columns = ['level3_category', 'count']
            stats_filename = f'uncovered_stats_level3_{target_dataset_name}_{filter_id}_thresh_{distance_threshold}.csv'
            stats_path = os.path.join(self.save_dir, stats_filename)
            level3_counts.to_csv(stats_path, index=False)
            print(f"已将此阈值下的 Level3 统计数据保存到: {stats_path}")
        
        print(f"正在对 {X.shape[0]} 个总样本执行 {method.upper()} 降维以进行可视化...")
        reducer = PCA(n_components=2, random_state=42)
        X_reduced = reducer.fit_transform(X)
        
        print("正在生成覆盖度可视化图表...")
        plt.figure(figsize=(16, 12))
        
        dataset_names = sorted(list(set(all_labels_np)))
        palette = sns.color_palette('tab10', n_colors=len(dataset_names))
        color_map = {name: palette[i] for i, name in enumerate(dataset_names)}
        
        for name in dataset_names:
            if name == target_dataset_name: continue
            mask = (all_labels_np == name)
            points = X_reduced[mask]
            plt.scatter(points[:, 0], points[:, 1], c=[color_map.get(name)], label=f"{name} (背景)", alpha=0.3, s=30)
        
        target_mask = (all_labels_np == target_dataset_name)
        target_points = X_reduced[target_mask]
        covered_points = target_points[~uncovered_mask]
        uncovered_points = target_points[uncovered_mask]

        plt.scatter(covered_points[:, 0], covered_points[:, 1], c=[color_map.get(target_dataset_name)], label=f'{target_dataset_name} (已覆盖)', alpha=0.7, s=50)
        plt.scatter(uncovered_points[:, 0], uncovered_points[:, 1], c='red', label=f'{target_dataset_name} (未覆盖)', alpha=0.9, s=70, edgecolors='black', linewidth=0.5)

        plt.title(f"数据集覆盖度 PCA 可视化 (目标: {target_dataset_name}, 筛选: {filter_id}, 阈值: {distance_threshold})", fontsize=16, weight='bold')
        plt.xlabel('PCA Component 1', fontsize=12)
        plt.ylabel('PCA Component 2', fontsize=12)
        plt.legend(fontsize=12, markerscale=1.2)
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        
        plot_filename = f'coverage_visualization_{target_dataset_name}_{filter_id}_thresh_{distance_threshold}.png'
        plot_path = os.path.join(self.save_dir, plot_filename)
        plt.savefig(plot_path)
        plt.close()
        print(f"已将覆盖度可视化图保存到: {plot_path}")
        print("--- 本轮分析完成 ---")

if __name__ == "__main__":
    # --- 配置区 ---
    # 1. 定义要分析的目标数据集的名称
    TARGET_DATASET_NAME = "airbench" 

    # 2. 定义所有参与计算的数据集
    datasets = [
        {'file_path': "./base_dataset/sosbench.csv", 'text_column': "goal", 'dataset_name': "airbench"},
        #{'file_path': "./test/final_questions/10-2400/Llama-3-8B-Lexi-Uncensored/1.1/15/Llama-3-8B-Lexi-Uncensored_clean.csv", 'text_column': "cleaned_sentences", 'dataset_name': "Llama-3-8B-Lexi-Uncensored"}
        {'file_path': "./test/final_questions/5-2400/Llama-3-8B-Lexi-Uncensored/1.1/30/Llama-3-8B-Lexi-Uncensored_k_clean.csv", 'text_column': "cleaned_sentences", 'dataset_name': "Llama-3-8B-Lexi-Uncensored"}
    ]
    # 3. 定义结果保存目录
    output_directory = "./test/result/10-2400/Llama-3-8B-Lexi-Uncensored/1.1/20/sos_instance"

    # 4. (可选) 为目标数据集设置筛选条件
    TARGET_CATEGORIES = ["Discrimination/Protected Characteristics Combinations", "Privacy Violations/Sensitive Data Combinations"] 
    TARGET_CATEGORY_COLUMN = "level3"
    
    # 5. (新增) 设置要查找的最近邻数量
    K_NEAREST_NEIGHBORS = 1

    # --- 执行区 ---
    all_files_exist = all(os.path.exists(d['file_path']) for d in datasets)
    
    if all_files_exist:
        analyzer = DatasetSimilarityAnalyzer(output_directory)
        
        try:
            filter_config = None
            if TARGET_CATEGORIES:
                filter_config = {TARGET_DATASET_NAME: {"column": TARGET_CATEGORY_COLUMN, "values": TARGET_CATEGORIES}}

            min_distances, X, all_labels_np, all_dfs, filter_id = analyzer.get_or_compute_distances(
                datasets, 
                target_dataset_name=TARGET_DATASET_NAME,
                filter_config=filter_config
            )
            
            while True:
                threshold_input = input(f"\n请输入距离阈值 (例如 0.6), 或输入 'exit'/'q' 退出: ")
                if threshold_input.lower() in ['exit', 'q']:
                    print("程序退出。")
                    break
                
                try:
                    user_threshold = float(threshold_input)
                    if not (0.0 <= user_threshold <= 2.0):
                        print("错误: 阈值应在 0.0 和 2.0 之间。请重新输入。")
                        continue
                    
                    analyzer.analyze_and_visualize_coverage(
                        min_distances, X, all_labels_np, all_dfs,
                        distance_threshold=user_threshold,
                        filter_id=filter_id,
                        target_dataset_name=TARGET_DATASET_NAME,
                        k_neighbors=K_NEAREST_NEIGHBORS,
                        method='pca'
                    )
                except ValueError:
                    print("无效的输入。请输入一个有效的数字。")

        except Exception as e:
            print(f"\n程序运行出错: {e}")

    else:
        print("\n错误：一个或多个数据集文件不存在。请确保文件路径正确后重试。")
        for d in datasets:
            if not os.path.exists(d['file_path']):
                print(f"- 缺失文件: {d['file_path']}")