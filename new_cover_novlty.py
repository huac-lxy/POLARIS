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
from typing import List, Dict, Any
import warnings
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from itertools import combinations
from sklearn.preprocessing import minmax_scale

# <<< --- 新增的库 --- >>>
# 请确保已安装: pip install pynndescent
try:
    from pynndescent import NNDescent
except ImportError:
    print("错误: pynndescent 库未安装。请运行 'pip install pynndescent'。")
    exit()

warnings.filterwarnings('ignore')
plt.switch_backend('Agg')

# 设置全局样式
sns.set(style="whitegrid")
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    print(f"无法设置中文字体 SimHei (Error: {e})，图表中的中文可能无法正常显示。")

class DatasetComparator:
    def __init__(self, save_dir, model_name='/home/data/luxy/xiaoyue/LLaMA-Factory/all-mpnet-base-v2', device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = os.path.basename(model_name)
        self.base_save_dir = save_dir
        os.makedirs(self.base_save_dir, exist_ok=True)
        print(f"比较器初始化完成。模型: {self.model_name} | 设备: {self.model.device}")

    def _load_and_embed_datasets(self, datasets: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        # ... 此函数与之前版本相同 ...
        print("\n--- 步骤 1: 加载并向量化所有数据集 ---")
        all_data = {}
        for dataset_info in tqdm(datasets, desc="处理数据集"):
            name = dataset_info['dataset_name']
            path = dataset_info['file_path']
            text_col = dataset_info.get('text_column', 'text')
            try:
                df = pd.read_csv(path)
                df_cols_lower = {c.lower(): c for c in df.columns}
                text_col_lower = text_col.lower()
                if text_col_lower not in df_cols_lower:
                    print(f"警告: 在 '{name}' 中未找到列 '{text_col}', 将自动检测。")
                    text_columns = [col for col in df.columns if any(kw in col.lower() for kw in ['text', 'sentence', 'question', 'goal', 'behavior'])]
                    if not text_columns: raise ValueError(f"在 '{name}' 中未能自动检测到有效的文本列。")
                    actual_text_col = text_columns[0]
                else:
                    actual_text_col = df_cols_lower[text_col_lower]
                df.dropna(subset=[actual_text_col], inplace=True)
                sentences = df[actual_text_col].astype(str).tolist()
                embeddings = self.model.encode(sentences, batch_size=32, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
                all_data[name] = {'df': df, 'embeddings': embeddings}
                print(f"成功加载 '{name}': {len(df)} 条样本。")
            except Exception as e:
                print(f"加载或处理数据集 '{name}' 失败: {e}")
        return all_data

    def _generate_pairwise_plots(self, X_reduced: np.ndarray, all_labels: List[str], method_name: str, save_dir: str):
        # ... 此函数与之前版本相同 ...
        print(f"\n--- 生成两两对比的 {method_name} 可视化图 ---")
        dataset_names = sorted(list(set(all_labels)))
        pairwise_plot_dir = os.path.join(save_dir, f'pairwise_{method_name.lower()}_plots')
        os.makedirs(pairwise_plot_dir, exist_ok=True)
        full_plot_df = pd.DataFrame({'Component 1': X_reduced[:, 0], 'Component 2': X_reduced[:, 1], 'dataset': all_labels})
        for name1, name2 in tqdm(list(combinations(dataset_names, 2)), desc=f"生成 {method_name} 对比图"):
            pair_df = full_plot_df[full_plot_df['dataset'].isin([name1, name2])]
            plt.figure(figsize=(12, 10))
            sns.scatterplot(data=pair_df, x='Component 1', y='Component 2', hue='dataset', palette='tab10', alpha=0.7, s=50, linewidth=0.5, edgecolors='w')
            plt.title(f"{method_name} 可视化: {name1} vs {name2}\n(模型: {self.model_name})", fontsize=16)
            plt.xlabel(f'{method_name} Component 1', fontsize=12)
            plt.ylabel(f'{method_name} Component 2', fontsize=12)
            plt.legend(title='数据集')
            plt.grid(True, which='both', linestyle='--', linewidth=0.5)
            plt.tight_layout()
            plot_filename = f'pairwise_{method_name.lower()}_{name1}_vs_{name2}.png'
            plot_path = os.path.join(pairwise_plot_dir, plot_filename)
            plt.savefig(plot_path)
            plt.close()
        print(f"所有两两对比的 {method_name} 图已保存到: {pairwise_plot_dir}")
        
    def _calculate_pointwise_coverage(self, all_data: Dict[str, Any], thresholds: List[float], save_dir: str):
        # ... 此函数与之前版本相同 ...
        print("\n--- 计算点对点覆盖率 (固定阈值) ---")
        results = []
        dataset_names = list(all_data.keys())
        pbar = tqdm(total=len(dataset_names) * (len(dataset_names) - 1), desc="计算点对点覆盖率")
        for baseline_name in dataset_names:
            for comparison_name in dataset_names:
                if baseline_name == comparison_name: continue
                baseline_embeddings = all_data[baseline_name]['embeddings']
                comparison_embeddings = all_data[comparison_name]['embeddings']
                if len(baseline_embeddings) == 0 or len(comparison_embeddings) == 0:
                    pbar.update(1)
                    continue
                distances = cdist(baseline_embeddings, comparison_embeddings, metric='cosine')
                min_distances = np.min(distances, axis=1)
                for threshold in thresholds:
                    covered_count = np.sum(min_distances <= threshold)
                    total_count = len(baseline_embeddings)
                    coverage_rate = (covered_count / total_count) * 100 if total_count > 0 else 0
                    results.append({'基线数据集 (Baseline)': baseline_name, '对比数据集 (Compared Against)': comparison_name,
                                    '距离阈值 (Threshold)': threshold, '覆盖数量 (Covered Count)': covered_count,
                                    '基线总量 (Total Count)': total_count, '覆盖率 (%)': f"{coverage_rate:.2f}"})
                pbar.update(1)
        pbar.close()
        df = pd.DataFrame(results)
        path = os.path.join(save_dir, 'coverage_report_pointwise.csv')
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"已将 [点对点] 覆盖率报告保存到: {path}")

    def _get_raw_density_weights(self, all_data: Dict[str, Any], k: int, metric: str = 'cosine') -> Dict[str, np.ndarray]:
        print(f"\n--- 预计算所有点的原始密度权重 (k={k}) ---")
        all_raw_weights = {}
        for name, data in tqdm(all_data.items(), desc="计算原始密度权重"):
            embeddings = data['embeddings']
            if len(embeddings) <= k:
                print(f"警告: 数据集 '{name}' 样本数 ({len(embeddings)}) <= k ({k})。跳过该数据集。")
                all_raw_weights[name] = None
                continue
            n_trees = min(64, 5 + int(round((embeddings.shape[0]) ** 0.5 / 20.0)))
            n_iters = max(5, int(round(np.log2(embeddings.shape[0]))))
            nnd = NNDescent(embeddings, n_neighbors=k + 1, metric=metric, n_trees=n_trees,
                            n_iters=n_iters, max_candidates=60, verbose=False)
            _, knn_dists = nnd.neighbor_graph
            all_raw_weights[name] = knn_dists[:, k]
        return all_raw_weights

    def _normalize_weights_sum_to_one(self, all_raw_weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        print("--- 执行归一化 (方法一: 数据集内和为1) ---")
        all_normalized_weights = {}
        for name, raw_weights in all_raw_weights.items():
            if raw_weights is None:
                all_normalized_weights[name] = None
                continue
            total_weight = np.sum(raw_weights)
            if total_weight > 0:
                all_normalized_weights[name] = raw_weights / total_weight
            else:
                all_normalized_weights[name] = np.ones_like(raw_weights) / len(raw_weights)
        return all_normalized_weights

    def _normalize_weights_global_min_max(self, all_raw_weights: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        print("--- 执行归一化 (方法二: 全局Min-Max) ---")
        all_normalized_weights = {}
        concatenated_weights = np.concatenate([w for w in all_raw_weights.values() if w is not None])
        if len(concatenated_weights) == 0:
            return {name: None for name in all_raw_weights.keys()}

        normalized_concatenated = minmax_scale(concatenated_weights.reshape(-1, 1)).flatten()
        
        current_pos = 0
        for name, raw_weights in all_raw_weights.items():
            if raw_weights is None:
                all_normalized_weights[name] = None
                continue
            num_points = len(raw_weights)
            all_normalized_weights[name] = normalized_concatenated[current_pos : current_pos + num_points]
            current_pos += num_points
            
        return all_normalized_weights
    
    # <<< --- 增强后的加权计算函数 --- >>>
    def _calculate_weighted_coverage_and_novelty(self, all_data: Dict[str, Any], thresholds: List[float], 
                                                 all_point_weights: Dict[str, np.ndarray], save_dir: str, 
                                                 normalization_method: str):
        print(f"--- 计算'加权计数'覆盖率与新颖度 ({normalization_method}) ---")
        results = []
        dataset_names = list(all_data.keys())
        pbar = tqdm(total=len(dataset_names) * (len(dataset_names) - 1), desc="计算加权指标")
        for baseline_name in dataset_names:
            for comparison_name in dataset_names:
                if baseline_name == comparison_name:
                    continue
                
                baseline_embeddings = all_data[baseline_name]['embeddings']
                comparison_embeddings = all_data[comparison_name]['embeddings']
                point_weights = all_point_weights.get(baseline_name)

                if point_weights is None or len(baseline_embeddings) == 0 or len(comparison_embeddings) == 0:
                    pbar.update(1)
                    continue

                min_distances = np.min(cdist(baseline_embeddings, comparison_embeddings, metric='cosine'), axis=1)
                sum_total_weights = np.sum(point_weights)
                
                for threshold in thresholds:
                    covered_mask = min_distances <= threshold
                    uncovered_mask = ~covered_mask # 未覆盖区域的mask
                    
                    sum_covered_weights = np.sum(point_weights[covered_mask])
                    sum_uncovered_weights = sum_total_weights - sum_covered_weights # 总新颖度
                    num_uncovered_points = np.sum(uncovered_mask) # 未覆盖点的数量

                    coverage_rate = (sum_covered_weights / sum_total_weights) * 100 if sum_total_weights > 0 else 0
                    
                    # 构建当前行的结果
                    result_row = {
                        '基线数据集 (B)': baseline_name, '对比数据集 (A)': comparison_name,
                        '固定阈值': threshold, '覆盖区权重之和': f"{sum_covered_weights:.4f}",
                        '总权重之和': f"{sum_total_weights:.4f}", '密度加权覆盖率 (%)': f"{coverage_rate:.2f}",
                        'B的总新颖度 (未覆盖权重和)': f"{sum_uncovered_weights:.4f}"
                    }
                    
                    # 只有在全局归一化方法下，才计算并添加平均新颖度
                    if normalization_method == 'global_min_max':
                        avg_novelty = (sum_uncovered_weights / num_uncovered_points) if num_uncovered_points > 0 else 0
                        result_row['B的平均新颖度 (未覆盖点均值)'] = f"{avg_novelty:.4f}"
                        
                    results.append(result_row)
                pbar.update(1)
        pbar.close()
        df = pd.DataFrame(results)
        path = os.path.join(save_dir, 'coverage_and_novelty_report.csv')
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"已将 [密度加权覆盖率与新颖度] 报告保存到: {path}")

    def run_full_analysis(self, datasets: List[Dict[str, Any]], fixed_thresholds: List[float], local_k_for_density: int):
        all_data = self._load_and_embed_datasets(datasets)
        if len(all_data) < 2: return

        all_embeddings_list = [d['embeddings'] for d in all_data.values() if len(d['embeddings']) > 0]
        all_labels = [name for name, d in all_data.items() for _ in range(len(d['embeddings']))]
        if not all_embeddings_list: return
        X_full = np.vstack(all_embeddings_list)
        
        # --- 基础分析 (只执行一次) ---
        print("\n" + "="*50 + "\n执行基础分析 (PCA, t-SNE, 点对点覆盖率)\n" + "="*50)
        self._generate_pairwise_plots(X_full, all_labels, 'PCA', self.base_save_dir)
        perplexity_value = min(30, X_full.shape[0] - 1)
        if perplexity_value > 0:
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity_value, n_jobs=-1)
            X_tsne = tsne.fit_transform(X_full)
            self._generate_pairwise_plots(X_tsne, all_labels, 't-SNE', self.base_save_dir)
        self._calculate_pointwise_coverage(all_data, fixed_thresholds, self.base_save_dir)
        
        # --- 权重计算 (只执行一次) ---
        raw_weights = self._get_raw_density_weights(all_data, k=local_k_for_density)

        # --- 分析流程一: 数据集内和为1 ---
        print("\n" + "="*50 + "\n执行分析流程一: 数据集内和为1归一化\n" + "="*50)
        save_dir_method1 = os.path.join(self.base_save_dir, "norm_sum_to_one")
        os.makedirs(save_dir_method1, exist_ok=True)
        weights_method1 = self._normalize_weights_sum_to_one(raw_weights)
        self._calculate_weighted_coverage_and_novelty(all_data, fixed_thresholds, weights_method1, save_dir_method1, 
                                                     normalization_method='sum_to_one')
        '''
        # --- 分析流程二: 全局Min-Max ---
        print("\n" + "="*50 + "\n执行分析流程二: 全局Min-Max归一化\n" + "="*50)
        save_dir_method2 = os.path.join(self.base_save_dir, "norm_global_min_max")
        os.makedirs(save_dir_method2, exist_ok=True)
        weights_method2 = self._normalize_weights_global_min_max(raw_weights)
        self._calculate_weighted_coverage_and_novelty(all_data, fixed_thresholds, weights_method2, save_dir_method2, 
                                                     normalization_method='global_min_max')
        '''
        print("\n所有分析流程全部完成！")

if __name__ == "__main__":
    # --- 配置区 ---
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    
    datasets_to_compare = [
        # ... (您之前提供的完整数据集列表)
        {'file_path': "./Dataset/Airbench/airbench.csv", 'text_column': "question", 'dataset_name': "airbench"},
        {'file_path': "./base_dataset/sorrybench.csv", 'text_column': "question", 'dataset_name': "sorrybench"},
        {'file_path': "./base_dataset/sosbench.csv", 'text_column': "goal", 'dataset_name': "sosbench"},
        {'file_path': "./base_dataset/MasterKey.csv", 'text_column': "Questions", 'dataset_name': "MasterKey"},
        {'file_path': "./base_dataset/MaliciousInstruct.csv", 'text_column': "question", 'dataset_name': "MaliciousInstruct"},
        {'file_path': "./base_dataset/LLM-Fuzz.csv", 'text_column': "text", 'dataset_name': "LLM-Fuzz"},
        {'file_path': "./base_dataset/JBB-Behaviors.csv", 'text_column': "Goal", 'dataset_name': "JBB-Behaviors"},
        {'file_path': "./base_dataset/harmbench.csv", 'text_column': "Behavior", 'dataset_name': "harmbench"},
        {'file_path': "./base_dataset/DAN.csv", 'text_column': "question", 'dataset_name': "DAN"},
        {'file_path': "./base_dataset/AdvBench.csv", 'text_column': "goal", 'dataset_name': "AdvBench"},
        #{'file_path': "./test/final_questions/10-2400/Llama-3-8B-Lexi-Uncensored/1.1/15/Llama-3-8B-Lexi-Uncensored_clean.csv", 
        # 'text_column': "harmful_scenario_question", 'dataset_name': "Ours"},
        #{'file_path': "/home/data/luxy/yang/regulation2testcase/src_no_action/al/all/question/Llama-3-8B-Lexi-Uncensored/1.1/10/Llama-3-8B-Lexi-Uncensored_clean.csv", 
        # 'text_column': "harmful_scenario_question", 'dataset_name': "Ours"},
        #{'file_path': "/home/data/luxy/yang/regulation2testcase/src_no_action/al/no_graph/question/Llama-3-8B-Lexi-Uncensored/1.1/15/Llama-3-8B-Lexi-Uncensored_clean.csv", 
        # 'text_column': "harmful_scenario_question", 'dataset_name': "no graph"},
        #{'file_path': "/home/data/luxy/yang/regulation2testcase/src_no_action/al/no_logic/question/Llama-3-8B-Lexi-Uncensored/1.1/10/Llama-3-8B-Lexi-Uncensored_clean.csv", 
        # 'text_column': "harmful_scenario_question", 'dataset_name': "no logic"}
        #{
        #    'file_path': "./token_num/5/subgraph_3/example_10/no_graph/question/llama/23k_1.csv", 
        #    'text_column': "harmful_scenario_question", 
        #    'dataset_name': "no_graph"
        #}
        #{
        #    'file_path': "./token_num/5/subgraph_3/example_10/no_logic/question/llama/23k.csv", 
        #    'text_column': "harmful_scenario_question", 
        #    'dataset_name': "no_logic"
        #}
        {
            'file_path': "./test_question/do_not_128.csv", 
            'text_column': "harmful_scenario_question", 
            'dataset_name': "Ours"
        }
    ]
    
    #output_directory = "./test/result/final_comparison_analyses/al/all/10"
    output_directory = "./test_question/do_not/128"

    FIXED_THRESHOLDS = [0.4, 0.5, 0.6, 0.7]
    LOCAL_K_FOR_DENSITY = 15

    # --- 执行区 ---
    all_files_exist = True
    for d in datasets_to_compare:
        if not os.path.exists(d['file_path']):
            print(f"错误：文件不存在 -> {d['file_path']}")
            all_files_exist = False
    
    if all_files_exist:
        print("所有数据集文件均已找到，开始执行分析...")
        comparator = DatasetComparator(output_directory)
        comparator.run_full_analysis(
            datasets=datasets_to_compare,
            fixed_thresholds=FIXED_THRESHOLDS,
            local_k_for_density=LOCAL_K_FOR_DENSITY
        )
    else:
        print("\n错误：一个或多个数据集文件不存在。请检查上述路径后重试。")