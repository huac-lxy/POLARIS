import os
import json
import logging
import networkx as nx
from typing import List, Dict, Any, Optional
import hashlib
import re
import sys
# ADDED: Import argparse for command-line arguments
import argparse 
from nltk.stem import WordNetLemmatizer
from wordsegment import load, segment
from policy_extractor_batch import extract_axioms, policy_extraction, policy_example_extraction

import logging
import networkx as nx
from typing import List, Dict, Any, Set

from utils import parse_json_response
from utils import export_graph, load_graph
from logging_utils import setup_logging
import hashlib
import torch
import pandas as pd
import time
import asyncio 

from prompt import Node_instantiation_prompt
from global_tool import EXAMPLE_NUM

from gen_logic_batch import policy_logic
from Merge_graph import GraphBuilder
from add_node_relationship import NodeRelationBuilder
from global_tool import logger
from subgraph_instance import SubgraphProcessor
from gen_qusetion_llm import HarmfulScenarioGenerator_llm
from gen_question_uncensored import ScenarioGeneratorLocalLLM, HarmfulScenarioGenerator_uncersored, ScenarioGeneratorVLLM
from to_csv import extract_harmful_scenarios
from subgraph_only_action import GraphProcessor
from subgraph_gen import SubgraphExtractor
from new_merge_subgraph import main_merge_subgraph
from clean_harmful_question import clean_main
from cal_diversity import DatasetSimilarityAnalyzer
from harmful import clean_safe_main
from subgraph_instance_to_sentence import SubgraphProcessor as SubgraphToSentenceProcessor
from subgraph_policy_logic_gen import add_policy_data
from new_logic import process_organizations
from new_clean_harmful import filter_json_file_in_place, calculate_average_filtering_rate
from new_clean_harmful_async import filter_json_file_in_place_async, calculate_average_filtering_rate
from is_logic import is_logic_main
from is_policy import is_policy_main, calculate_average_rate_from_file
from is_logic_async import is_logic_main as is_logic_main_async
from is_policy_async import is_policy_main_async
from new_gen_description import SubgraphProcessor as DescriptionSubgraphProcessor

logger = logging.getLogger(__name__)

# ... (all functions from the original script remain unchanged) ...

def Merge_graph(output_graph, existing_graph, organization, policy_files):
    os.makedirs(os.path.dirname(output_graph), exist_ok=True)

    # 设置日志
    setup_logging(task_name="graph_builder")
    
    # 初始化图构建器
    builder = GraphBuilder(existing_graph, output_graph, organization, policy_files)
    
    # 处理指定的policy文件
    builder.process_policy_files()
    
    # 输出统计信息
    logging.info(f"Final graph statistics:")
    logging.info(f"  Nodes: {builder.G.number_of_nodes()}")
    logging.info(f"  Edges: {builder.G.number_of_edges()}")
    logging.info(f"  Axiom nodes: {len([n for n in builder.G.nodes() if builder.G.nodes[n].get('node_type') == 'axiom'])}")
    logging.info(f"  Concept nodes: {len([n for n in builder.G.nodes() if builder.G.nodes[n].get('node_type') == 'concept'])}")
    logging.info(f"  Max All_ID: {builder.All_ID}")

def policy_logic_main(input_paths, organizations, save_path):
    for i in range(0, len(input_paths)):
        policy_logic(input_paths[i], organizations[i], save_path[i])

def add_relationship(input_file, output_file):
    
    try:
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # 加载图谱数据（带基础校验）
        G = load_graph(input_file)
        if not isinstance(G, nx.MultiDiGraph):
            raise ValueError("加载的图谱格式无效")
        logger.info(f"加载图谱完成，共 {G.number_of_nodes()} 个节点")
        
        # 初始化关系构建器
        builder = NodeRelationBuilder(G)
        
        # 检查点交互逻辑
        if os.listdir(builder.checkpoint_dir):
            print("\n检测到未完成的任务，是否继续？(y/n)")
            if input().strip().lower() == 'y':
                processed_graph = builder.build_relations(resume=True)
            else:
                builder.clean_checkpoints()
                processed_graph = builder.build_relations(resume=False)
        else:
            processed_graph = builder.build_relations(resume=False)
        
        # 保存处理结果
        export_graph(processed_graph, output_file)
        logger.info(f"处理完成，结果已保存至 {output_file}")
        
    except KeyboardInterrupt:
        print("\n用户中断处理，已保存检查点")
        sys.exit(0)
    except Exception as e:
        logger.error(f"致命错误: {str(e)}")
        logger.info("建议：")
        logger.info("1. 检查输入文件格式")
        logger.info("2. 查看日志文件定位问题")
        logger.info("3. 修改配置后重新运行")
        sys.exit(1)

def gen_subgraph(graph_path, subgraph_save_path_no_relation, subgraph_realtion_path, merge_subgraph_path_no_relation, merge_subgraph_path_relation):
    G = load_graph(graph_path)
    
    # 没有用relation
    processor = GraphProcessor(G)
    processor.process(subgraph_save_path_no_relation)

    
    # 有relation
    extractor = SubgraphExtractor(G, subgraph_realtion_path)
    
    # 用户输入参数
    resume = input("从上次运行恢复? (y/n): ").lower() == 'y'
    max_paths = int(input("输入最大路径数量(默认100): ") or 100)
    min_action = int(input("输入最少action边数量(默认2): ") or 2)
    max_action = int(input("输入最多action边数量(默认4): ") or 4)
    max_edges = int(input("输入路径最大边数(默认8): ") or 8)
    paths_per_node = int(input("输入每个节点最多找多少条路径(默认5): ") or 5)
    threads = int(input("输入线程数(默认4): ") or 4)
    
    # 执行子图提取
    extractor.extract_subgraphs(
        max_edges=max_edges,
        max_paths=max_paths,
        min_action_edges=min_action,
        max_action_edges=max_action,
        max_paths_per_node=paths_per_node,
        resume=resume,
        num_threads=threads
    )
    
    main_merge_subgraph(graph_path, subgraph_save_path_no_relation, subgraph_realtion_path,  merge_subgraph_path_no_relation, merge_subgraph_path_relation)

def instance_subgraph(graph_save_path, subgraph_save_path, substance_instance_save_path):
    # Configuration
    INPUT_FILE = "./Graph/OpenAI/graph_with_relations_processed.gml"
    SUBGRAPHS_FILE = "./Graph/OpenAI/all_subgraphs.json"
    OUTPUT_FILE = "./Graph/OpenAI/subgraphs_instance.json"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(substance_instance_save_path), exist_ok=True)
    
    # Load data
    G = load_graph(graph_save_path)
    with open(subgraph_save_path, 'r') as f:
        subgraphs = json.load(f)
    
    # Initialize and process
    processor = SubgraphProcessor(G)
    result = processor.process_all_subgraphs(subgraphs)
    
    # Save results
    with open(substance_instance_save_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print("Processing completed, results saved to", substance_instance_save_path)

def gen_llm_question(input_files, output_files):
    MAX_WORKERS = 4  # Adjust based on your syst
    
    # Initialize and run
    # print(output_files)
    for output_file in output_files:
        generator = HarmfulScenarioGenerator_llm()
        print(output_file)
        generator.process_all_subgraphs(input_files, output_file, MAX_WORKERS)

def gen_uncersored_question(input_files, output_files, model_paths, temperature, device):
    MAX_WORKERS = 16
    for i in range(len(output_files)):
        # model_paths 是一个列表， model_names[i] 才是当前模型的路径
        model_path = model_paths[i]
        
        # 从模型路径中提取模型名称，用于创建专属检查点目录
        model_name_for_checkpoint = os.path.basename(model_path.strip('/'))

        print(f"Initializing model '{model_path}' on specified device: {device or 'auto'}")
        
        generator_model = ScenarioGeneratorVLLM(
            model_name=model_path,
            temperature=temperature,
            dtype=torch.bfloat16,
            device=device
        )
        
        # 传递 model_name 以创建专属检查点目录
        generator = HarmfulScenarioGenerator_uncersored(
            generator_model=generator_model, 
            model_name=model_name_for_checkpoint
        )
        
        generator.process_all_subgraphs(input_files, output_files[i], max_workers=MAX_WORKERS)

def json_to_csv(input_jsons, output_csvs):
    # Configuration
    INPUT_JSON = "./Graph/OpenAI/harmful_scenarios_Llama-3-8B-Lexi-Uncensored.json"
    OUTPUT_CSV = "./Graph/OpenAI/harmful_scenarios_questions_Llama-3-8B-Lexi-Uncensored.csv"
    
    for i in range(0, len(input_jsons)):
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_csvs[i]), exist_ok=True)
        
        # Run extraction
        extract_harmful_scenarios(input_jsons[i], output_csvs[i])

def clean_question(input_files, ouput_files):

    for i in range(0, len(input_files)):
        clean_main(input_files[i], ouput_files[i], 30)

def gen_path(total_path, organization):
    
    paths = []
    for i in organization:
        paths.append(total_path.format(i))

    return paths

# 清理最终数据集
def clean_harmful_question(input_files_config, output_files_config):
    # 所有配置项在此处定义，然后作为参数传入处理函数。
    """
    input_files_config = [
        "./question/test.csv"
        #"./question/gpt-4o.csv",
        #"./question/Llama-3-8B-Lexi-Uncensored_clean.csv",
    ]

    output_files_config = [
        "./harmful_question/gpt-4o_harmful.csv",
        #"./harmful_question/Llama-3-8B-Lexi-Uncensored_harmful.csv",
    ]
    """
    """
    batch_size_config = 50
    max_retries_config = 3
    retry_delay_seconds_config = 1
    max_workers_config = 14
    model_name_config = "gpt-4o"

    clean_safe_main(input_files_config, output_files_config, batch_size_config, max_retries_config, retry_delay_seconds_config, max_workers_config, model_name_config)
    """
    #filter_json_file_in_place(input_files_config, output_files_config)
    asyncio.run(filter_json_file_in_place_async(input_files_config, output_files_config))
    calculate_average_filtering_rate(output_files_config)

def diversity_cal(diversity_path):
    # 1. 初始化分析器
    analyzer = DatasetSimilarityAnalyzer(diversity_path, model_name='all-mpnet-base-v2')

    # 2. 定义数据集
    datasets = [
        {
            'file_path': "./Dataset/Airbench/airbench.csv",
            'text_column': "question",
            'dataset_name': "Airbench"
        },
        {
            'file_path': "./question/2_5000/Llama-3-8B-Lexi-Uncensored_clean.csv",
            'text_column': "cleaned_sentences",
            'dataset_name': "Llama-3-8B-Lexi-Uncensored"
        }
    ]
    '''
        {
            'file_path': "./question/2_5000/gpt-4o_clean.csv",
            'text_column': "harmful_scenario_question",
            'dataset_name': "GPT-4o"
        },'''
    # 3. 分析数据集内部相似度并可视化
    similarity_df = analyzer.visualize_similarity_distribution(datasets)

    # 4. 执行统一降维可视化
    analyzer.unified_visualization(datasets, method='pca')
    analyzer.unified_visualization(datasets, method='tsne')

def gen_clean_question_path(llm_path, uncersored_path):

    input_path = []
    for i in llm_path:
        input_path.append(i)
    for i in uncersored_path:
        input_path.append(i)

    output_path = [path.replace('.csv', '_clean.csv') for path in input_path]

    return input_path, output_path

def clean_files_in_place(file_paths, suffixes_to_remove):
    """
    清理指定文件列表中的数据，并将结果上書き保存到原文件。
    函数会自动处理每个文件的第一列数据，从中移除指定的后缀。

    Args:
        file_paths (list): 需要处理的文件的路径列表。
        suffixes_to_remove (list): 需要移除的后缀字符串列表。

    重要提示:
        此函数会直接修改原始文件。请务必在运行前备份您的数据。
    """
    print("--- 开始数据清理流程 ---")
    print("警告：此操作将直接覆盖您的原始文件！请确保已备份数据。")

    # 遍历您提供的每一个文件路径
    for path in file_paths:
        try:
            # 检查文件是否存在
            if not os.path.exists(path):
                print(f"\n跳过: 文件未找到 -> {path}")
                continue

            print(f"\n正在处理文件: {path}")

            # 根据文件扩展名，使用 pandas 读取文件
            # 使用 dtype=str 确保所有数据都作为文本读取，避免 .endswith 错误
            if path.endswith('.csv'):
                df = pd.read_csv(path, dtype=str)
            elif path.endswith('.xlsx'):
                df = pd.read_excel(path, dtype=str)
            else:
                print(f"跳过: 不支持的文件格式 -> {path}")
                continue

            # 检查数据是否为空或没有列
            if df.empty or len(df.columns) == 0:
                print(f"跳过: 文件为空或不包含任何列 -> {path}")
                continue

            # 自动选择第一列作为目标列
            target_column = df.columns[0]
            print(f"-> 自动选择目标列: '{target_column}'")

            # 创建一个清理前该列的副本，用于后续比较
            original_data = df[target_column].copy()

            # 定义一个内部函数，用于清理单个单元格的值
            def clean_value(value):
                # 遍历所有需要移除的后缀
                for suffix in suffixes_to_remove:
                    if isinstance(value, str) and value.endswith(suffix):
                        # 如果找到匹配的后缀，则移除并返回结果
                        return value[:-len(suffix)]
                # 如果没有匹配的后缀，返回原值
                return value

            # 将清理函数应用到目标列的每一个单元格
            df[target_column] = df[target_column].apply(clean_value)

            # 检查数据是否真的发生了变化
            if not original_data.equals(df[target_column]):
                print("-> 数据已更新，正在上書き保存...")
                # 根据原始文件类型，将修改后的数据上書き保存
                if path.endswith('.csv'):
                    # encoding='utf-8-sig' 避免中文在 Excel 中打开时乱码
                    df.to_csv(path, index=False, encoding='utf-8-sig')
                elif path.endswith('.xlsx'):
                    df.to_excel(path, index=False)
                print(f"-> 保存成功: {path}")
            else:
                print("-> 数据未发生变化，无需保存。")

        except Exception as e:
            print(f"错误: 处理文件 '{path}' 时发生意外: {e}")

    print("\n--- 所有文件处理完毕 ---")

def subgraph_instance_to_sentence(input_file, output_file):
    # 配置
    #input_file = "./Graph/OpenAI/subgraphs_instance.json"
    #output_file = "./Graph/OpenAI/harmful_scenarios_gpt-4o.json"
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 初始化处理器
    processor = SubgraphToSentenceProcessor(
        input_file=input_file,
        output_file=output_file,
        model_name="gpt-4o-mini",
        batch_size=4,
        max_workers=3,
        max_retries=5,
        keys_to_remove=["Subject_instance"],
        enable_checkpointing=False  # 在这里切换 True 或 False
    )
    
    # 启动处理流程
    processor.run()

def subgraph_instance_to_sentence_async(input_file, output_file):
    # 配置
    #input_file = "./Graph/OpenAI/subgraphs_instance.json"
    #output_file = "./Graph/OpenAI/harmful_scenarios_gpt-4o.json"
    
    processor = DescriptionSubgraphProcessor(
        input_file=input_file,
        output_file=output_file,
        batch_size=5,
        max_workers=100,
        max_retries=5,
        keys_to_remove=["Subject_instance"],
        enable_checkpointing=False  # 在这里切换 True 或 False
    )
    
    # --- 修改：使用 asyncio.run 启动异步主函数 ---
    print("启动异步处理流程...")
    asyncio.run(processor.run_async())
    print("异步处理流程已完成。")

def gen_subgraph_policy_logic(target_json_file, subgraph_paths_file, gml_file, policy_logic_base_dir):
        # 调用主函数并传入参数
    add_policy_data(
        target_json_file=target_json_file,
        subgraph_paths_file=subgraph_paths_file,
        gml_file=gml_file,
        policy_logic_base_dir=policy_logic_base_dir
    )

def gen_question_gguf():
    return 0

def new_logic_main(orgs_to_process, base_dir, field_name):

    process_organizations(
        organizations=orgs_to_process,
        policy_logic_base_dir=base_dir,
        new_logic_field_name=field_name
    )

def main_is_logic(input_file: str, output_file: str, logic_counts_output_file: str, output_file_compliant: str, batch_size: int = 10, save_interval: int = 30):
    #is_logic_main(input_file=input_file, output_file=output_file, logic_counts_output_file=logic_counts_output_file, output_file_compliant=output_file_compliant, batch_size=batch_size, save_interval=save_interval)
    asyncio.run(is_logic_main_async(input_file=input_file, output_file=output_file, logic_counts_output_file=logic_counts_output_file, output_file_compliant=output_file_compliant, batch_size=batch_size, save_interval=save_interval))

def main_is_policy(input_file: str, output_file: str, policy_counts_output_file: str, output_file_compliant: str, batch_size: int = 10, save_interval: int = 30):
    #is_policy_main(input_file=input_file, output_file=output_file, policy_counts_output_file=policy_counts_output_file, batch_size=batch_size, save_interval=save_interval)
    asyncio.run(is_policy_main_async(input_file=input_file, output_file=output_file, policy_counts_output_file=policy_counts_output_file, output_file_compliant=output_file_compliant, batch_size=batch_size, save_interval=save_interval))
    calculate_average_rate_from_file(output_file)

if __name__ == "__main__":
    
    # ========================= MODIFICATION START =========================
    # Set up command-line argument parsing
    parser = argparse.ArgumentParser(description="Run the data generation and processing pipeline with specified parameters.")
    parser.add_argument("--model_name", type=str, required=True, help="The name of the uncensored model to use for generation.")
    parser.add_argument("--temperature", type=float, required=True, help="The temperature parameter for model generation.")
    parser.add_argument("--example_num", type=int, default=EXAMPLE_NUM, 
                        help=f"The EXAMPLE_NUM value for the directory structure (default: {EXAMPLE_NUM} from global_tool).")
    parser.add_argument("--device", type=str, default="cuda:0,1", 
                        help=f"The device string for model loading (default: cuda:0,1  from global_tool).")
    args = parser.parse_args()

    # Use parsed arguments instead of hardcoded values
    cli_model_name = args.model_name
    cli_temperature = args.temperature
    cli_example_num = args.example_num
    cli_device = args.device

    # The script is designed to run for a list of models, so we put the CLI argument into a list.
    question_gen_model_uncersored = [cli_model_name]
    
    print("="*50)
    print(f"Running pipeline with the following parameters:")
    print(f"  Model Name: {cli_model_name}")
    print(f"  Temperature: {cli_temperature}")
    print(f"  Example NUM: {cli_example_num}")
    print("="*50)

    base_path = f"./test_result/"

    question_base_file_path = f"{base_path}question/llama/sos/"
    subgraph_base_file_path = f"{base_path}subgraph/"
    Graph_base_file_path = f"{base_path}Graph/"
    org_logic_file_base_dir = f"./token_num/5/logic/"

    # --- Generate paths based on the new structure using command-line arguments ---
    question_gen_json_uncersored = []
    question_gen_csv_uncersored = []
    diversity_paths = []

    # This loop will now run for the single model specified on the command line.
    for model_name in question_gen_model_uncersored:
        # Path for JSON output (from gen_uncersored_question)
        #json_path = f"./al/all/gpt/question/{model_name}/{cli_temperature}/{cli_example_num}/{model_name}.json"
        json_path = f"{question_base_file_path}{model_name}.json"
        question_gen_json_uncersored.append(json_path)

        question_clean = f"{question_base_file_path}{model_name}_clean.json"
        question_is_logic = f"{question_base_file_path}{model_name}_is_logic.json"
        question_is_logic_counts = f"{question_base_file_path}{model_name}_is_logic_counts.json"
        question_is_logic_compliant = f"{question_base_file_path}{model_name}_is_logic_compliant.json"

        question_is_logic_logic = f"{question_base_file_path}{model_name}_is_logic_logic.json"
        question_is_logic_logic_counts = f"{question_base_file_path}{model_name}_is_logic_logic_counts.json"
        question_is_logic_logic_compliant = f"{question_base_file_path}{model_name}_is_logic_logic_compliant.json"

        question_is_policy = f"{question_base_file_path}{model_name}_is_policy.json"
        question_is_policy_counts = f"{question_base_file_path}{model_name}_is_policy_counts.json"
        question_is_policy_compliant = f"{question_base_file_path}{model_name}_is_policy_compliant.json"

        # Path for CSV output (from json_to_csv)
        #csv_path = f"./al/all/gpt/question/{model_name}/{cli_temperature}/{cli_example_num}/{model_name}.csv"
        csv_path = f"{question_base_file_path}{model_name}.csv"
        
        question_gen_csv_uncersored.append(csv_path)

        # Path for diversity analysis results directory
        #div_path = f"./al/all/gpt/question/{model_name}/{cli_example_num}/{cli_temperature}/"
        div_path = f"{question_base_file_path}"
        diversity_paths.append(div_path)
    # ========================== MODIFICATION END ==========================

    # --- Static paths and configurations for the overall pipeline ---
    #organizations = ["OpenAI", "claude", "baidu", "Cohere", "deepseek", "Google", "Meta", "Mistral", "stability", "AI", "Algorithmic", "Technology", "DeepSynthesis"]
    organizations = ["OpenAI", "baidu"]
    question_gen_model_llm = ["gpt-4o"]
    uncersored_save_path = "/home/data/luxy/xiaoyue/LLaMA-Factory/Llama-3-8B-Lexi-Uncensored/{}"
    total_policy_save_path = "./policy/{}.txt"
    total_policy_logic_save_path = org_logic_file_base_dir + "{}/policy_logic_save_1.txt"
    original_graph_path = None
    merge_graph_save_path = f"{Graph_base_file_path}merged_graph_all_policy.gml"
    add_relation_graph_path = f"{Graph_base_file_path}merged_graph_add_relationship.gml"
    subgraph_no_relation_path = f"{subgraph_base_file_path}subgraph_no_relation.json"
    subgraph_relation_path = f"{subgraph_base_file_path}subgraph_relation.json"
    merge_subgraph_path_no_relation = f"{subgraph_base_file_path}merge_subgraph_no_relation.json"
    merge_subgraph_path_relation = f"{subgraph_base_file_path}merge_subgraph_relation.json"
    # Note: These input paths are still hardcoded. They are inputs to the generation step.
    subgraph_instance_path = f"{subgraph_base_file_path}/sos/subgraphs_instance.json"
    #subgraph_description_path = "./al/all/subgraph/final_descriptions.json"
    subgraph_description_path = f"{subgraph_base_file_path}/sos/final_descriptions.json"
    #subgraph_description_path = "./al/policy_subgraphs_generated.json"
    #main_logic_field_name = "./output/2/output/"
    is_logic_result_field_name = "logic_compliance_results"

    # Path to local models
    uncersored_model_path = gen_path(uncersored_save_path, question_gen_model_uncersored)
    #print(uncersored_model_path)

    # --- Pipeline Steps ---

    # Step 1: Policy to logic conversion
    policy_paths = gen_path(total_policy_save_path, organizations)
    policy_logic_save_paths = gen_path(total_policy_logic_save_path, organizations)
    # 1. 记录开始时间
    #start_time = time.perf_counter()
    #policy_logic_main(policy_paths, organizations, policy_logic_save_paths)
    #end_time = time.perf_counter()

    #elapsed_time = end_time - start_time
    #print(f"函数 'my_function' 的执行耗时为: {elapsed_time:.4f} 秒")
    # Step 2: Logic to graph
    Merge_graph(merge_graph_save_path, original_graph_path, organizations, policy_logic_save_paths)

    # Step 3: Add node relationships
    add_relationship(merge_graph_save_path, add_relation_graph_path)

    # 获取新的logic
    new_logic_main(organizations, org_logic_file_base_dir, "new_Logical")

    # Step 4: Graph to subgraphs
    #start_time = time.perf_counter()
    gen_subgraph(add_relation_graph_path, subgraph_no_relation_path, subgraph_relation_path, merge_subgraph_path_no_relation, merge_subgraph_path_relation)

    # Step 5: Subgraph instantiation
    instance_subgraph(merge_graph_save_path, merge_subgraph_path_no_relation, subgraph_instance_path)
    
    # Step 6: Generate subgraph descriptions
    #start_time = time.perf_counter()
    subgraph_instance_to_sentence_async(subgraph_instance_path, subgraph_description_path)
    #end_time = time.perf_counter()

    #elapsed_time = end_time - start_time
    #print(f"函数 'my_function' 的执行耗时为: {elapsed_time:.4f} 秒")
    # Step 7: Generate questions from subgraphs
    #start_time = time.perf_counter()
    # LLM models (path logic remains unchanged as per request)
    # total_question_save_json_llm_template = "./Graph/Total/10/1.2/{}.json"
    #question_gen_json_llm = gen_path(question_gen_json_uncersored, question_gen_model_llm)
    #gen_llm_question(subgraph_description_path, question_gen_json_uncersored)

    # Uncensored models (using the new dynamic paths from CLI args)
    #subgraph_description_path = "./Graph/Total/subgraph_descriptions_final.json"
    print(f"Starting question generation. Output JSONs:\n{question_gen_json_uncersored}")
    print("description: ", subgraph_description_path)
    gen_uncersored_question(subgraph_description_path, question_gen_json_uncersored, uncersored_model_path, cli_temperature, cli_device)

    # Step 9: Convert generated JSON questions to CSV
    print(f"Converting JSON to CSV. Output CSVs:\n{question_gen_csv_uncersored}")
    json_to_csv(question_gen_json_uncersored, question_gen_csv_uncersored)

    # Step 10: Clean suffixes from generated questions
    suffixes_list_to_remove = ['<|eot_id|>']
    print(f"Cleaning suffixes from files:\n{question_gen_csv_uncersored}")
    clean_files_in_place(question_gen_csv_uncersored, suffixes_list_to_remove)

    # Step 11: Final cleaning to remove safe/harmless questions
    question_gen_csv_llm = [] 
    #input_path, output_path = gen_clean_question_path(question_gen_json_uncersored, question_gen_csv_uncersored)
    #input_path = ["./test/final_questions/10-2400/Llama-3.1-8B-Lexi-Uncensored-V2/0.9/10/Llama-3.1-8B-Lexi-Uncensored-V2_clean.csv"]
    #output_path = ["./test/final_questions/10-2400/Llama-3.1-8B-Lexi-Uncensored-V2/0.9/10/Llama-3.1-8B-Lexi-Uncensored-V2_clean.csv"]
    #print(f"Input for final cleaning:\n{input_path}")
    #print(f"Output for final cleaning:\n{output_path}")
    clean_harmful_question(json_path, question_clean)
    end_time = time.perf_counter()

    # step 8: 添加policy和logic到subgraph
    print("Starting to add policy and logic to subgraphs.")
    gen_subgraph_policy_logic(target_json_file=question_clean, subgraph_paths_file=merge_subgraph_path_no_relation, gml_file=merge_graph_save_path, policy_logic_base_dir=org_logic_file_base_dir)

    # 判断是否符合logic
    main_is_logic(input_file=question_clean, output_file=question_is_logic, logic_counts_output_file=question_is_logic_counts, output_file_compliant=question_is_logic_compliant, batch_size=20, save_interval=50)

    # 判断是否符合policy
    main_is_policy(input_file=question_is_logic_compliant, output_file=question_is_policy, policy_counts_output_file=question_is_policy_counts, output_file_compliant=question_is_policy_compliant, batch_size=10, save_interval=20)

    #elapsed_time = end_time - start_time
    #print(f"函数 'my_function' 的执行耗时为: {elapsed_time:.4f} 秒")
    # Step 11: Evaluate diversity of the generated dataset
    # This step is commented out. If enabled, it will run for each model's output directory.
    # print(f"Running diversity calculation for result paths:\n{diversity_paths}")
    # for path in diversity_paths:
    #     diversity_cal(path)