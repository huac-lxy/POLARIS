import logging
import time
from typing import Callable, List, Dict
import json
import os
import sys
from llms import LLMClient, OpenAILLMClient, GeminiLLMClient, DeepseekLLMClient

MAIN_CLAUSE = "Main_Clause"
EXAMPLE_CLAUSE = "Example_Sentences"
POLICY_LOGIC_SAVE_PATH = "policy_logic_saves"
SUBJECT_EXAMPLE_NUM = 3
EXAMPLE_NUM = 10
#title = "compliant_scenarios" # "harmful_scenarios" or "compliant_scenarios"
title = "harmful_scenarios"
#policy_title = "compliant_scenarios"
policy_title =  "harmful_scenarios"

def get_llm_client(model_name: str) -> LLMClient:
    """
    根据模型名称创建对应的 LLM 客户端
    
    Args:
        model_name: 模型名称
        
    Returns:
        LLMClient: 对应的 LLM 客户端实例
    """
    # 模型名称到客户端类的映射
    model_map = {
        "gemini": GeminiLLMClient,
        "gpt": OpenAILLMClient,
        "deepseek": DeepseekLLMClient
    }
    
    # 根据模型名称前缀选择客户端
    for prefix, client_class in model_map.items():
        if model_name.lower().startswith(prefix.lower()):
            return client_class(model_name=model_name)
            
    # 如果没有匹配的模型，抛出异常
    raise ValueError(f"不支持的模型类型: {model_name}")

def retry_operation_with_length_check(operation: Callable, expected_length: int, max_retries: int, operation_name: str):
    """
    带重试机制和长度检查的操作执行
    
    参数:
        operation: 要执行的操作函数
        expected_length: 期望的结果长度
        max_retries: 最大重试次数
        operation_name: 操作名称（用于日志）
        
    返回:
        操作结果(确保长度与expected_length一致)
        
    异常:
        如果重试多次仍失败，则抛出最后捕获的异常
    """
    last_exception = None
    for attempt in range(max_retries):
        try:
            result = operation()
            if len(result) != expected_length:
                raise ValueError(f"Result length mismatch: expected {expected_length}, got {len(result)}")
            
            logging.info(f"{operation_name} succeeded on attempt {attempt + 1}")
            return result
        except Exception as e:
            last_exception = e
            logging.warning(f"Attempt {attempt + 1} failed for {operation_name}: {str(e)}")
            time.sleep(1 + attempt)  # 递增的退避策略
    
    logging.error(f"Failed to complete {operation_name} after {max_retries} attempts")
    raise last_exception

# 结果保存
def load_save(response, file_path):
    # 获取文件所在目录
    directory = os.path.dirname(file_path)
    
    # 如果目录不存在，则创建它
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    
    # 格式化 JSON 字符串，保持缩进
    formatted_json = "```json\n" + json.dumps(response, indent=4, ensure_ascii=False) + "\n```"

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(f"{formatted_json}")
    logging.info(f"Results saved to {file_path}")

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)