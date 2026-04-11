'''Implements LLM clients and related utilities'''

import logging
import os
from typing import Any, Optional
import openai
import anthropic
import huggingface_hub
from google import genai
from google.genai import types
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
import asyncio

class LLMClient:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        pass

class OpenAILLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = openai.OpenAI(base_url="http://chatapi.littlewheat.com/v1",
                 api_key="sk-Km2JQlXikM89HqcCHlj3NKVIF5ATecghBvAHQWPjCoK0ftbs")
        # self.client = openai.OpenAI(base_url="https://api.zhizengzeng.com/v1",
        #          api_key="sk-zk26d41a8a253bb46d952ef13827e9ac0fe67bffbbd98106")
        self.async_client = openai.AsyncOpenAI(
            base_url="http://chatapi.littlewheat.com/v1",
            api_key="sk-Km2JQlXikM89HqcCHlj3NKVIF5ATecghBvAHQWPjCoK0ftbs"
        )
    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.client.chat.completions.create(model=self.model_name, messages=messages, max_tokens=4096, **kwargs)
                # print(response)
                finish_reason = response.choices[0].finish_reason
                #print(f"API 调用成功. Finish Reason: {finish_reason}") # 打印出停止原因
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None
    
    # --- 新增的完整异步方法 ---
    async def ainvoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        """异步调用 LLM API 的方法"""
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                # 使用 await 调用异步客户端的 create 方法
                response = await self.async_client.chat.completions.create(
                    model=self.model_name, messages=messages, **kwargs
                )
                
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty async response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking async LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            
            # 使用 await asyncio.sleep() 进行异步等待
            await asyncio.sleep(1)
            
        logging.error("Max async retries reached. Returning None.")
        return None


class AnthropicLLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = anthropic.Anthropic()

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.client.messages.create(model=self.model_name, messages=messages, **kwargs)
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None


'''class GeminiLLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = genai.Client(api_key="AIzaSyBQIEQ9QzTXMSfjpwPwkwpONQoAyRs20FA")

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        if system_prompt:
            response = self.client.models.generate_content(
                model=self.model_name, 
                config=types.GenerateContentConfig(system_instruction=system_prompt),
                contents=prompt)
        else:
            response = self.client.models.generate_content(
                model=self.model_name, 
                contents=prompt)
        return response.text
'''

class GeminiLLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = openai.OpenAI(base_url="https://www.chataiapi.com/v1",
                api_key="sk-6njorDW0JqHyaLR6O7Z4XDJDHzkBBMeLDrGTSomsRHgTdpa1")

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.client.chat.completions.create(model=self.model_name, messages=messages, **kwargs)
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None
    
class DeepseekLLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = openai.OpenAI(base_url="https://www.chataiapi.com/v1",
                api_key="sk-TRl3MYUibbgfWeG6yiwhrXAN9mj6MFbiJRcqm8g57HbAd46d")

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.client.chat.completions.create(model=self.model_name, messages=messages, **kwargs)
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None

class HuggingFaceLLMClient(LLMClient):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.client = huggingface_hub.InferenceClient()

    def invoke(self, prompt: str, system_prompt: str = None, **kwargs) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.client.chat.completions.create(model=self.model_name, messages=messages, **kwargs)
                if response and response.choices[0].message.content:
                    return response.choices[0].message.content
                else:
                    logging.warning(f"Empty response received. Retrying {attempt + 1}/{max_retries}...")
            except Exception as e:
                logging.error(f"Error invoking HuggingFace LLM: {e}. Retrying {attempt + 1}/{max_retries}...")
            time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None

class LocalLLMClient(LLMClient):
    def __init__(self, model_name: str, device: str = "cpu"):
        """
        初始化本地模型客户端。
        :param model_name: 模型名称或本地路径（例如 'gpt2' 或 './local_model'）。
        :param device: 设备类型（'cpu' 或 'cuda'）。
        """
        super().__init__(model_name)
        self.device = device
        logging.info(f"Loading model '{model_name}' on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        logging.info(f"Model '{model_name}' loaded successfully.")

    def invoke(self, prompt: str, max_length: int = 50, temperature: float = 0.7, **kwargs) -> str:
        """
        调用本地模型生成响应。
        :param prompt: 用户输入的提示文本。
        :param max_length: 生成文本的最大长度。
        :param temperature: 控制生成的随机性。
        :return: 模型生成的文本。
        """
        max_retries = 5
        for attempt in range(max_retries):
            try:
                logging.info(f"Generating response for prompt: {prompt}")
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                outputs = self.model.generate(
                    inputs["input_ids"],
                    max_length=max_length,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **kwargs
                )
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                logging.info("Response generated successfully.")
                return response
            except Exception as e:
                logging.error(f"Error invoking local model: {e}. Retrying {attempt + 1}/{max_retries}...")
                time.sleep(1)  # 等待 1 秒后重试
        logging.error("Max retries reached. Returning None.")
        return None