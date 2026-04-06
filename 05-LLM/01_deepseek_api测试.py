"""
这里使用了deepseek api,
也可以去尝试阿里云百炼API/火山方舟API

"""

# 导包
# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI
# 0.加载环境变量，来获取API密钥
from dotenv import load_dotenv  # 需要安装dotenv, pip install dotenv
load_dotenv()

# 1.初始化API客户端，用于发送API请求
# 参数1：api_key, API密钥,用于身份验证，注册获取：https://platform.deepseek.com/api_keys
# 参数2：base_url, API请求的URL，默认为https://api.deepseek.com
client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com")

# 2.发送API请求，获取响应
# 参数1：model, 模型名称，可选值：deepseek-chat	deepseek-reasoner
# 参数2：messages, 聊天消息，格式为[{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": "Hello"}]
# 参数3: stream, 是否流式返回结果，默认为False
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "你是谁"},
    ],
    stream=False
)

print(response.choices[0].message.content)