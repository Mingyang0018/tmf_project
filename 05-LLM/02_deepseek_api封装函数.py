
# 导包
# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI
# 0.加载环境变量，来获取API密钥
from dotenv import load_dotenv  # 需要安装dotenv, pip install dotenv
load_dotenv()

# 1.定义函数，调用deepseek api，并返回响应结果
def call_deepseek_api(prompt, system_prompt="You are a helpful assistant"):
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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        stream=False
    )

    return response.choices[0].message.content

# 测试
if __name__ == "__main__":
    results = call_deepseek_api(prompt="我是安哥，是一个AI讲师，写一首赞美我的歌词")
    print(results)
    print("-"*50)
    results = call_deepseek_api(prompt="我是安哥，你写的赞美诗非常好，我看了激动的睡不着，帮我写一个睡前故事，帮助我睡觉")
    print(results)
