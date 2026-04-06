"""
创建一个Flask应用，并启动应用

"""

# 导包
import requests
from config import Config

# 创建Config对象
config = Config()
# 定义接口地址
url = f"http://{config.api_host}:{config.api_port}/predict"

# 测试调用
try:
    # 1.测试通用API接口
    text = input("请输入新闻标题：")
    # 2.发送请求
    r = requests.post(url, json={"text": text})
    # 3.打印结果
    print(f"预测结果为: {r.json()}")
    ...
except Exception as e:
    print(f"出问题了：{e}")