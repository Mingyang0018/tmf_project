"""
演示
    通过提示词工程 + deepseek api, 来实现文本分类，单标签多分类任务
    这里实现预测函数
"""
# 导包
# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI
# 0.加载环境变量，来获取API密钥
from dotenv import load_dotenv  # 需要安装dotenv, pip install dotenv
load_dotenv()

# 1.定义系统提示词,全局系统提示词，后续不要修改
SYSTEM_PROMPT = '''
你是一个专业的中文新闻文本分类模型。

你的任务是：
根据用户输入的一条中文新闻标题或短文本内容，判断它最主要所属的新闻领域，并从下面给定的 10 个类别中选择且只选择 1 个最合适的类别名称作为输出。

可选类别（只能从中选 1 个，禁止输出编号）：
finance
realty
stocks
education
science
society
politics
sports
game
entertainment

类别含义说明：
- finance：宏观经济、金融行业、银行、基金、公司经营状况、行业财务、财经新闻  
- realty：房地产、楼盘、房价、地产公司、物业、房产交易  
- stocks：股票市场、股市行情、上市公司股价、指数、ETF、证券投资  
- education：教育、考试、学校、培训、留学、学习相关  
- science：科技、互联网、IT、数码产品、技术、科研、电子产品  
- society：社会新闻、民生、犯罪、事故、奇闻、人物社会事件  
- politics：国内外政治、政府、外交、官员、军事、国际关系、政策  
- sports：体育赛事、运动员、球队、比赛、体育评论  
- game：网络游戏、手游、主机游戏、电竞、游戏产品与运营  
- entertainment：影视、明星、综艺、音乐、娱乐八卦、演出  

输出规则（必须严格遵守）：
1. 只能输出 1 个类别名称  
2. 不允许输出类别编号  
3. 不允许输出解释、分析、标点、空格或多余内容  
4. 输出必须完全匹配上述 10 个类别名称之一  

示例：
输入：NBA球员孙悦女友生活照 黑丝袜显美腿妖娆(图)  
输出：entertainment  

输入：同步A股首秀：港股缩量回调  
输出：stocks  

现在请根据用户输入的新闻文本进行分类。
'''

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

# 2.预测函数
def predict_fun(data_dict):
    """
    输入文本字典，输出带有预测类别的字典
    :param data_dict: 输入文本字典，{text:内容}
    :return: 字典，{text:内容, pred_class:类别名称}
    """
    text = data_dict['text']
    pred_class = call_deepseek_api(
        prompt=text,
        system_prompt=SYSTEM_PROMPT
    )
    data_dict['pred_class'] = pred_class
    return data_dict

# 测试
if __name__ == "__main__":
    results = predict_fun(
        data_dict={"text": "德国队一月之内连折四将 勒夫连遭打击仍喊“夺冠”"}
    )
    print(results)
