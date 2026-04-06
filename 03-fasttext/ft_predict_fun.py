"""
演示
    模型预测

"""
# 导包
import fasttext
import time
import jieba
from config import Config
import pickle

# 取消警告显示
# import warnings
# warnings.filterwarnings("ignore")

# 1.加载配置文件
conf = Config()

# 2.加载fasttext模型
model = fasttext.load_model(conf.ft_model_path.replace(".bin", f"_word_2_auto.bin"))
# 3.模型预测函数
def predict_fun(data):
    # 1.jieba分词
    words = " ".join(jieba.lcut(data['text'])[:30])
    # 2.模型预测
    y_pred = model.predict(words)   # (标签, 概率)
    # 3.获取预测类别
    y_pred_class = y_pred[0][0].split("__")[-1]
    # y_pred_class = y_pred[0][0][9:]
    data['pred_class'] = y_pred_class
    return data

# 4.测试
if __name__ == '__main__':
    data = {"text": "《射雕》群侠战高三：指点考生应考秘籍(图)"}
    result = predict_fun(data)
    # {'text': '《射雕》群侠战高三：指点考生应考秘籍(图)', 'pred_class': 'education'}
    print(result)
    # 计算推理延迟
    start = time.time()
    for i in range(100):
        predict_fun(data)
    end = time.time()
    print(f"推理延迟：{(end - start) / 100:.5f}s")
