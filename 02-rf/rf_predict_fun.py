"""
演示
    随机森林模型的 模型预测

"""

# 导包
import jieba
from config import Config
import pickle
import time
# 取消警告显示
import warnings
warnings.filterwarnings("ignore")

# 1.加载配置文件
config = Config()

# 2.加载模型和向量化器
with open(config.rf_model_path, 'rb') as f:
    model = pickle.load(f)
with open(config.tfidf_model_path, 'rb') as f:
    tfidf = pickle.load(f)

# 3.模型预测函数
def predict_fun(data):
    # 1.jieba分词
    words = " ".join(jieba.lcut(data['text'])[:30])
    # 2.TF-IDF向量化
    features = tfidf.transform([words])
    # 3.预测
    y_pred = model.predict(features)[0]
    # 4.获取标签索引->标签名称的映射关系
    # 类别文件是文本文件，每行一个类别名称，所以用文本方式读取
    with open(config.class_path, 'r', encoding='utf-8') as f:
        # 按行读取，去掉空行，内存占用小
        class_list = [line.strip() for line in f if line.strip()]
        # 一次性读取整个文件，再拆分，内存占用大
        # class_list = f.read().split()
    id2class = {idx: cls for idx, cls in enumerate(class_list)}
    # 5.获取预测的类别名称
    y_pred_class = id2class[y_pred]
    # 6.给原始数据新增1列
    data['pred_class'] = y_pred_class
    return data

# 4.测试
if __name__ == '__main__':
    data = {"text": "《射雕》群侠战高三：指点考生应考秘籍(图)"}
    print(predict_fun(data))
    # 计算推理延迟
    start = time.time()
    for i in range(100):
        predict_fun(data)
    end = time.time()
    print(f"推理延迟：{(end - start)/100:.5f}s")
