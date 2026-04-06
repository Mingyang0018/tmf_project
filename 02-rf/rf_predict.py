"""
演示
    随机森林模型的 模型评估
"""

# 导包
import pandas as pd
import pickle
from config import Config
# 分类模型评估指标
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
# 取消警告显示
import warnings
warnings.filterwarnings("ignore")
# 设置pandas显示
pd.set_option('display.expand_frame_repr', False)  # 避免宽表格换行
pd.set_option('display.max_columns', None)  # 确保所有列可见

# 1.加载配置文件
config = Config()

# 2.加载模型和向量化器
with open(config.rf_model_path, 'rb') as f:
    model = pickle.load(f)
with open(config.tfidf_model_path, 'rb') as f:
    tfidf = pickle.load(f)
# 3.读取dev数据集，分隔符为,
dev_data = pd.read_csv(config.process_dev_path, sep=',')
words = dev_data['words']

# 4.对dev数据集进行向量化
features = tfidf.transform(words)
print(f"features.shape: {features.shape}")

# 5.模型预测
y_pred = model.predict(features)

# 6.模型评估
y_true = dev_data['label']
# 准确率: 预测正确的样本数 / 总样本数
print(f"准确率：{accuracy_score(y_true, y_pred)}")
# 多分类平均方式：
# macro: 各个类别指标，平权平均，每个类别权重一样
# weighted: 各个类别指标，按照样本数加权平均，大类权重更大
# micro: 汇总所有TP/FP/FN,直接算指标
# 精确率：TP / (TP + FP)
# Recall = TP /（TP + FN）
print(f"精确率(macro)：{precision_score(y_true, y_pred, average='macro')}")
print(f"精确率(micro)：{precision_score(y_true, y_pred, average='micro')}")
print(f"精确率(weighted)：{precision_score(y_true, y_pred, average='weighted')}")
# 召回率：TP / (TP + FN)
print(f"召回率(macro)：{recall_score(y_true, y_pred, average='macro')}")
print(f"召回率(micro)：{recall_score(y_true, y_pred, average='micro')}")
print(f"召回率(weighted)：{recall_score(y_true, y_pred, average='weighted')}")
# F1-score: 2 * (精确率 * 召回率) / (精确率 + 召回率)
print(f"F1-score(macro)：{f1_score(y_true, y_pred, average='macro')}")
print(f"F1-score(micro)：{f1_score(y_true, y_pred, average='micro')}")
print(f"F1-score(weighted)：{f1_score(y_true, y_pred, average='weighted')}")
print(f"classification_report：{classification_report(y_true, y_pred)}")
