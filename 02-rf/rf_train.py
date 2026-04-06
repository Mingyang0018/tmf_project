"""
演示
    训练随机森林模型和TF-IDF向量化器
随机森林训练工作流：
    1.加载训练集
    2.使用TF-IDF向量化器提取文本特征
    3.训练随机森林模型
    4.评估模型性能
    5.保存模型和向量化器
"""

# 导包
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
# 模型评估指标：准确率、精确率、召回率、F1-score、分类评估报告、混淆矩阵
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
from config import Config
# 集成学习模型：随机森林、AdaBoost、GBDT
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from tqdm import tqdm
# 0.pandas的基础设置
pd.set_option('display.expand_frame_repr', False)  # 避免宽表格换行
pd.set_option('display.max_columns', None)  # 确保所有列可见
config = Config()

# 1.加载训练集
# 读取前20000行
train_data = pd.read_csv(config.process_train_path)[:20000]
print(f"训练集大小：{len(train_data)}")
# print(train_data.head())

# 提取特征列words
words = train_data['words']
print(f"words: {words.head()}")

# 提取标签列label
labels = train_data['label']
print(f"labels: {labels.head()}")

# 2.使用TF-IDF向量化器提取文本特征
# 读取停用词文件
with open(config.stopwords_path, 'r', encoding='utf-8') as f:
    # 遍历行，去掉空行和空格，内存占用小
    stop_words = [word.strip() for word in f if word.strip()]
    # 一次性读取所有行，内存占用大
    # stop_words = f.read().split()

print(f"stop_words: {stop_words[:10]}")
# 初始化TF-IDF向量化器，指定停用词列表
tfidf = TfidfVectorizer(stop_words=stop_words)
# 训练TF-IDF向量化器,并转换文本为TF-IDF特征
features = tfidf.fit_transform(words)
print(f"features.shape: {features.shape}")
# 查看词表
print(f"vocabulary_:{len(tfidf.vocabulary_)}\n {tfidf.vocabulary_}")

# 3.训练随机森林模型
# 划分训练集和验证集
x_train, x_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
print(f"训练集大小：{x_train.shape}")
print(f"测试集大小：{x_test.shape}")
# 初始化随机森林分类器
model = RandomForestClassifier()
# 训练模型
model.fit(x_train, y_train)
# 模型评估
y_pred = model.predict(x_test)
# macro: 各个类别指标，平权平均，每个类别权重一样
# weighted: 各个类别指标，按照样本数加权平均，大类权重更大
# micro: 汇总所有TP/FP/FN,直接算指标
print(f"准确率：\n{accuracy_score(y_test, y_pred)}")
print(f"精确率(macro)：\n{precision_score(y_test, y_pred, average='macro')}")
print(f"召回率(macro)：\n{recall_score(y_test, y_pred, average='macro')}")
print(f"F1-score(macro)：\n{f1_score(y_test, y_pred, average='macro')}")
print(f"classification_report：\n{classification_report(y_test, y_pred)}")
print(f"confusion_matrix：\n{confusion_matrix(y_test, y_pred)}")

# 4.保存模型和向量化器
# 保存训练好的模型
with open(config.rf_model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"保存模型为：{config.rf_model_path}")
# 保存TF-IDF向量化器
with open(config.tfidf_model_path, 'wb') as f:
    pickle.dump(tfidf, f)
print(f"保存向量化器为：{config.tfidf_model_path}")