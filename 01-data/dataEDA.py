"""
EDA:
    探索性数据分析(Exploratory Data Analysis)，
    就是分析数据，来发现数据规律和异常，一般结合图形可视化方式
"""

# 导包
import pandas as pd # 处理结构化表格数据
from collections import Counter # 统计标签出现的次数

from config import Config   # 获取项目的配置信息
import matplotlib.pyplot as plt # 绘图
import seaborn as sns

# 1.初始化配置
# 1.1 创建Config实例
config = Config()
# 1.2 从配置中获取数据集路径
train_datapath = config.train_datapath
test_datapath = config.test_datapath
dev_datapath = config.dev_datapath

# 2.读取数据
train_data = pd.read_csv(train_datapath, sep='\t', names=['text', 'label'])
# 打印前5行
print(train_data.head())
# 打印形状
print(train_data.shape)
print("-"*40)

# 3.统计标签分布
# 统计每个标签出现的次数
label_counts = Counter(train_data['label'])
print(f"训练集标签分布: \n{label_counts}")

# 遍历统计标签出现次数
for label, count in label_counts.items():
    print(f"标签{label}出现次数: {count}")

# 4.统计文本长度
# 4.1 新增一列text_length, 保存文本长度
# 使用apply方法获取text_length
# train_data['text_length'] = train_data['text'].fillna('').apply(lambda x: len(str(x)))
# 使用向量化操作str.len()方法获取text_length
train_data['text_length'] = train_data['text'].fillna('').str.len()
# 4.2 打印提示信息
print(f"文本长度统计: \n{train_data['text_length'].describe()}")
# 4.3 显示文本内容和长度
print(f"文本内容和长度：\n{train_data[['text', 'text_length']].head()}")

# 5.绘制直方图
# 长度直方图
# sns.histplot(train_data['text_length'], bins=20, kde=True)
train_data['text_length'].hist(bins=20,grid=True)
plt.show()

# 标签直方图
# sns.countplot(x="label",data=train_data,hue="label",legend=False)
train_data['label'].hist()
plt.show()