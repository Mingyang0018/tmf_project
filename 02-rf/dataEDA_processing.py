"""
数据预处理，进行jieba分词
"""

# 导包
import pandas as pd # 处理结构化表格数据
from config import Config   # 获取项目的配置信息
import jieba
import matplotlib.pyplot as plt
import seaborn as sns
# 1.初始化配置文件
config = Config()

# 2.定义函数，处理数据
def process_data(filepath, process_path):
    # 1.读取数据
    df = pd.read_csv(filepath, sep='\t', names=['text', 'label'])
    print(df.head())

    # 2.进行分词，显示前30个词
    def cut_words(sentence):
        return ' '.join(jieba.lcut(sentence)[:30])
    # 3.进行分词，获取句子长度(token数量)
    def get_seq_len(sentence):
        return len(jieba.lcut(sentence))

    # 4.对每行分词，并添加words列
    df['words'] = df['text'].apply(cut_words)
    # 5.计算句子长度seq_len，并可视化长度分布
    df["seq_len"] = df['text'].apply(get_seq_len)
    df["seq_len"].hist()
    plt.show()
    print(df["seq_len"].max())
    print(df.head())
    # 4.保存处理后数据
    df.to_csv(process_path, index=False)
    print(f"保存处理后的数据为：{process_path}")

# 3.处理数据集
process_data(config.train_datapath, config.process_train_path)
process_data(config.dev_datapath, config.process_dev_path)
process_data(config.test_datapath, config.process_test_path)