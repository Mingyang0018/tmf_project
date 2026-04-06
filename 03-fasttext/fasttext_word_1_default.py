"""
fasttext训练，默认参数，词级
"""

# 导包
import fasttext
from config import Config
import datetime
import os

# 1.加载项目配置
config = Config()

# 2.模型训练
model = fasttext.train_supervised(
    input=config.word_train_path,
    dim=10,
    minn=1,
    maxn=4,
)

# 3.模型保存
# 模型保存路径为config.ft_model_save_path中的pkl文件名称添加后缀word_1
model.save_model(config.ft_model_path.replace(".bin", f"_word_1_default.bin"))
print(f'保存模型为：{config.ft_model_path.replace(".bin", f"_word_1_default.bin")}')
# 4.模型评估
results = model.test(config.word_test_path)
print(f"评估结果(样本数, 精确率, 召回率)：{results}")
# 5.打印模型训练后关键信息
# 词向量
print(model.get_word_vector("武"))
# 类别标签
print(model.labels)
# 词向量维度
print(model.get_dimension())
# 词和词频
# print(model.get_words(include_freq=True))
# # 词-词频的列表
# print(list(zip(*model.get_words(include_freq=True))))
