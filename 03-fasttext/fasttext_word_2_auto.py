"""
fasttext训练，默认参数，词级
"""

# 导包
import fasttext
from config import Config
import datetime
import os
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# 1.加载项目配置
config = Config()

# 获取当前时间，格式年月日
# current_time = datetime.datetime.now().strftime("%Y%m%d")

# 2.模型训练
model = fasttext.train_supervised(
    input=config.word_train_path,
    autotuneValidationFile=config.word_dev_path,
    # autotuneDuration=120,
    # thread=1,   # 线程数
    verbose=3,  # 日志详细程度，最详细
    seed = 40
)

# 3.模型保存
# 模型保存路径为config.ft_model_save_path中的pkl文件名称添加后缀word_1
model.save_model(config.ft_model_path.replace(".bin", "_word_2_auto.bin"))
print(f'保存模型为：{config.ft_model_path.replace(".bin", "_word_2_auto.bin")}')
# 4.模型评估
results = model.test(config.word_test_path)
print(f"评估结果(样本数, 精确率, 召回率)：{results}")
print(f"F1: {2*results[1]*results[2]/(results[1]+results[2])}")
# 5.打印模型训练后关键信息
# 词向量
print(model.get_word_vector("武"))
# 类别标签
print(model.labels)
# # 词和词频
# print(model.get_words(include_freq=True))
# # 词-词频的列表
# print(list(zip(*model.get_words(include_freq=True))))
