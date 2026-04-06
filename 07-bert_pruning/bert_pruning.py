"""
演示
    BERT剪枝的实现过程，这里是全局非结构化剪枝。
    对所有 encoder 层注意力权重剪枝 30%，L1 范数。
非结构化剪枝：
    1.提高推理速度；
    2.不能降低模型参数数量，只是把部分参数置为0

需要掌握的API:
    prune.gloabl_unstructured()
"""

# 导包
import os

from torch.nn.utils import prune    # pytorch的剪枝模块，提供各种剪枝方法
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tqdm import tqdm   # 可视化训练过程
import torch    # pytorch框架
import torch.nn as nn   # 神经网络模块
import torch.optim as optim # 优化器模块，提供各种优化器，比如SGD,Adam,AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, BertConfig   # huggingface的transformers框架的具体模型方法
from config import Config   # 自定义的全局配置类
import time
from bert_train import *
# 计算 accuracy准确率 和 F1(精确率和召回率的调和平均)
from sklearn.metrics import accuracy_score, f1_score

import matplotlib.pyplot as plt # 绘图
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False            # 解决负号显示问题

# 0.全局配置
# 创建Config()实例
config = Config()
# 创建BERT模型对象，分词器对象，配置对象
bert_tokenizer = BertTokenizer.from_pretrained(config.bert_path)
bert_config = BertConfig.from_pretrained(config.bert_path)

# 1.定义函数，计算BERT模型的 Encoder层的 query权重的稀疏度，零值参数的占比
def get_sparsity(model):
    """
    计算BERT模型的 Encoder层的 query权重的稀疏度, 公式: 0值参数数量 / 总参数数量
    :param model: 模型对象，这里是BERT下游微调模型
    :return: 稀疏度，float32, 取值范围[0,1]
    """
    # 1.定义变量，记录 总参数数量，0值参数数量，BERT中Encoder层的层数
    total_params = 0
    zero_params = 0
    num_encoder_layers = len(model.bert.encoder.layer)  # 12
    # 2.遍历encoder层，计算query权重的稀疏度
    for i in range(num_encoder_layers):
        # 1.获取当前encoder层的query权重张量
        query_weight = model.bert.encoder.layer[i].attention.self.query.weight
        # 2.统计query权重的零值参数数量
        zero_params += (query_weight == 0).sum().item()
        # 3.统计query权重的参数数量
        total_params += query_weight.numel()
    # 3.返回稀疏度, 避免除以0
    return zero_params / total_params if total_params > 0 else 0

# 2.进行模型剪枝
def prune_model(model):
    # 1.定义进行全局非结构化剪枝的参数，所有encoder层的query权重参数，列表
    prune_params = [
        (model.bert.encoder.layer[i].attention.self.query, 'weight') for i in range(len(model.bert.encoder.layer))
    ]
    # 2.执行全局非结构化剪枝
    # 参数1：prune_params，需要剪枝的参数列表
    # 参数2：pruning_method，剪枝方法，这里使用全局非结构化剪枝，L1范数
    # 参数3：amount，剪枝的比例，这里是30%
    prune.global_unstructured(
        prune_params,
        pruning_method=prune.L1Unstructured,
        amount=0.3
    )
    # # 随机剪枝
    # prune.global_unstructured(
    #     prune_params,
    #     pruning_method=prune.RandomUnstructured,
    #     amount=0.3
    # )
    # 3.固化剪枝，固定剪枝后的稀疏权重参数，删除剪枝的临时结果
    for module, params in prune_params:
        prune.remove(module, params)
    # 4.保存剪枝后的模型参数
    torch.save(model.state_dict(), config.bert_pruning_path)
    # 5.返回剪枝后的模型
    return model

# 测试
if __name__ == '__main__':
    # 1.创建数据加载器对象
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    # 2.加载本地模型，剪枝前的模型
    model = MyBertClassifier().to(config.device)
    # weights_only=True, 表示：只加载权重数据，不加载任何可执行对象，更安全，更适合模型部署
    model.load_state_dict(torch.load(config.bert_model_save_path, weights_only=True))
    test_loss, test_acc, test_f1 = evaluate(model, test_dataloader, loss_fn=nn.CrossEntropyLoss())
    print(f"剪枝前模型测试结果: | "
          f"测试集 Loss: {test_loss:.4f} | "
          f"测试集 Acc: {test_acc:.4f} | "
          f"测试集 F1(macro): {test_f1:.4f}")
    # 剪枝前的稀疏度，一般是0，没有0权重
    print(f"剪枝前的稀疏度: {get_sparsity(model):.4f}")
    # 3.进行模型剪枝
    model = prune_model(model)
    # 4.测试剪枝后的模型
    test_loss, test_acc, test_f1 = evaluate(model, test_dataloader, loss_fn=nn.CrossEntropyLoss())
    print(f"剪枝后模型测试结果: | "
          f"测试集 Loss: {test_loss:.4f} | "
          f"测试集 Acc: {test_acc:.4f} | "
          f"测试集 F1(macro): {test_f1:.4f}")
    # 5.计算剪枝后稀疏度
    print(f"剪枝后的稀疏度: {get_sparsity(model):.4f}")
    ...