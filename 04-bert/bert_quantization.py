"""
演示
    bert模型的 动态量化DQ
需要掌握的API:
    torch.quantization.quantize_dynamic()
注意：
    新建一个虚拟环境nlp_cpu
    安装cpu版本的pytorch, pip3 install torch torchvision
    其余包自己搞定
"""

# 导包
import torch
from torch import nn

from config import Config
from bert_train import MyBertClassifier, evaluate, build_dataloader

# 0.查看量化引擎
# 常见的量化引擎 onednn(AMD/intel), fbgemm(intel), qnnpack(apple)
print(torch.backends.quantized.supported_engines)
# torch.backends.quantized.engine = 'onednn'
# 1.创建Config对象
config = Config()
# 2.构建数据加载器
train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
# 3.加载模型
model = MyBertClassifier()
model.load_state_dict(torch.load(
    config.bert_model_save_path,
    weights_only=True,
    map_location=torch.device('cpu')
))
# print(f"量化前模型：{model}")
# 4.评估量化前模型
avg_loss, avg_acc, avg_f1 = evaluate(
    model, test_dataloader, loss_fn=nn.CrossEntropyLoss()
)
print(f"量化前f1分数：{avg_f1}")
# 5.进行动态量化
# 设为评估模式
model.eval()
# 参数1：模型
# 参数2：需要动态量化的层，这里是全连接层
# 参数3：要量化后的数据类型
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)
# print(f"量化后模型：{quantized_model}")
# 6.评估量化后模型
avg_loss, avg_acc, avg_f1 = evaluate(
    quantized_model, test_dataloader, loss_fn=nn.CrossEntropyLoss()
)
print(f"量化后f1分数：{avg_f1}")
# 7.保存量化后模型参数
torch.save(quantized_model.state_dict(), config.bert_quantization_path)
print(f"保存量化模型到：{config.bert_quantization_path}")