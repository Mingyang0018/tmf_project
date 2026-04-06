"""
全局配置类，统一管理：
    数据路径
    类别信息
    模型路径
    训练超参数
    API配置

"""

# 导包
import os   # 文件操作
import torch

# 1.定义配置类，统一管理数据路径、类别信息、模型路径、训练超参数、API配置
class Config():
    # 1.初始化函数
    def __init__(self):
        # 1.项目数据根路径
        self.root_path = r"D:\tmf_project\02-code\tmf_project\01-data"
        # 2.数据路径
        self.train_path = os.path.join(self.root_path, "train.txt")
        self.test_path = os.path.join(self.root_path, "test.txt")
        self.dev_path = os.path.join(self.root_path, "dev.txt")
        self.stop_words_path = os.path.join(self.root_path, "stopwords.txt")
        self.class_path = os.path.join(self.root_path, "class.txt")
        # 3.类别索引-类别名称的映射字典
        self.id2class = self._get_class_dict()
        self.num_classes = len(self.id2class)
        # 4.BERT模型路径
        # 预训练BERT
        self.bert_path = os.path.join(self.root_path, "bert-base-chinese")
        # 预训练BERT下游微调的模型保存路径
        os.makedirs(os.path.join(self.root_path, "save_model"), exist_ok=True)
        self.bert_model_save_path = os.path.join(self.root_path, "save_model", "bert_model.pt")
        # 量化模型保存路径
        self.bert_quantization_path = os.path.join(self.root_path, "save_model", "bert_quantization.pt")
        # 学生模型的保存路径
        self.student_model_save_path = os.path.join(self.root_path, "save_model", "student_model.pt")
        # 剪枝模型保存路径
        self.bert_pruning_path = os.path.join(self.root_path, "save_model", "bert_pruning.pt")
        # 5.全局配置和超参数
        # 设备，优先级：CUDA > MPS > CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        # 超参数:训练前设置的参数，训练过程中不能学习
        self.epochs = 5 # 训练轮数
        self.batch_size = 64    # 批次大小
        self.max_length = 32  # 最大长度
        self.lr = 2e-5  # 学习率
        self.weight_decay = 1e-3    # 权重衰减系数
        # 6.API配置
        self.api_host = "127.0.0.1"
        self.api_port = 5000
    # 2.定义私有方法，读取类别信息，构建类别索引-类别名称的映射字典
    def _get_class_dict(self):
        with open(self.class_path, "r", encoding="utf-8") as f:
            return {id: class_name.strip() for id, class_name in enumerate(f)}

# 测试
if __name__ == "__main__":
    # 1.创建配置类实例
    config = Config()
    # 2.打印配置信息
    print(config)
    # 3.打印数据路径
    print(config.train_path)
    print(config.test_path)
    print(config.dev_path)
    # 4.打印类别索引-名称的映射字典
    print(config.id2class)
    # 5.打印模型保存路径
    print(config.bert_model_save_path)
    # 6.打印设备信息
    print(config.device)
    # 7.打印超参数
    print(config.epochs)
    ...