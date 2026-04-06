"""
演示
    学生模型的训练过程，采用软标签蒸馏的模型压缩方式进行训练

NLP中神经网络训练的工作流：
    1.构建词表
        由bert_tokenizer自带的
    2.准备数据集
        拆分为训练集、验证集、测试集
        张量 -> 数据集对象 -> 数据加载器
    3.搭建神经网络模型
        自定义BERT
        pooler_output句子表示
        线性分类头nn.Linear
    4.模型训练
        1.前向传播
        2.计算损失
        3.梯度清零
        4.反向传播
        5.更新参数
    5.模型测试

"""

# 导包
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tqdm import tqdm   # 可视化训练过程
import torch    # pytorch框架
import torch.nn as nn   # 神经网络模块
import torch.nn.functional as F # 函数模块
import torch.optim as optim # 优化器模块，提供各种优化器，比如SGD,Adam,AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, BertConfig   # huggingface的transformers框架的具体模型方法
from config import Config   # 自定义的全局配置类
import time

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
# 全局常数
T = 4.0
ALPHA = 0.7

# 1.构建词表
# 由bert_tokenizer自带的
# print(bert_tokenizer.vocab)
# print(len(bert_tokenizer.vocab))
# print(bert_tokenizer.tokenize("从前有一份真挚的爱情放在我的面前"))
# print(bert_tokenizer.convert_tokens_to_ids(bert_tokenizer.tokenize("从前有一份真挚的爱情放在我的面前")))

# 2.准备数据集
# 2.1 定义函数，加载数据，返回 文本-标签索引 的元组列表
def load_raw_data(file_path):
    """
    加载数据文件，返回 文本-标签索引的元组列表
    :param file_path:原始文件路径
    :return: 元组列表，[(状元心经：考前一周重点是回顾和整理,3),(美股评论：SUN的苦涩曙光,2),...]
    """
    # 1.初始化结果列表
    results = []
    # 2.加载源文件，并处理
    with open(file_path, 'r', encoding='utf-8') as f:
        # 1.遍历行，获取每行
        for line in f:
            # 2.去除首尾空白
            line = line.strip()
            # 3.跳过空行, None, ""
            if not line:
                continue
            # 4.分割文本和标签，\t
            text, label = line.split('\t')
            # 5.添加结果到结果列表中
            results.append((text, int(label)))
    # 3.返回结果
    return results

# 2.2 自定义数据集类，构造输入输出
class MyDataset(Dataset):
    # 1.初始化方法
    def __init__(self, data_list):
        # 1.初始化父类成员
        super().__init__()
        # 2.初始化数据列表
        self.data_list = data_list
    # 2.len方法，返回数据集大小
    def __len__(self):
        return len(self.data_list)
    # 3.getitem方法，返回指定索引的样本，输入-输出
    def __getitem__(self, index):
        text, label = self.data_list[index]
        return text, label

# 2.3 定义整理函数，批量处理数据
def collate_fn(batch):
    """
    对一个batch的样本进行BERT分词器编码：
    文本 -> 分词 -> padding -> tensor: input_ids, attention_mask, token_type_ids(句子id，这里不需要)
    :param batch: 一个批次的样本, 长度batch_size, [(text,label),(text,label),...]
    :return: 元组, (input_ids, attention_mask, labels)
            input_ids: (batch_size, max_length), token的id
            attention_mask: (batch_size, max_length)，注意力掩码
            labels: (batch_size,),标签
    """
    # 1.获取文本和标签的元组
    texts, labels = zip(*batch)
    # 2.BERT分词器编码
    output = bert_tokenizer(
        list(texts),    # 输入文本列表
        padding=True,   # 填充, 按照batch内最大长度进行填充
        truncation=True,  # 截断，阶段超出最大长度max_length的文本
        max_length=config.max_length,  # 最大长度
        return_tensors='pt',  # 返回张量
    )
    # 3.获取张量
    input_ids = output['input_ids']
    attention_mask = output['attention_mask']
    # print(input_ids.shape)
    # print(attention_mask.shape)
    labels = torch.tensor(labels,dtype=torch.long)
    # 4.返回
    return input_ids, attention_mask, labels

# 2.4 构建数据加载器
def build_dataloader():
    # 张量 -> 数据集对象 -> 数据加载器
    # 1.加载源数据
    train_data = load_raw_data(config.train_path)
    dev_data = load_raw_data(config.dev_path)
    test_data = load_raw_data(config.test_path)
    # 2.构建数据集对象
    train_dataset = MyDataset(train_data)
    dev_dataset = MyDataset(dev_data)
    test_dataset = MyDataset(test_data)
    # 3.构建数据加载器对象
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn   # 批量处理数据
    )
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    # 4.返回结果
    return train_dataloader, dev_dataloader, test_dataloader

# 3.搭建神经网络模型
# 3.1 教师模型，基于预训练的BERT模型实现下游分类模型
class MyBertClassifier(nn.Module):
    # 1.初始化方法，定义网络层
    def __init__(self):
        super().__init__()
        # 1.初始化预训练BERT
        self.bert = BertModel.from_pretrained(config.bert_path)
        # 2.初始化线性分类头，输入维度hidden_size, 输出维度num_classes
        self.linear1 = nn.Linear(bert_config.hidden_size, config.num_classes)
        # 3.可选：冻结bert层参数，在训练开始时冻结，训练中期解冻
        # for param in self.bert.parameters():
        #     param.requires_grad = False

    # 2.forward方法，实现前向传播
    def forward(self, input_ids, attention_mask):
        """
        根据传入的input_ids, attention_mask，前向传播返回预测logits
        :param input_ids: 输入文本分词之后的token id,(batch_size, max_length)
        :param attention_mask: 输入文本的注意力掩码，填充掩码，(batch_size, max_length)
        :return: logits预测分数(batch_size, num_classes)
        """
        # 1.把输入input_ids和attention_mask传入BERT模型，获取输出
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # 2.获取pooler_output，句子级表示
        pooler_output = output.pooler_output    # (batch_size, hidden_size)
        # 3.传入线性分类头，获取预测分数logits
        logits = self.linear1(pooler_output)    # (batch_size, num_classes)
        return logits
# 3.2 学生模型，基于自定义的BERT模型实现下游分类模型
class MyStudentClassifier(nn.Module):
    # 1.初始化方法，定义网络层
    def __init__(self):
        super().__init__()
        # 1.初始化自定义的BERT模型，不使用预训练BERT
        config_student = BertConfig(
            vocab_size=bert_config.vocab_size,  # 词表大小，使用预训练BERT的词表
            hidden_size=256,    # 隐藏层维度
            num_hidden_layers=2,    # 隐藏层数量
            num_attention_heads=4,    # 注意力头数量
            intermediate_size=512,    # 中间层维度
            max_position_embeddings=config.max_length,    # 最大长度，保持一致
            num_labels=config.num_classes,    # 类别数量，保持一致
        )
        self.bert = BertModel(config_student)
        # 2.初始化线性层
        self.linear1 = nn.Linear(config_student.hidden_size, config.num_classes)

    # 2.forward方法，实现前向传播
    def forward(self, input_ids, attention_mask):
        """
        根据传入的input_ids, attention_mask，前向传播返回预测logits
        :param input_ids: 输入文本分词之后的token id,(batch_size, max_length)
        :param attention_mask: 输入文本的注意力掩码，填充掩码，(batch_size, max_length)
        :return: logits预测分数(batch_size, num_classes)
        """
        # 1.把输入input_ids和attention_mask传入BERT模型，获取输出
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # 2.获取pooler_output，句子级表示
        pooler_output = output.pooler_output    # (batch_size, hidden_size)
        # 3.传入线性分类头，获取预测分数logits
        logits = self.linear1(pooler_output)    # (batch_size, num_classes)
        return logits

# 4.模型训练
# 4.1 训练一个轮次
def train_one_epoch(
    student_model, teacher_model, train_dataloader, ce_loss_fn, kl_loss_fn, optimizer, scheduler):
    # 1.设置学生模型为训练模式，教师模型已经为评估模式
    student_model.train()   # 告诉模型现在是训练模式，要开启dropout等特殊网络层
    # 2.初始化 总损失，总样本数，预测结果列表，真实标签列表
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    # 3.遍历数据加载器
    for batch in tqdm(train_dataloader, desc="Training"):
        # 0.迁移数据到设备
        input_ids, attention_mask, labels = [x.to(config.device) for x in batch]
        # 1.前向传播
        # 1.1 教师模型预测
        with torch.no_grad():
            teacher_logits = teacher_model(input_ids, attention_mask)   # (batch_size, num_classes)
        # 1.2 学生模型预测
        student_logits = student_model(input_ids, attention_mask)   # (batch_size, num_classes)

        # 2.计算损失
        # 2.1 计算CE损失
        ce_loss = ce_loss_fn(student_logits, labels)
        # 2.2 计算KL损失
        kl_loss = kl_loss_fn(F.log_softmax(student_logits/T, dim=-1), F.softmax(teacher_logits, dim=-1))
        # 2.3 总损失
        loss = (1-ALPHA)*ce_loss + ALPHA*(T**2)*kl_loss
        # 3.梯度清零
        optimizer.zero_grad()
        # 4.反向传播
        loss.backward()
        # 5.更新参数
        optimizer.step()
        scheduler.step()
        # 6.记录结果
        total_loss += loss.item()*labels.shape[0]
        total_samples += labels.shape[0]
        y_pred_class = student_logits.argmax(dim=-1).cpu().tolist()    # (batch_size,)
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.cpu().tolist())
    # 4.计算训练过程指标，平均损失、准确率、F1(macro)分数
    avg_loss = total_loss / total_samples
    avg_acc = accuracy_score(total_labels, total_preds)
    # macro宏平均：统计所有类别的F1分数，然后求平均，类别平等，不考虑类别样本不均衡，也就小类别和大类别的权重一样；
    # micro微平均：统计所有样本的预测结果，然后求指标，样本平均，考虑类别样本不均衡，大类别的权重大；
    avg_f1 = f1_score(total_labels, total_preds, average='macro')
    # 5.返回计算结果
    return avg_loss, avg_acc, avg_f1

# 4.2 模型评估
@torch.no_grad()    # 关闭梯度计算，节省20%的显存
def evaluate_train(student_model, teacher_model, dev_dataloader, ce_loss_fn, kl_loss_fn):
    # 1.设置学生模型为评估模式，教师模型已经为评估模式
    student_model.eval()   # 告诉模型现在是评估模式，要关闭dropout等特殊网络层
    # 2.初始化 总损失，总样本数，预测结果列表，真实标签列表
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    # 3.遍历数据加载器
    for batch in tqdm(dev_dataloader, desc="Evaluating"):
        # 0.迁移数据到设备
        input_ids, attention_mask, labels = [x.to(config.device) for x in batch]
        # 1.前向传播
        # 1.1 教师模型预测
        teacher_logits = teacher_model(input_ids, attention_mask)   # (batch_size, num_classes)
        # 1.2 学生模型预测
        student_logits = student_model(input_ids, attention_mask)   # (batch_size, num_classes)
        # 2.计算损失
        # 2.1 计算CE损失
        ce_loss = ce_loss_fn(student_logits, labels)
        # 2.2 计算KL损失
        kl_loss = kl_loss_fn(F.log_softmax(student_logits/T, dim=-1), F.softmax(teacher_logits, dim=-1))
        # 2.3 总损失
        loss = (1-ALPHA)*ce_loss + ALPHA*(T**2)*kl_loss
        # # 3.梯度清零
        # optimizer.zero_grad()
        # # 4.反向传播
        # loss.backward()
        # # 5.更新参数
        # optimizer.step()
        # 6.记录结果
        total_loss += loss.item()*labels.shape[0]
        total_samples += labels.shape[0]
        y_pred_class = student_logits.argmax(dim=-1).cpu().tolist()    # (batch_size,)
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.cpu().tolist())
    # 4.计算 过程指标，平均损失、准确率、F1(macro)分数
    avg_loss = total_loss / total_samples
    avg_acc = accuracy_score(total_labels, total_preds)
    # macro宏平均：统计所有类别的F1分数，然后求平均，类别平等，不考虑类别样本不均衡，也就小类别和大类别的权重一样；
    # micro微平均：统计所有样本的预测结果，然后求指标，样本平均，考虑类别样本不均衡，大类别的权重大；
    avg_f1 = f1_score(total_labels, total_preds, average='macro')
    # 5.返回计算结果
    return avg_loss, avg_acc, avg_f1

# 4.3 训练主函数
def train_student():
    # 1.创建数据加载器
    train_dataloader, dev_dataloader, _ = build_dataloader()
    # 2.创建神经网络对象
    # 2.1 创建教师模型
    teacher_model = MyBertClassifier().to(config.device)
    teacher_model.load_state_dict(torch.load(
        config.bert_model_save_path,
        weights_only=True,
    ))
    teacher_model.eval()
    # 2.2 创建学生模型
    student_model = MyStudentClassifier().to(config.device)
    # 3.定义损失函数和优化器
    ce_loss_fn = nn.CrossEntropyLoss()
    kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
    optimizer = optim.AdamW(
        student_model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay
    )
    # 添加周期重启的余弦退火学习率调度策略，带有热身
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=2*len(train_dataloader),
        T_mult=1,
        eta_min=0
    )
    # 4.初始化训练过程指标
    # 初始化最优f1分数，用于选择最优模型
    best_f1 = 0.0
    # 记录训练过程指标，用于绘图
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': []
    }
    # 5.开始训练，遍历轮数
    for epoch in range(config.epochs):
        # 1.训练一个轮次
        train_loss, train_acc, train_f1 = train_one_epoch(
            student_model,
            teacher_model,
            train_dataloader,
            ce_loss_fn,
            kl_loss_fn,
            optimizer,
            scheduler,
        )
        # 2.评估当前模型
        val_loss, val_acc, val_f1 = evaluate_train(
            student_model,
            teacher_model,
            dev_dataloader,
            ce_loss_fn,
            kl_loss_fn,
        )
        # 3.打印训练过程指标
        print(f"Epoch: {epoch+1}/{config.epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.4f} | "
              f"Train F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"Val F1: {val_f1:.4f}")
        # 4.记录训练过程指标
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        # 5.根据f1分数来保存最优模型
        if val_f1 > best_f1:
            # 1.更新最优f1分数
            best_f1 = val_f1
            # 2.保存最优学生模型参数
            torch.save(student_model.state_dict(), config.student_model_save_path)
            print(f"保存最优模型为: {config.student_model_save_path}")

    # 6.返回训练结果，用于可视化
    return history

# 4.4 绘制训练曲线
def plot_history(history):
    # 1.设置x轴刻度，epoch轮次
    epochs = range(1, len(history['train_loss'])+1)
    # 2.设置画布大小
    plt.figure(figsize=(15, 5))
    # 3.绘制loss曲线
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_loss'], label='train_loss')
    plt.plot(epochs, history['val_loss'], label='val_loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    # 4.绘制acc曲线
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history['train_acc'], label='train_acc')
    plt.plot(epochs, history['val_acc'], label='val_acc')
    plt.title('Acc Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Acc')
    plt.grid(True)
    plt.legend()
    # 5.绘制f1曲线
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history['train_f1'], label='train_f1')
    plt.plot(epochs, history['val_f1'], label='val_f1')
    plt.title('F1 Curve')
    plt.xlabel('Epoch')
    plt.ylabel('F1')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

# 5. 模型测试
@torch.no_grad()    # 关闭梯度计算，节省20%的显存
def evaluate_test(model, dev_dataloader, loss_fn):
    # 1.设置评估模式
    model.eval()   # 告诉模型现在是评估模式，要关闭dropout等特殊网络层
    # 2.初始化 总损失，总样本数，预测结果列表，真实标签列表
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    # 3.遍历数据加载器
    for batch in tqdm(dev_dataloader, desc="Evaluating"):
        # 0.迁移数据到设备
        input_ids, attention_mask, labels = [x.to(config.device) for x in batch]
        # 1.前向传播
        student_logits = model(input_ids, attention_mask)   # (batch_size, num_classes)
        # 2.计算损失
        loss = loss_fn(student_logits, labels)
        # # 3.梯度清零
        # optimizer.zero_grad()
        # # 4.反向传播
        # loss.backward()
        # # 5.更新参数
        # optimizer.step()
        # 6.记录结果
        total_loss += loss.item()*labels.shape[0]
        total_samples += labels.shape[0]
        y_pred_class = student_logits.argmax(dim=-1).cpu().tolist()    # (batch_size,)
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.cpu().tolist())
    # 4.计算 过程指标，平均损失、准确率、F1(macro)分数
    avg_loss = total_loss / total_samples
    avg_acc = accuracy_score(total_labels, total_preds)
    # macro宏平均：统计所有类别的F1分数，然后求平均，类别平等，不考虑类别样本不均衡，也就小类别和大类别的权重一样；
    # micro微平均：统计所有样本的预测结果，然后求指标，样本平均，考虑类别样本不均衡，大类别的权重大；
    avg_f1 = f1_score(total_labels, total_preds, average='macro')
    # 5.返回计算结果
    return avg_loss, avg_acc, avg_f1

# 测试
if __name__ == '__main__':
    # # 1.加载数据文件
    # train_data = load_raw_data(config.train_path)
    # dev_data = load_raw_data(config.dev_path)
    # test_data = load_raw_data(config.test_path)
    # print(train_data[:5])
    # print(len(train_data))
    # print(len(dev_data))
    # print(len(test_data))
    # # 2.创建数据集对象
    # train_dataset = MyDataset(train_data)
    # dev_dataset = MyDataset(dev_data)
    # test_dataset = MyDataset(test_data)
    # # 3.测试collate_fn
    # collate_fn(train_dataset[:2])
    # 4.创建数据加载器对象
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    # print(len(train_dataloader))    # 180000/64 = 2813
    # print(len(dev_dataloader))
    # print(len(test_dataloader))
    # for batch in train_dataloader:
    #     # print(batch)
    #     input_ids, attention_mask, labels = batch
    #     print(input_ids.shape)  # (batch_size, max_length)
    #     print(attention_mask.shape)
    #     print(labels.shape)
    #     break
    # 5.模型训练
    history = train_student()
    # 6.可视化训练过程
    plot_history(history)
    # 7.模型测试
    # 7.1 加载教师模型
    teacher_model = MyBertClassifier().to(config.device)
    # weights_only=True, 表示：只加载权重数据，不加载任何可执行对象，更安全，更适合模型部署
    teacher_model.load_state_dict(torch.load(
        config.bert_model_save_path,
        weights_only=True
    ))
    test_loss, test_acc, test_f1 = evaluate_test(
        teacher_model, test_dataloader, loss_fn=nn.CrossEntropyLoss()
    )
    print(f"教师模型测试结果: | "
          f"测试集 Loss: {test_loss:.4f} | "
          f"测试集 Acc: {test_acc:.4f} | "
          f"测试集 F1(macro): {test_f1:.4f}")
    # 7.2 加载学生模型
    student_model = MyStudentClassifier().to(config.device)
    # weights_only=True, 表示：只加载权重数据，不加载任何可执行对象，更安全，更适合模型部署
    student_model.load_state_dict(torch.load(
        config.student_model_save_path,
        weights_only=True
    ))
    test_loss, test_acc, test_f1 = evaluate_test(
        student_model, test_dataloader, loss_fn=nn.CrossEntropyLoss()
    )
    print(f"学生模型测试结果: | "
          f"测试集 Loss: {test_loss:.4f} | "
          f"测试集 Acc: {test_acc:.4f} | "
          f"测试集 F1(macro): {test_f1:.4f}")
    ...