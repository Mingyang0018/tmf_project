"""
进行数据预处理,将原始文本 转为 fasttext需要的输入格式

"""
# 导包
import jieba
from config import Config

# 1.实例化配置类
config = Config()

# 2.定义函数，将原始文本 转为 fasttext需要的输入格式
def process_data(data_path, save_path, is_char=True):
    """
    数据处理函数
    :param data_path: 原始数据文件路径
    :param save_path: 处理后数据文件路径
    :param is_char: 是否进行字符级分词，默认为True，如果为False则进行jieba分词
    :return: 无
    """
    # 1.打开原始数据文件
    with open(data_path, 'r', encoding='utf-8') as f:
        with open(save_path, 'w', encoding='utf-8') as fw:
            # 2.循环读取每一行
            for line in f:
                # 3.去除首尾空格
                line = line.strip()
                if not line:
                    continue
                # 4.分割文本和标签
                text, label = line.split('\t')
                # 5.把标签转为整型
                label = int(label)
                # 6.将标签映射为对应的类别字符串
                label_str = config.id2class[label]
                # 7.根据is_char参数，对文本进行分词或者字符级别分词
                if is_char:
                    # 1.字符级分割，例如 从前有座山 -> 从 前 有 座 山
                    text_split = ' '.join(list(text))
                else:
                    # 2.词级分割，例如 从前有座山 -> 从前 有座山
                    text_split = ' '.join(jieba.lcut(text))
                # 8.构建fasttext要求的输入格式，__label__ + 类别名称 + 空格 + 文本
                ft_line = f"__label__{label_str} {text_split}\n"
                # 9.将构建好的输入文本写入文件
                fw.write(ft_line)

# 测试
if __name__ == '__main__':
    # 处理训练集
    process_data(config.train_path, config.char_train_path, is_char=True)
    process_data(config.train_path, config.word_train_path, is_char=False)
    # 处理验证集
    process_data(config.dev_path, config.char_dev_path, is_char=True)
    process_data(config.dev_path, config.word_dev_path, is_char=False)
    # 处理测试集
    process_data(config.test_path, config.char_test_path, is_char=True)
    process_data(config.test_path, config.word_test_path, is_char=False)
