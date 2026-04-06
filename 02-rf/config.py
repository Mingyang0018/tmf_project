"""
配置文件，统一管理全局配置信息，包括数据路径、类别信息等。方便项目管理和维护
"""

import os
# 不显示警告信息
import warnings
warnings.filterwarnings("ignore")
# 1.定义配置类，集中管理项目中所有数据文件的路径
class Config():
    # 1.初始化函数
    def __init__(self):
        # 0.初始化根路径
        self.root_path = r'D:\tmf_project_shenzhen_AI_4\07_live_code\01-data'
        # 1.初始化数据集路径
        self.train_datapath = os.path.join(self.root_path, "train.txt")
        self.dev_datapath = os.path.join(self.root_path, "dev.txt")
        self.test_datapath = os.path.join(self.root_path, "test.txt")
        self.stop_words_path = os.path.join(self.root_path, "stopwords.txt")
        # 2.初始化类别文件路径
        self.class_datapath = os.path.join(self.root_path, "class.txt")
        # 3.初始化处理后的数据集路径
        self.process_train_path = os.path.join(self.root_path, "process_train_data.csv")
        self.process_dev_path = os.path.join(self.root_path, "process_dev_data.csv")
        self.process_test_path = os.path.join(self.root_path, "process_test_data.csv")
        # 4.模型的保存路径
        os.makedirs(os.path.join(self.root_path, "save_model"), exist_ok=True)
        self.rf_model_save_path = os.path.join(self.root_path, "save_model", "rf_model.pkl")
        self.tfidf_model_save_path = os.path.join(self.root_path, "save_model", "tfidf_model.pkl")
        # 5.模型预测结果保存路径
        os.makedirs(os.path.join(self.root_path, "result"), exist_ok=True)
        self.model_predict_result = os.path.join(self.root_path, "result", "predict_result.txt")
        # 6.API配置
        self.api_host = "127.0.0.1"
        self.api_port = 5000

# 2.测试
if __name__ == '__main__':
    config = Config()
    print(config.train_datapath)
    print(config.dev_datapath)
    print(config.test_datapath)
    print(config.rf_model_save_path)
    print(config.api_port)