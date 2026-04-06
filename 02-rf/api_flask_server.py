"""
通过Flask组件，构建 路由 + 预测函数 的应用
"""

# 导包
from flask import Flask, request, jsonify
from rf_predict_fun import predict_fun
from config import Config

# 1.创建App应用
app = Flask(__name__)
config = Config()
# 2.创建预测接口(路由 + 预测函数)
# HTTP请求方法：GET（获取资源）, POST（提交数据）, PUT（更新资源）, DELETE（删除资源）
@app.route('/predict', methods=['POST'])
def predict():
    # 获取用户请求中的数据
    data = request.get_json()
    print(f"data: {data}, {type(data)}")
    # 调用预测函数
    result = predict_fun(data)
    # 返回预测结果，jsonify将Python对象转换为JSON格式
    return jsonify(result)

# 3.启动App应用
if __name__ == '__main__':
    # 支持局域网访问
    app.run(host=config.api_host, port=config.api_port, debug=True)