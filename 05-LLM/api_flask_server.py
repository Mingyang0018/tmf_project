"""
通过Flask组件，构建 路由 + 预测函数 的应用
"""

# 导包
from flask import Flask, request, jsonify
from deepseek_predict_fun import predict_fun

# 1.创建App应用
app = Flask(__name__)

# 2.创建预测接口(路由 + 预测函数)
@app.route('/predict', methods=['POST'])
def predict():
    # 获取用户请求中的数据
    data = request.get_json()
    print(f"data: {data}, {type(data)}")
    # 调用预测函数
    result = predict_fun(data)
    return jsonify(result)

# 3.启动App应用
if __name__ == '__main__':
    # 支持局域网访问
    app.run(host="127.0.0.1", port=5000, debug=True)