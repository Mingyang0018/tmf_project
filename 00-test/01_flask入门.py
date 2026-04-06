# 导包
# 安装flask, pip install flask
# Flask类可以创建web应用，send_file发送文件响应
from flask import Flask, send_file, render_template

# 1.创建Flask应用对象
app = Flask(__name__)   # __name__表示当前模块名

# 2.创建预测接口(路由 + 处理函数)
# Flask的路由装饰器，用于将URL路径 与 函数绑定，
# URL: http://服务器地址:端口号/
@app.route('/', methods=['GET'])
def predict1():
    # return "欢迎访问我的第一个flask页面"
    # 渲染漂亮的首页模板
    return render_template('index.html')

# 3.定义图片访问接口
# URL: http://服务器地址:端口号/a.jpg
@app.route('/a.jpg', methods=['GET'])
def predict2():
    return send_file('imgs/img.jpg', mimetype='image/jpeg')

# 启动web API服务
if __name__ == '__main__':
    # 1.只允许本机访问
    app.run(host='127.0.0.1', port=5000, debug=True)
    # 2.允许同一局域网设备访问, 使用本机IP
    # app.run(host='192.168.1.4', port=5000, debug=True)
    # 3.允许所有设备访问，包括局域网和外网
    # app.run(host='0.0.0.0', port=5000, debug=True)
