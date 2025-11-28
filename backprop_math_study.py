"""
学习资源推荐：
1. [视频] 3Blue1Brown "微积分的本质" & "线性代数的本质" (B站/YouTube) - 找回直观的几何感觉
2. [项目] Andrej Karpathy 的 "micrograd" (GitHub) - 只用几百行代码从零构建支持自动微分的引擎
3. [书籍] 《深度学习入门：基于Python的理论与实现》（俗称“鱼书”） - 手推公式+代码实现
4. [课程] Andrew Ng (吴恩达) Machine Learning Specialization - 经典的数学与工程结合

本脚本目标：
通过手动实现一个简单的神经元反向传播，复习【微积分】中的核心概念：
1. 导数与偏导数：衡量对输出的影响程度
2. 链式法则：将多层网络的误差一层层传回去
3. 梯度下降：利用导数来更新参数以减少误差
"""

import numpy as np

# 激活函数：Sigmoid
# 数学公式：f(x) = 1 / (1 + e^(-x))
# 导数公式：f'(x) = f(x) * (1 - f(x))  <-- 这一点对求导很重要
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    Sigmoid 的导数
    x: 输入
    返回: 导数值
    """
    s = sigmoid(x)
    return s * (1 - s)

def train_neuron():
    # --- 1. 初始化 ---
    # 假设我们的模型是简单的线性组合 + 激活函数: y_pred = sigmoid(w * x + b)
    # 目标：让模型学会 y = x 这里的简单逻辑（或者是拟合一些数据）
    
    np.random.seed(42)
    
    # 输入数据 (3个样本，每个样本2个特征)
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    
    # 真实标签 (类似 OR 门)
    y_true = np.array([[0], [1], [1], [1]])
    
    # 初始化权重 w 和偏置 b
    # w 形状 [2, 1]
    w = np.random.rand(2, 1) 
    b = np.random.rand(1)
    
    learning_rate = 0.1 # 学习率，控制步长
    epochs = 1000 # 训练轮数

    print("初始权重:", w.T)
    
    for i in range(epochs):
        # --- 2. 前向传播 (Forward Propagation) ---
        # 也就是代入公式计算结果
        
        # z = w*x + b (线性代数)
        z = np.dot(X, w) + b
        
        # a = sigmoid(z) (激活函数)
        y_pred = sigmoid(z)
        
        # --- 3. 计算损失 (Loss) ---
        # 使用均方误差 (MSE): L = 1/2 * (y_pred - y_true)^2
        loss = 0.5 * np.mean((y_pred - y_true) ** 2)
        
        if i % 200 == 0:
            print(f"Epoch {i}, Loss: {loss:.4f}")
            
        # --- 4. 反向传播 (Backpropagation) - 微积分的核心 ---
        # 目标：我们需要求 Loss 对 w 和 b 的偏导数 (dL/dw, dL/db)
        # 根据链式法则 (Chain Rule):
        # dL/dw = dL/dy_pred * dy_pred/dz * dz/dw
        
        # 第一步：Loss 对 y_pred 的导数
        # L = 1/2(y - t)^2  => dL/dy = (y - t)
        d_loss_y = (y_pred - y_true)
        
        # 第二步：y_pred 对 z 的导数 (Sigmoid 导数)
        d_y_z = sigmoid_derivative(z)
        
        # 第三步：z 对 w 的导数
        # z = x*w + b => dz/dw = x
        
        # 组合链式法则 (Error term 误差项)
        # delta = dL/dz = dL/dy * dy/dz
        delta = d_loss_y * d_y_z
        
        # 计算最终梯度
        # dL/dw = x.T * delta (这里利用矩阵乘法对所有样本求和)
        d_w = np.dot(X.T, delta) / len(X) # 平均梯度
        d_b = np.sum(delta) / len(X)
        
        # --- 5. 梯度下降 (Gradient Descent) ---
        # 更新参数：向梯度的反方向移动
        w = w - learning_rate * d_w
        b = b - learning_rate * d_b

    print("\n训练后权重:", w.T)
    print("训练后预测值:")
    print(np.round(sigmoid(np.dot(X, w) + b), 2))
    print("这展示了微积分如何指导机器自动调整参数。")

if __name__ == "__main__":
    train_neuron()
