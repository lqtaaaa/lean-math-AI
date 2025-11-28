import numpy as np

def softmax(x):
    """
    数学概念：概率分布、指数函数、归一化
    公式：softmax(x_i) = exp(x_i) / sum(exp(x_j))
    作用：将原本取值范围任意的数值转换为概率分布（和为1，都在0-1之间）。
    在大模型中，这代表模型对不同token的“关注概率”。
    """
    e_x = np.exp(x - np.max(x)) # 减去max是为了数值稳定性
    return e_x / e_x.sum(axis=-1, keepdims=True)

def self_attention(X, W_Q, W_K, W_V):
    """
    通过代码理解 Self-Attention 中的数学核心
    
    参数:
    X: 输入矩阵, shape [seq_len, d_model]。每一行代表一个词的向量。
       -> 数学概念：向量空间、矩阵表示数据
    W_Q, W_K, W_V: 权重矩阵。
       -> 数学概念：线性变换（Linear Transformation）。将输入空间映射到 Query/Key/Value 空间。
    """
    
    # 1. 线性变换
    # 公式：Q = X * W_Q
    # 数学意义：矩阵乘法，本质是基变换或特征提取。
    Q = np.dot(X, W_Q)
    K = np.dot(X, W_K)
    V = np.dot(X, W_V)
    
    print(f"Query 矩阵形状: {Q.shape}")
    
    # 2. 计算注意力分数 (Attention Scores)
    # 公式：Scores = Q * K^T
    # 数学意义：点积 (Dot Product)。
    # 两个向量的点积反映了它们的相似度（夹角余弦相关）。
    # 这里计算的是每个词(Q)去查询其他所有词(K)的匹配程度。
    scores = np.dot(Q, K.T)
    
    # 3. 缩放 (Scaling)
    # 公式：Scores / sqrt(d_k)
    # 数学意义：统计学中的方差归一化。
    # 如果 d_k 很大，点积结果方差变大，Softmax 后梯度会消失。
    # 除以 sqrt(d_k) 让方差保持为 1，利于梯度传播（微积分概念：梯度稳定性）。
    d_k = Q.shape[1]
    scores = scores / np.sqrt(d_k)
    
    # 4. 归一化 (Normalization)
    # 公式：Softmax(Scores)
    # 数学意义：将分数转化为概率分布。即“关注度权重”。
    attention_weights = softmax(scores)
    
    print("注意力权重矩阵 (每行和为1):")
    print(np.round(attention_weights, 2))
    
    # 5. 加权求和 (Weighted Sum)
    # 公式：Output = Weights * V
    # 数学意义：矩阵乘法作为加权和。
    # 输出是所有 Value 向量的加权平均，权重由注意力概率决定。
    output = np.dot(attention_weights, V)
    
    return output, attention_weights

# ==========================================
# 模拟数据演示
# ==========================================

if __name__ == "__main__":
    np.random.seed(42)
    
    # 假设我们有 3 个词的句子，每个词向量维度是 4
    seq_len = 3
    d_model = 4
    
    # 随机初始化输入 X
    X = np.random.rand(seq_len, d_model)
    
    # 随机初始化权重矩阵
    # 这里为了简化，假设 Q, K, V 维度也是 4
    W_Q = np.random.rand(d_model, d_model)
    W_K = np.random.rand(d_model, d_model)
    W_V = np.random.rand(d_model, d_model)
    
    print("=== 输入数据 X ===")
    print(X)
    print("\n=== 开始计算 Self-Attention ===")
    
    output, weights = self_attention(X, W_Q, W_K, W_V)
    
    print("\n=== 输出结果 Output ===")
    print(output)
    print("\n=== 总结 ===")
    print("这个过程涵盖了 AI 大模型 80% 的核心数学概念：")
    print("1. 线性代数：向量、矩阵乘法、转置、空间映射")
    print("2. 概率统计：概率分布(Softmax)、方差归一化")
    print("3. 微积分：虽然代码没体现，但这些运算都是为了支持反向传播(链式法则)求梯度")
