#导入pytorch以便调用softmax、sum和随机张量
import torch
#导入神经网络模块以便调用Module、Linear、Conv1d
from torch import nn

#1.定义时间注意力层
#定义一个可训练的注意力层，并继承PyTorch的模型基类
class TemporalAttention(nn.Module):
    #初始化该层，feature_dim是每个时间位置的特征数，本例为32
    def __init__(self,feature_dim):
        #初始化父类，使PyTorch能管理此层参数
        super().__init__()
        #把每个时间位置的32个特征映射成1个分数，同一个线性层会用于所有时间位置
        self.score = nn.Linear(feature_dim,1)

    #定义输入经过注意力层时的计算过程
    def forward(self,x):
        # x:(batch, Length, feature_dim)，本例时间输入形状为(4,64,32)，4条信号、64个时间位置、每个位置32个特征
        scores = self.score(x)          # (batch, Length, 1)，为每个位置计算分数，形状从(4,64,32)变为(4,64,1),分数不是归一化权重
        weights = torch.softmax(scores, dim = 1)        #沿时间维(第1维)归一化，每条信号的64个位置各得到一个非负权重，且权重和为1，形状仍为(4,64,1)
        context = torch.sum(weights * x, dim = 1)       #每个位置的权重乘以该位置的全部32个特征，再沿64个时间位置求和，得到(4,32)。乘法时，形状为(4,64,1)的权重会自动应用到该位置的32个特征
        return context, weights         #(batch, feature_dim), (batch, Length, 1)，同时返回汇总后的特征(4,32)和各位置的权重(4,64,1)

#2.用CNN产生时间特征
# 模拟一个尚未做全局池化的CNN，将3层按顺序连接
cnn = nn.Sequential(
    nn.Conv1d(2, 32, kernel_size = 5, padding = 2),     #输入有I/Q两个通道，输出32个特征通道。卷积核每次观察相邻5个位置；默认步长为1，两端各补2个位置，因此长度保持128：(4,2,128)->(4,32,128)
    nn.ReLU(),                                          #加入非线性，将负的输出变为0，不改变形状
    nn.MaxPool1d(2),                                    #每两个相邻位置取得最大值，默认步长也是2，因此长度从128缩为64：(4,32,128)->(4,32,64);此处未使用AdaptiveAvgPool1d(1)：注意力需要比较多个时间位置，若先把长度压成1，就没有不同位置可供分配权重了
)

#3.准备输入并调用注意力层
#本例没有训练CNN或注意力层，参数都是随机初始化，因此目前的weights只能用于检查计算和形状，不能据此判断信号中哪些时间位置真正重要
signals = torch.randn(4,2,128)      #(batch,I/Q通道,Length),随机生成4条模拟信号，每条有I/Q两路、每路128个位置，随机数据仅用于演示形状
features = cnn(signals)             #(4,32,64),依次经过卷积、ReLU和池化，得到(4,32,64)
sequence = features.permute(0,2,1)  #(4,64,32),交换后两个维度：(4,32,64)->(4,64,32),让第1维表示时间、第2维表示每个时间点的特征，它只调整维度顺序

attention = TemporalAttention(feature_dim = 32)     #创建注意力层，32必须与sequence的最后一个维度一致
context ,weights = attention(sequence)      #PyTorch调用该层的forward(),分别得到(4,32)的汇总特征和(4,64,1)的时间权重

print("CNN 特征:", features.shape)          #(4,32,64)
print("注意力输入:", sequence.shape)            #(4,64,32)
print("时间权重:",weights.shape)                #(4,64,1)
print("加权结果:", context.shape)               #(4,32)
print("各样本权重之和:", weights.sum(dim = 1))  #每个样本约为1