import torch
from torch import nn

#沿用前两天的数据格式：(batch，I/Q通道，时间长度)
x = torch.randn(64,2,128)
print("CNN 输入:", x.shape)  #(64,2,128)

# GRU要求：(batch,时间长度，每个时间点的特征数)
x = x.permute(0,2,1)
print("GRU 输入:", x.shape) #(64,128,2)

gru = nn.GRU(input_size = 2, hidden_size = 32, batch_first = True)
output, hidden = gru(x)

print("每个时间点的输出:", output.shape)    #(64,128,32)
print("最终隐藏状态:", hidden.shape)    #(1,64,32)
print("最后时间点的输出:", output[:, -1, :].shape)  #(64,32)

# 对照普通RNN和LSTM的返回值
rnn = nn.RNN(input_size = 2, hidden_size = 32, batch_first = True)
_, rnn_hidden = rnn(x)

lstm = nn.LSTM(input_size = 2, hidden_size = 32, batch_first = True)
_, (lstm_hidden, lstm_cell) = lstm(x)

print("RNN隐藏状态:", rnn_hidden.shape) #(1,64,32)
print("LSTM隐藏状态:", lstm_hidden.shape)   #(1,64,32)
print("LSTM细胞状态:", lstm_cell.shape) #(1,64,32)