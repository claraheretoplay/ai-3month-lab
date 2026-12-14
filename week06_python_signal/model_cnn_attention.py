import torch
from torch import nn

class TemporalAttention(nn.Module):
    def __init__(self,feature_dim):
        super().__init__()
        self.score = nn.Linear(feature_dim,1)

    def forward(self,x):
        #x:(batch,时间长度,特征数)
        scores = self.score(x)      #(batch,Length,1)
        weights = torch.softmax(scores,dim=1)       #沿时间维分配权重
        context = torch.sum(weights * x , dim = 1)  #(batch,feature_dim)
        return context, weights

class CNNAttention(nn.Module):
    def __init__(self):
        super().__init__()

        #输入：(batch,2,128)
        self.features = nn.Sequential(
            nn.Conv1d(2,32,kernel_size = 5, padding = 2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),    #长度：128->64

            nn.Conv1d(32,64,kernel_size = 3, padding = 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),    #长度：64->32
        )
        self.attention = TemporalAttention(feature_dim = 64)
        self.classifier = nn.Linear(64,4)

    def forward(self,x):
        features = self.features(x)         #(batch,64,32)
        features = features.permute(0,2,1)  #(batch,32,64)
        context , weights = self.attention(features)
        logits = self.classifier(context)   #(batch,4)
        return logits, weights

model = CNNAttention()
x = torch.randn(4,2,128)
logits, weights = model(x)

print("分类分数：", logits.shape)       #torch.Size([4,4])
print("时间权重：", weights.shape)      #torch.Size([4,32,1])
print("权重之和：", weights.sum(dim = 1))   #每条信号约为1