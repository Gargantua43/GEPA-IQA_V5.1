class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(3072,512),nn.ReLU(),nn.Linear(512,1))
    def forward(self,c6,p6,c12,p12):
        return self.head(torch.cat([c12,p12.mean(1),c6,p6.mean(1)],1)).flatten()

def loss(pred,target,mos):
    w=torch.where(mos<40,1.3,1.)
    return (w*(pred-target).square()).sum()/w.sum()
