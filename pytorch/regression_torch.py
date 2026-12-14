import torch
import torch.nn as nn

X = torch.arange(1, 101, dtype=torch.float32).reshape(-1,1)

y = 3*X + 2 

class regression_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, X):
        return self.network(X)

model = regression_model()
loss_func = nn.MSELoss()
optim = torch.optim.Adam(
    model.parameters(),
    lr = 0.001 
)

epochs= 1000

for epoch in range(epochs):
    pred = model(X)
    loss = loss_func(pred, y)
    optim.zero_grad()
    loss.backward()
    optim.step()
    if (epoch+1)%100 == 0:
        print(f"After {epoch+1} iterations the loss is {loss.item():.6f} " ) 

model.eval()

test_input = torch.tensor([[150.0]])

with torch.no_grad():
    pred = model(test_input)
    print(pred.shape)

act = 3*test_input + 2 
print(f"The predeiction is {pred.item()} and the actual value is {act.item()}") 