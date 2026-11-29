
import torch
from models.modules import GraphPropagate
from models.layers import GCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

B, T, N, D = 2, 12, 307, 128

x = torch.randn(B, T, N, D, device=device)

# Original shared graph
shared_graph = torch.softmax(
    torch.randn(T, N, N, device=device), dim=-1
)

# New batch-specific dynamic graph
dynamic_graph = torch.softmax(
    torch.randn(B, T, N, N, device=device), dim=-1
)

# Test GraphPropagate
propagate = GraphPropagate(Ks=2).to(device)

shared_result = propagate(x, shared_graph)
dynamic_result = propagate(x, dynamic_graph)

print("Shared GraphPropagate:", shared_result[-1].shape)
print("Dynamic GraphPropagate:", dynamic_result[-1].shape)

# Test GCN
gcn = GCN(T, D).to(device)

shared_gcn = gcn(shared_graph, x)
dynamic_gcn = gcn(dynamic_graph, x)

print("Shared GCN:", shared_gcn.shape)
print("Dynamic GCN:", dynamic_gcn.shape)

print("Shared output finite:", torch.isfinite(shared_gcn).all().item())
print("Dynamic output finite:", torch.isfinite(dynamic_gcn).all().item())

# Gradient test
loss = dynamic_gcn.mean() + dynamic_result[-1].mean()
loss.backward()

print("GCN gradients:", gcn.W1.grad is not None)
print("Device:", device)
print("Graph integration test completed.")
