
import torch
from models.dynamic_graph import DynamicGraphGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

B = 2
T = 12
N = 307
E = 32

# Simulated traffic input
x = torch.rand(B, T, N, 1, device=device)

# Simulated adaptive embeddings
embeddings = torch.rand(T, N, E, device=device)

# Simulated normalized base adjacency
base_graph = torch.softmax(
    torch.rand(T, N, N, device=device), dim=-1
)

model = DynamicGraphGenerator(
    traffic_dim=1,
    embedding_dim=E,
    graph_dim=32,
    alpha=0.1
).to(device)

# Forward pass
output = model(x, embeddings, base_graph)

print("Output shape:", output.shape)
print("All finite:", torch.isfinite(output).all().item())

row_sums = output.sum(dim=-1)

print("Mean row sum:", row_sums.mean().item())
print("Minimum row sum:", row_sums.min().item())
print("Maximum row sum:", row_sums.max().item())

# Gradient test
loss = output.mean()
loss.backward()

print(
    "Gradient available:",
    model.traffic_projection.weight.grad is not None
)

print("GPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 3)
      if device.type == "cuda" else "N/A",
      "GB")

print("Dynamic graph test completed.")
