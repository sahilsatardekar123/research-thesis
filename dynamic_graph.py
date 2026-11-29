
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicGraphGenerator(nn.Module):
    """
    Generates sample-specific, traffic-conditioned sensor graphs.

    Traffic input:
        x: [B, T, N, 1]

    Adaptive embeddings:
        embeddings: [T, N, E]

    Output:
        dynamic_graph: [B, T, N, N]
    """

    def __init__(
        self,
        traffic_dim=1,
        embedding_dim=32,
        graph_dim=32,
        alpha=0.1,
    ):
        super().__init__()

        self.alpha = alpha
        self.scale = math.sqrt(graph_dim)

        self.traffic_projection = nn.Linear(
            traffic_dim, graph_dim
        )

        self.embedding_projection = nn.Linear(
            embedding_dim, graph_dim
        )

        self.query_projection = nn.Linear(
            graph_dim, graph_dim
        )

        self.key_projection = nn.Linear(
            graph_dim, graph_dim
        )

        self.norm = nn.LayerNorm(graph_dim)

    def forward(self, x, embeddings, base_graph):
        """
        x:           [B, T, N, 1]
        embeddings:  [T, N, E]
        base_graph:  [T, N, N]
        """

        batch_size = x.shape[0]

        # Add batch dimension to adaptive embeddings.
        embeddings = embeddings.unsqueeze(0).expand(
            batch_size, -1, -1, -1
        )

        # Project traffic and adaptive embeddings.
        traffic_features = self.traffic_projection(x)
        embedding_features = self.embedding_projection(embeddings)

        # Fuse both information sources.
        hidden = self.norm(
            F.gelu(traffic_features + embedding_features)
        )

        # Generate query and key representations.
        query = self.query_projection(hidden)
        key = self.key_projection(hidden)

        # Calculate traffic-conditioned sensor similarity.
        scores = torch.matmul(
            query, key.transpose(-1, -2)
        ) / self.scale

        traffic_graph = F.softmax(
            F.relu(scores), dim=-1
        )

        # Expand the original learned graph across the batch.
        base_graph = base_graph.unsqueeze(0).expand(
            batch_size, -1, -1, -1
        )

        # Combine the original graph and dynamic graph.
        final_graph = (
            (1.0 - self.alpha) * base_graph
            + self.alpha * traffic_graph
        )

        return final_graph
