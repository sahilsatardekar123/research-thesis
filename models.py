
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.modules import GFMambaEncoder, GraphPropagate
from models.layers import TemporalEmbedding, GCN
from models.dynamic_graph import DynamicGraphGenerator


class STGFMamba(nn.Module):

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        emb_dim: int,
        ff_dim: int,
        steps_per_day: int,
        num_nodes: int,
        e_layers: int = 3,
        d_ff: int = 128,
        c_out: int = 12,
        dt_rank: int = 32,
        reduction: int = 2,
        bias: bool = True,
        dt_init: str = 'random',
        d_state: int = 16,
        dt_max: float = 0.1,
        dt_min: float = 0.001,
        dt_init_floor: float = 1e-4,
        dt_scale: float = 1.0,
        adaptive_embedding_dim=32,
        in_steps=12,
        num_layers: int = 4,
        dropout: float = 0.1,
        order=1,
        kernel_size=[1]
    ) -> None:

        super().__init__()

        # Model Configurations
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.emb_dim = emb_dim
        self.num_layers = num_layers
        self.num_nodes = num_nodes

        self.feat_embedding = nn.Linear(in_dim, emb_dim)
        self.temp_emb = TemporalEmbedding(in_dim, emb_dim, steps_per_day)

        emb_scan_dim = 3 * emb_dim + adaptive_embedding_dim

        self.locals = GraphPropagate(Ks=order)
        self.emb_scan_dim = emb_scan_dim

        self.temporal_proj = nn.Conv2d(
            self.emb_scan_dim,
            self.emb_scan_dim,
            (1, kernel_size[0]),
            1,
            0
        )

        self.adaptive_embedding_dim = adaptive_embedding_dim

        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.Parameter(
                torch.empty(in_steps, num_nodes, adaptive_embedding_dim)
            )
            nn.init.xavier_uniform_(self.adaptive_embedding)

        self.mamba_blocks = nn.ModuleList([
            GFMambaEncoder(
                d_model=emb_scan_dim,
                e_layers=e_layers,
                d_ff=d_ff,
                bias=bias,
                dt_rank=dt_rank,
                d_state=d_state,
                dt_init=dt_init,
                c_out=c_out,
                reduction=reduction,
                dropout=dropout,
                dt_max=dt_max,
                dt_min=dt_min,
                dt_init_floor=dt_init_floor,
                dt_scale=dt_scale
            )
            for _ in range(order)
        ])

        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                emb_scan_dim,
                nhead=4,
                dim_feedforward=ff_dim,
                dropout=dropout
            ),
            num_layers
        )

        self.gcn_layer = GCN(in_steps, emb_scan_dim)

        # Dynamic Graph Generator
        if adaptive_embedding_dim > 0:
            self.dynamic_graph_generator = DynamicGraphGenerator(
                traffic_dim=1,
                embedding_dim=adaptive_embedding_dim,
                graph_dim=32,
                alpha=0.1
            )
        else:
            self.dynamic_graph_generator = None

        self.ff_scan = nn.Sequential(
            nn.Linear(emb_scan_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, emb_dim),
            nn.LayerNorm(emb_dim)
        )

        # Regression Layer
        self.regression_layer = nn.Sequential(
            nn.Linear(self.emb_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, self.out_dim)
        )

        self.activation = nn.GELU()

        self.pws = nn.ModuleList(
            [nn.Linear(emb_scan_dim, emb_scan_dim) for _ in range(order)]
        )

        self.scale = [1, 0.01, 0.001]
        self.dropout = nn.Dropout(dropout)

        self.pooling = nn.AvgPool2d(
            kernel_size=(1, kernel_size[0]),
            stride=1
        )

    def forward(self, x: torch.Tensor, out_steps: int = 12):

        batch_size, num_steps, num_nodes, _ = x.shape

        features = torch.tensor([]).to(x)

        # Input Processing
        temp_emb = self.temp_emb(x)

        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )

            features = torch.concat(
                [features, self.dropout(adp_emb)],
                dim=-1
            )

        input_emb = torch.cat(
            [temp_emb] + [features],
            dim=-1
        )

        input_emb = self.temporal_proj(
            input_emb.transpose(1, 3)
        ).transpose(1, 3)

        # Step 1: Generate original adaptive graph
        base_graph = torch.matmul(
            self.adaptive_embedding,
            self.adaptive_embedding.transpose(1, 2)
        )

        base_graph = self.pooling(
            base_graph.transpose(0, 2)
        ).transpose(0, 2)

        base_graph = F.softmax(
            F.relu(base_graph),
            dim=-1
        )

        # Step 2: Generate traffic-conditioned dynamic graph
        if self.dynamic_graph_generator is not None:
            traffic_input = x[..., :1]

            graph = self.dynamic_graph_generator(
                traffic_input,
                self.adaptive_embedding,
                base_graph
            )
        else:
            graph = base_graph

        # Step 3: Graph propagation and GCN
        x_loc = self.locals(input_emb, graph)

        c = output = input_emb

        sa = self.gcn_layer(graph, input_emb)

        trans_graph = sa.transpose(2, 3) @ graph @ sa

        # Reshape output
        output = output.transpose(1, 2)
        output = output.reshape(
            batch_size * num_nodes,
            num_steps,
            -1
        )

        c = c.transpose(1, 2)
        c = c.reshape(
            batch_size * num_nodes,
            num_steps,
            -1
        )

        # Graph-aware Mamba blocks
        for i, z in enumerate(x_loc):

            z = z.transpose(1, 2)

            z = z.reshape(
                batch_size * num_nodes,
                num_steps,
                -1
            )

            mamba_out = self.mamba_blocks[i](z, trans_graph)

            output = output + (
                mamba_out * self.pws[i](c) * self.scale[i]
            )

            c = mamba_out

        # Restore tensor dimensions
        out_emb = output.reshape(
            batch_size,
            num_nodes,
            num_steps,
            -1
        )

        out_emb = out_emb.transpose(1, 2)

        # Spatial Mixing
        out_emb = out_emb.reshape(
            batch_size * num_steps,
            num_nodes,
            -1
        )

        out_emb = self.transformer_encoder(out_emb)

        out_emb = out_emb.view(
            batch_size,
            num_steps,
            num_nodes,
            -1
        )

        h = self.activation(out_emb)
        h = self.ff_scan(h)
        h = self.activation(h)

        # Regression Layer
        out = self.regression_layer(h)

        return out
