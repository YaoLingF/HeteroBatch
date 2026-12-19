"""Three-layer classifiers built from public DGL block operators."""
from torch import nn
from torch.nn import functional as F


class BlockNetwork(nn.Module):
    def __init__(self, kind, widths):
        super().__init__()
        from dgl.nn.pytorch import GATConv, GraphConv, SAGEConv

        if len(widths) != 4 or kind not in {"gcn", "sage", "gat"}:
            raise ValueError("Expected three layers of gcn, sage or gat")
        self.kind = kind
        self.num_layers = 3
        self.hidden_channels = widths[1]
        self.activation = F.relu
        self.dropout = nn.Dropout(0.5 if kind == "gat" else 0.0)
        pairs = zip(widths, widths[1:])
        # These attribute names also identify the parameters in saved states.
        if kind == "gat":
            self.convs = nn.ModuleList(
                GATConv(i, o, num_heads=1, bias=False, allow_zero_in_degree=True)
                for i, o in pairs
            )
        elif kind == "sage":
            self.layers = nn.ModuleList(SAGEConv(i, o, "mean") for i, o in pairs)
        else:
            self.layers = nn.ModuleList(
                GraphConv(i, o, allow_zero_in_degree=True) for i, o in pairs
            )

    def forward(self, blocks, x):
        if len(blocks) != self.num_layers:
            raise ValueError("Supply one sampled block per layer")
        attention = self.kind == "gat"
        operators = self.convs if attention else self.layers
        features = x.float()
        for depth, block in enumerate(blocks):
            if depth:
                features = self.dropout(self.activation(features))
            features = operators[depth](block, features)
            if attention:
                features = features.squeeze(1)
        return F.log_softmax(features, dim=-1)
