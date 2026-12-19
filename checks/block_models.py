"""CPU smoke check for the DGL adapters. No files, datasets or GPU required."""
import torch
import dgl

from thesisgnn.models.factory import dgl_model, load_canonical_state


def main():
    torch.manual_seed(0)
    blocks = []
    for count in (6, 4, 2):
        targets = torch.arange(count)
        edges = (torch.cat([targets, targets + 2]), targets.repeat(2))
        blocks.append(dgl.create_block(edges, num_src_nodes=count + 2, num_dst_nodes=count))
    x = torch.randn(8, 8)
    for kind in ("sage", "gcn", "gat"):
        net = dgl_model(kind, 8, 4, 3).eval()
        logits = net(blocks, x)
        assert logits.shape == (2, 3)
        assert torch.allclose(logits.exp().sum(1), torch.ones(2))
        logits.mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        replica = dgl_model(kind, 8, 4, 3).eval()
        load_canonical_state(replica, net.state_dict())
        assert torch.allclose(logits, replica(blocks, x))
        print(kind, "passed")


if __name__ == "__main__":
    main()
