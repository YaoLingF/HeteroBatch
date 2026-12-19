import it.unimi.dsi.webgraph.BVGraph;
import it.unimi.dsi.webgraph.ImmutableGraph;
import it.unimi.dsi.webgraph.NodeIterator;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/** Merge the original outgoing and incoming arcs into a sorted simple CSC. */
public class DecodeTwitter {
    private static final int NODES = 41_652_230;
    private static final long ARCS = 1_468_365_182L;

    private static class LongFile implements AutoCloseable {
        private final FileChannel channel;
        private final ByteBuffer buffer = ByteBuffer.allocateDirect(8 * 1024 * 1024)
            .order(ByteOrder.LITTLE_ENDIAN);

        LongFile(Path path) throws IOException {
            channel = FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        }

        void put(long value) throws IOException {
            if (buffer.remaining() < Long.BYTES) flush();
            buffer.putLong(value);
        }

        private void flush() throws IOException {
            buffer.flip();
            while (buffer.hasRemaining()) channel.write(buffer);
            buffer.clear();
        }

        public void close() throws IOException {
            flush();
            channel.close();
        }
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 2) throw new IllegalArgumentException("Usage: DecodeTwitter RAW_DIRECTORY OUTPUT_DIRECTORY");
        Path raw = Path.of(args[0]);
        Path output = Path.of(args[1]);
        ImmutableGraph graph = BVGraph.loadOffline(raw.resolve("twitter-2010").toString());
        ImmutableGraph transposed = BVGraph.loadOffline(raw.resolve("twitter-2010-t").toString());
        if (graph.numNodes() != NODES || transposed.numNodes() != NODES ||
            graph.numArcs() != ARCS || transposed.numArcs() != ARCS)
            throw new IllegalArgumentException("Unexpected Twitter graph dimensions");

        NodeIterator outgoing = graph.nodeIterator();
        NodeIterator incoming = transposed.nodeIterator();
        long edges = 0;
        try (LongFile rows = new LongFile(output.resolve("rowptr.i64"));
             LongFile cols = new LongFile(output.resolve("col.i64"));
             LongFile degrees = new LongFile(output.resolve("original-indegree.i64"))) {
            rows.put(0);
            for (int node = 0; node < NODES; node++) {
                if (outgoing.nextInt() != node || incoming.nextInt() != node)
                    throw new IllegalStateException("Topology node IDs differ");
                int[] out = outgoing.successorArray();
                int[] in = incoming.successorArray();
                int outSize = outgoing.outdegree();
                int inSize = incoming.outdegree();
                degrees.put(inSize);
                int i = 0;
                int j = 0;
                int previous = -1;
                while (i < outSize || j < inSize) {
                    int neighbor = j == inSize || (i < outSize && out[i] <= in[j])
                        ? out[i++] : in[j++];
                    if (neighbor != previous) {
                        cols.put(neighbor);
                        edges++;
                        previous = neighbor;
                    }
                }
                rows.put(edges);
                if ((node + 1) % 2_000_000 == 0)
                    System.out.printf("Decoded %,d / %,d nodes and %,d bidirected arcs%n", node + 1, NODES, edges);
            }
        }
        System.out.printf("Complete: %,d nodes and %,d bidirected arcs%n", NODES, edges);
    }
}
