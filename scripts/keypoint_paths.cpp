// Directed traversal of dense columns sorted by the original graph node id.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

using Column = int64_t;
using Entry = std::pair<double, Column>;

// Exact DTW recurrence for training rewards. Its input is the same cdist
// matrix as in the reference scorer. Only the rolling row is mutable.
extern "C" double alignment(Column n, Column m, const double* costs, double* row) noexcept {
    for (Column i = 0; i < n; ++i) {
        double diagonal = row[0];
        row[0] = std::numeric_limits<double>::infinity();
        for (Column j = 1; j <= m; ++j) {
            const double above = row[j];
            row[j] = *costs++ + std::min({above, diagonal, row[j-1]});
            diagonal = above;
        }
    }
    return row[m];
}

// For a single pose return the executor's tree. For a range of origins return
// metric distances and minimum edge counts for the static policy features.
extern "C" int routes(Column n, Column begin, Column end, const Column* offsets,
                      const Column* edges, const double* lengths, float* meters,
                      Column* first, Column* parent, uint8_t* hops, int16_t* events) noexcept {
    try {
        std::vector<double> distance(n);
        std::vector<Column> bfs(n);
        std::vector<Column> prev, exit, depth;
        if (events) {
            if (n > 32767) return -1;
            prev.resize(n);
            exit.resize(n);
            depth.resize(n);
            parent = prev.data();
            first = exit.data();
        }
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
        for (Column root = begin; root < end; ++root) {
            std::fill(distance.begin(), distance.end(), std::numeric_limits<double>::infinity());
            distance[root] = 0;
            if (events) depth[root] = 0;
            if (parent) {
                std::fill_n(parent, n, root);
                std::fill_n(first, n, root);
            }
            heap.emplace(0., root);
            while (!heap.empty()) {
                const auto [cost, u] = heap.top();
                heap.pop();
                if (cost != distance[u]) continue;
                for (Column j = offsets[u]; j < offsets[u + 1]; ++j) {
                    const Column v = edges[j];
                    const double proposed = cost + lengths[j];
                    // Equal distances leave the first settled predecessor in place.
                    if (proposed < distance[v]) {
                        distance[v] = proposed;
                        if (parent) {
                            parent[v] = u;
                            first[v] = u == root ? v : first[u];
                            if (events) depth[v] = depth[u] + 1;
                        }
                        heap.emplace(proposed, v);
                    }
                }
            }
            std::copy(distance.begin(), distance.end(), meters);
            meters += n;
            if (events) {
                // Follow the executor's *same* metric tree, including tie breaks.
                // Store only facts of the fixed graph, never trainable activations.
                for (Column target = 0; target < n; ++target) {
                    if (distance[target] == std::numeric_limits<double>::infinity()) {
                        std::fill_n(events, 4, -1);
                        if (hops) hops[target] = 255;
                    } else {
                        // Number of physical edges in the executor's metric tree.
                        if (hops) hops[target] = std::min<Column>(depth[target], 255);
                        Column mid = target;
                        for (Column i = 0; i < depth[target] / 2; ++i) mid = parent[mid];
                        events[0] = first[target];
                        events[1] = parent[mid];
                        events[2] = mid;
                        events[3] = parent[target];
                    }
                    events += 4;
                }
                if (hops) hops += n;
                continue;
            }
            if (!hops) continue;
            // A shortest metric route need not use the fewest edges. Keep the
            // original saturation at 255 for unreachable or very distant pairs.
            std::fill_n(hops, n, 255);
            hops[root] = 0;
            bfs[0] = root;
            Column count = 1;
            for (Column i = 0; i < count; ++i) {
                const Column u = bfs[i];
                if (hops[u] >= 254) continue;
                for (Column j = offsets[u]; j < offsets[u + 1]; ++j) {
                    const Column v = edges[j];
                    if (hops[v] != 255) continue;
                    hops[v] = hops[u] + 1;
                    bfs[count++] = v;
                }
            }
            hops += n;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
