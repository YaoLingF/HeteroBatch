#include <cstdint>

extern "C" void remap_neighbors(
    const int64_t *old_row,
    const int64_t *old_col,
    const int64_t *new_row,
    const int64_t *new_to_old,
    const int64_t *old_to_new,
    int64_t *new_col,
    int64_t nodes
) {
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t i = 0; i < nodes; ++i) {
        int64_t old = new_to_old[i];
        int64_t start = old_row[old];
        int64_t output = new_row[i];
        for (int64_t edge = start; edge < old_row[old + 1]; ++edge)
            new_col[output++] = old_to_new[old_col[edge]];
    }
}
