#pragma once
// Structures shared by kernels/engine.metal and src/engine/engine.mm.

#define LUNE_ROWS 64      // most rows in one pass; also the row stride of activation scales
#define LUNE_CHUNK 64     // KV cells handled as one unit by attention

struct MatmulArgs {
    int in, out;
    int coarse;         // mixed matrices: tiles per panel with 4 bits, the rest has 6
    int first;          // feed-forward kernel: 64-output unit that the first threadgroup computes
};

struct ResidualArgs {
    int dim;
    int has_residual;   // 0: only normalize h
    int store_float;    // also write the normalized rows as float
    float scale;        // layer scalar
};

struct HeadArgs {
    int heads, dim, rotary;     // rotary: leading dims that are rotated
    int cells;                  // ring size in cells
    int stored;                 // dims of K that are stored
};

struct AttentionArgs {
    int kv_heads, heads_per_kv, dim, stored, cells, window;
    int row_stride;     // query rows per head in the query buffer
    float key_scale;    // global layers: K = key_scale * V in the dims that are not rotated
    int chunk_first;    // first chunk of KV slots that any row can see
    int chunks;
    int drafter;        // 1: rows see slots up to base - 1 only, window counted from there
};

// What changes from pass to pass. Slot s of the KV holds position s for s < base; this pass writes slots base + row.
// The GPU itself fills this in for drafting and for the tree it drafted.
struct PassArgs {
    int base;
    int rows;                  // may be 0, then every kernel returns at once
    int tree;                  // 0: row r sees all rows up to r. 1: visibility comes from mask
    int pad;
    int depth[LUNE_ROWS];      // position of a row - base
    unsigned mask[LUNE_ROWS];  // bit i: row sees row i. Only for the first 32 rows
};

// --- Speculative rounds ---
// The GPU drafts a tree of guesses. It is widest where the drafter is unsure and deepest where it is sure: every node gets an
// estimated chance to be reached, and the best LUNE_NODES of them are checked by the target in one pass.
#define LUNE_NODES 16         // nodes the target checks per round, node 0 is the last committed token
#define LUNE_DRAFT_STEPS 12   // most drafter steps per round
#define LUNE_SIBLINGS 4       // most guesses after one node
#define LUNE_POOL (1 + LUNE_DRAFT_STEPS * LUNE_NODES * LUNE_SIBLINGS)
#define LUNE_DRAFT_KEEP 128   // most candidates a drafter distribution may have
#define LUNE_SHORTLIST 512    // most target candidates reported per row

// Input of one drafter step: up to LUNE_NODES nodes of the same depth.
struct DraftStep {
    int rows;
    int step;
    int pad[2];
    int node[LUNE_NODES];        // pool index
    int token[LUNE_NODES];
    int state_row[LUNE_NODES];   // row of the previous step (or of the target pass) whose state it continues
};

struct DraftSampling {
    float min_p;
    float temperature;
    unsigned seed;
    float worth;   // no further step once the newest nodes together have a smaller chance to be reached
};

// The drafter's distribution after one node, and the guesses sampled from it without replacement, in order.
struct DraftChoice {
    int count;                        // candidates, not sorted
    int siblings;                     // guesses
    int pad[2];
    int token[LUNE_SIBLINGS];
    float chance[LUNE_SIBLINGS];      // estimated chance that the target reaches and accepts it. Decreasing, and independent of the
                                      // sampled token itself: otherwise choosing nodes by it would bias the output.
    int ids[LUNE_DRAFT_KEEP];
    float q[LUNE_DRAFT_KEEP];
};

struct DraftPool {
    int count, kept;
    int pad[2];
    int token[LUNE_POOL], parent[LUNE_POOL], choice[LUNE_POOL], depth[LUNE_POOL];
    float value[LUNE_POOL];     // estimated chance that the node is accepted
    int best[LUNE_NODES];       // the kept nodes, most valuable first. Parents always come before their children
};

// What the target checked, for the CPU. Children are listed in the order they were sampled.
struct DraftTree {
    int count;
    int pad[3];
    int token[LUNE_NODES], parent[LUNE_NODES];
    int choice[LUNE_NODES];     // index of the DraftChoice after this node, -1: it was never extended
    float value[LUNE_NODES];
};

// Target candidates of one row: everything within `margin` of the best logit, not sorted, soft cap applied.
struct Shortlist {
    int count;       // may exceed LUNE_SHORTLIST, then the list is incomplete
    float top;
    int pad[2];
    int ids[LUNE_SHORTLIST];
    float logits[LUNE_SHORTLIST];
};

struct MoveArgs {
    int cells, width;   // width: bytes per cell
};

// What the CPU decides per round. It is read from a buffer, so that a round can be encoded before it is known.
struct RoundArgs {
    DraftSampling draft;
    float margin;              // how far below the best logit the shortlist reaches
    int move_base, move_count;
    int move_from[LUNE_NODES]; // slot base + i takes the content of slot base + from[i]; from[i] >= i, increasing
};
