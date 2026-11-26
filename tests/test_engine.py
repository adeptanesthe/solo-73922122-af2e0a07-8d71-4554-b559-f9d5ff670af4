"""Core engine tests: tie-breaking, deltas, incremental recompute, backward."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace")

from app.core import APIError, Store, grouped_max_pool  # noqa: E402


IDS = [1, 2, 3, 4, 5]
COORDS = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [1, 0, 0],
    [1, 0, 0],
]
FEATS = [
    [10.0, 0.0],
    [10.0, 7.0],
    [3.0, 5.0],
    [2.0, 9.0],
    [8.0, 1.0],
]


@pytest.fixture()
def store():
    return Store()


@pytest.fixture()
def cloud(store):
    frame, root = store.create_frame(IDS, COORDS, FEATS)
    return store, frame, root


def winners(view, vidx=0):
    return [view.frame.point_ids[int(p)] if p >= 0 else None
            for p in view.get_voxel_state(vidx)[1]]


def test_initial_pool_values_and_tie_break(cloud):
    store, frame, root = cloud
    v0, w0, _ = root.get_voxel_state(0)
    assert v0.tolist() == [10.0, 7.0]
    assert [frame.point_ids[int(p)] for p in w0] == [1, 2]  # tie ch0 -> id1
    v1, w1, _ = root.get_voxel_state(1)
    assert v1.tolist() == [8.0, 9.0]
    assert [frame.point_ids[int(p)] for p in w1] == [5, 4]


def test_mask_single_point_recomputes_one_voxel_and_small_delta(cloud):
    store, frame, root = cloud
    child = store.apply_edit(root, mask_raw=[1])
    assert child.changed_points == 1
    assert child.recomputed_voxels == 1
    assert child.recomputed_channels == 2
    assert child.dirty_vidx.tolist() == [0]
    # Own arrays are exactly [1, C], not [V, C] or [N, C].
    assert child.values.shape == (1, 2)
    assert child.winner_pidx.shape == (1, 2)
    assert len(child.vis_delta) == 1
    assert winners(child, 0) == [2, 2]
    # Clean voxel inherited unchanged through the chain.
    assert winners(child, 1) == [5, 4]


def test_mask_already_masked_is_noop(cloud):
    store, frame, root = cloud
    v2 = store.apply_edit(root, mask_raw=[1])
    v3 = store.apply_edit(v2, mask_raw=[1, 1])  # duplicate + already hidden
    assert v3.changed_points == 0
    assert v3.recomputed_voxels == 0
    assert v3.dirty_vidx.shape == (0,)
    assert v3.values.shape == (0, 2)
    # State still correct.
    assert winners(v3, 0) == [2, 2]


def test_restore_flips_back(cloud):
    store, frame, root = cloud
    v2 = store.apply_edit(root, mask_raw=[1, 2])
    assert winners(v2, 0) == [3, 3]
    v3 = store.apply_edit(v2, restore_raw=[1])
    # id1 visible again; ch0 tie 10 between id1 and (still hidden) id2 -> id1.
    # ch1: id3=5 vs id1=0 -> id3.
    assert winners(v3, 0) == [1, 3]
    v4 = store.apply_edit(v3, restore_raw=[2])
    assert winners(v4, 0) == [1, 2]


def test_unknown_ids_reject_entire_edit(cloud):
    store, frame, root = cloud
    before_views = len(store.views)
    before_edits = store.edit_count
    with pytest.raises(APIError) as ei:
        store.apply_edit(root, mask_raw=[1, 424242], restore_raw=[999])
    assert ei.value.code == "UNKNOWN_POINT_IDS"
    unknown = ei.value.details["unknown_point_ids"]
    assert set(unknown) == {424242, 999}
    assert len(store.views) == before_views
    assert store.edit_count == before_edits
    # Root untouched.
    assert winners(root, 0) == [1, 2]


def test_branching_keeps_old_view_winners(cloud):
    store, frame, root = cloud
    masked = store.apply_edit(root, mask_raw=[1])
    # Branch A: mask 2 on top of masked.
    branch = store.apply_edit(masked, mask_raw=[2])
    assert winners(branch, 0) == [3, 3]
    # Old masked view must be unchanged.
    assert winners(masked, 0) == [2, 2]
    assert winners(root, 0) == [1, 2]

    # Backward on old masked view routes to its winners.
    res = store.backward(masked, {0: np.asarray([1.0, 2.0])})
    dense = res["dense_gradients"]
    assert dense[1] == [1.0, 2.0]  # pidx 1 == point id 2
    assert dense[0] == [0.0, 0.0]  # point id 1 hidden
    assert dense[2] == [0.0, 0.0]


def test_backward_per_channel_split_and_sparse(cloud):
    store, frame, root = cloud
    res = store.backward(
        root,
        {0: np.asarray([10.0, 20.0]), 1: np.asarray([30.0, 40.0])},
    )
    dense = res["dense_gradients"]
    # id1 wins ch0 of voxel0 (tie), id2 wins ch1.
    assert dense[0] == [10.0, 0.0]
    assert dense[1] == [0.0, 20.0]
    # voxel1 winners [id5 (ch0), id4 (ch1)]
    assert dense[4] == [30.0, 0.0]
    assert dense[3] == [0.0, 40.0]
    assert dense[2] == [0.0, 0.0]

    by_point = res["gradients_by_point"]
    assert by_point["1"] == [10.0, 0.0]
    assert by_point["2"] == [0.0, 20.0]
    sparse_pairs = {(e["point_id"], e["channel"]): e["value"]
                    for e in res["sparse_gradients"]}
    assert sparse_pairs[(1, 0)] == 10.0
    assert sparse_pairs[(2, 1)] == 20.0
    assert sparse_pairs[(5, 0)] == 30.0
    assert sparse_pairs[(4, 1)] == 40.0
    assert res["routed_channels"] == 4


def test_mask_all_points_empties_voxel(cloud):
    store, frame, root = cloud
    child = store.apply_edit(root, mask_raw=[1, 2, 3])
    vals, win, src = child.get_voxel_state(0)
    assert win[0] == -1 and win[1] == -1
    # Voxel 1 still populated and inherited.
    assert child.get_voxel_state(1)[1][0] >= 0


def test_only_flipped_points_touch_the_index(cloud):
    """Edits update the pool index proportionally to actual flips."""
    store, frame, root = cloud
    idx = frame.pool_index
    assert idx is not None

    snap0 = idx.workload_snapshot()
    store.apply_edit(root, mask_raw=[1])
    snap1 = idx.workload_snapshot()
    assert snap1[0] - snap0[0] == 1  # one visibility flip
    assert snap1[3] - snap0[3] == 1  # one bucket rebuilt
    # The rebuilt bucket holds point 1's bucket only (voxel 0 has 3 points,
    # bucket size ceil(sqrt(3)) == 2), never the whole voxel/cloud.
    assert 1 <= snap1[4] - snap0[4] <= idx.bucket_size_max

    # Two flips in two different voxels -> exactly two bucket rebuilds for
    # the batch, plus one sync flip to switch the index back to the root
    # branch (the previous edit left it on the sibling child view).
    edit2 = store.apply_edit(root, mask_raw=[1, 4])
    stats2 = edit2.index_stats
    assert stats2["visibility_flips"] == 2      # this batch's actual flips
    assert stats2["sync_flips"] == 1            # branch-switch catch-up
    assert stats2["bucket_recomputes"] == 3     # one per applied flip
    assert edit2.recomputed_voxels == 2         # only dirty voxels stored

    # No-op edit (already hidden) -> zero index work.
    masked = store.apply_edit(root, mask_raw=[1])
    snap4 = idx.workload_snapshot()
    noop = store.apply_edit(masked, mask_raw=[1])
    snap5 = idx.workload_snapshot()
    assert noop.changed_points == 0
    assert noop.index_stats["bucket_recomputes"] == 0
    assert snap5 == snap4


def test_delta_storage_scales_with_changes_not_cloud(store):
    # Big cloud: one voxel with many points + many singleton voxels.
    n = 2000
    ids = list(range(n))
    coords = [[0, 0, 0]] * n  # all same voxel, C=8
    feats = np.random.RandomState(0).randn(n, 8).tolist()
    frame, root = store.create_frame(ids, coords, feats)
    assert frame.num_voxels == 1
    child = store.apply_edit(root, mask_raw=[5])
    stats = child.delta_stats()
    assert stats["visibility_entries"] == 1
    assert stats["voxel_result_entries"] == 1
    assert stats["stored_max_values"] == 8
    # The child's own numpy resident delta is tiny vs the full feature matrix.
    assert child.values.nbytes + child.winner_pidx.nbytes <= 8 * 8 * 2 + 64


def test_many_views_chain_resolution(cloud):
    store, frame, root = cloud
    cur = root
    # Alternate masking/restoring id 1.
    for i in range(10):
        if i % 2 == 0:
            cur = store.apply_edit(cur, mask_raw=[1])
        else:
            cur = store.apply_edit(cur, restore_raw=[1])
    # Last iteration i=9 odd -> restore -> id1 winner again.
    assert winners(cur, 0) == [1, 2]
    # Root immutable.
    assert winners(root, 0) == [1, 2]


def test_duplicate_point_ids_rejected(store):
    with pytest.raises(APIError) as ei:
        store.create_frame([1, 1], [[0], [0]], [[1.0], [2.0]])
    assert ei.value.code == "DUPLICATE_POINT_ID"


def test_dimension_mismatches_rejected(store):
    with pytest.raises(APIError):
        store.create_frame([1, 2], [[0, 0]], [[1.0]])
    with pytest.raises(APIError):
        store.create_frame([1, 2], [[0], [1]], [[1.0, 2.0], [1.0]])


def test_grouped_pool_empty_input():
    vals, rows = grouped_max_pool(
        np.zeros((0, 3)), np.zeros(0, dtype=np.int64), 0, np.ones(0, dtype=bool)
    )
    assert vals.shape == (0, 3)
    assert rows.shape == (0, 3)


def test_view_does_not_retain_large_noop_request(cloud):
    store, frame, root = cloud
    once = store.apply_edit(root, mask_raw=[1])
    # Huge request, but every id is already hidden -> zero actual changes.
    huge = [1] * 100000
    child = store.apply_edit(once, mask_raw=huge)
    assert child.changed_points == 0
    assert child.vis_delta == {}
    # Request payloads must not become resident view state.
    assert not hasattr(child, "mask_requested")
    assert not hasattr(child, "restore_requested")
    # The view's own arrays carry no voxel slots when nothing changed.
    assert child.values.nbytes == 0
    assert child.winner_pidx.nbytes == 0


# --------------------------------------------------------------------------- #
# Sqrt-decomposition pool index: complexity guarantees
# --------------------------------------------------------------------------- #
def _dense_store(n=4096, c=3, seed=0):
    """One dense voxel with n points and c channels."""
    store = Store()
    ids = list(range(1, n + 1))
    coords = [[0, 0, 0]] * n
    feats = np.random.RandomState(seed).randn(n, c).tolist()
    frame, root = store.create_frame(ids, coords, feats)
    return store, frame, root


def test_single_flip_dense_voxel_costs_one_bucket():
    """One visibility flip -> one bucket rebuild -> O(C*sqrt(M)) work."""
    import math

    n, c = 4096, 3
    store, frame, root = _dense_store(n, c)
    child = store.apply_edit(root, mask_raw=[1234])
    stats = child.index_stats
    bound_rows = math.ceil(math.sqrt(n))
    assert stats["visibility_flips"] == 1
    assert stats["sync_flips"] == 0
    assert stats["bucket_recomputes"] == 1
    assert stats["bucket_rows_scanned"] <= bound_rows
    assert stats["channel_cell_updates"] == stats["bucket_rows_scanned"] * c
    assert stats["channel_cell_updates"] <= c * bound_rows
    # The old full-voxel recompute would have scanned n*c cells.
    assert stats["channel_cell_updates"] < n * c


def test_chained_edits_index_work_is_depth_independent():
    """Same-branch continuation: cost tracks the batch, not the depth."""
    n, c = 2048, 4
    store, frame, root = _dense_store(n, c, seed=1)
    cur = root
    for i in range(30):
        if i % 2 == 0:
            cur = store.apply_edit(cur, mask_raw=[7])
        else:
            cur = store.apply_edit(cur, restore_raw=[7])
        assert cur.depth == i + 1
        stats = cur.index_stats
        # Exactly one actual flip per edit, one bucket rebuild, no sync —
        # identical work at depth 1 and depth 30.
        assert stats["visibility_flips"] == 1
        assert stats["sync_flips"] == 0
        assert stats["bucket_recomputes"] == 1
        assert stats["branch_switched"] is False


def test_index_resident_space_is_linear():
    """The per-frame index occupies O(N*C) cells; views keep only deltas."""
    n, c = 2000, 8
    store, frame, root = _dense_store(n, c, seed=2)
    idx = frame.pool_index
    assert idx.resident_cells() <= 8 * n * c
    # Bucket count never exceeds N.
    assert idx.bucket_val.shape[0] <= n
    assert idx.bucket_size_max <= int(np.ceil(np.sqrt(n)))
    # A chain of edits does not grow the resident index.
    before = idx.resident_bytes()
    cur = root
    for i in range(6):
        cur = store.apply_edit(cur, mask_raw=[i + 1])
    assert idx.resident_bytes() == before
    # ...while each view still stores only its own delta.
    assert cur.values.shape == (1, c)
    assert len(cur.vis_delta) == 1


def test_rejected_edit_leaves_index_and_views_untouched(cloud):
    store, frame, root = cloud
    idx = frame.pool_index
    view_before = idx.view
    snap = idx.workload_snapshot()
    with pytest.raises(APIError) as ei:
        store.apply_edit(root, mask_raw=[1, 424242], restore_raw=[999])
    assert ei.value.code == "UNKNOWN_POINT_IDS"
    # Index not advanced, no flips applied, no view created.
    assert idx.view is view_before
    assert idx.workload_snapshot() == snap
    # Later valid edits see only the state left by valid requests.
    child = store.apply_edit(root, mask_raw=[1])
    assert winners(child, 0) == [2, 2]
    assert winners(root, 0) == [1, 2]


def test_two_branches_mask_same_winner_get_different_new_winners(cloud):
    """Interleaved branches: masking the same winner from different bases."""
    store, frame, root = cloud
    # Branch A: mask the channel-0 winner id 1 on the root view.
    branch_a = store.apply_edit(root, mask_raw=[1])
    # Branch B: first mask id 2, then (interleaved) the same winner id 1.
    branch_b1 = store.apply_edit(root, mask_raw=[2])
    # Interleave an edit on branch A's lineage before continuing branch B.
    branch_a2 = store.apply_edit(branch_a, restore_raw=[1])
    branch_b2 = store.apply_edit(branch_b1, mask_raw=[1])

    assert winners(branch_a, 0) == [2, 2]    # new winner after masking id1: id2
    assert winners(branch_b2, 0) == [3, 3]   # same mask, different base: id3
    assert winners(branch_a, 0) != winners(branch_b2, 0)
    # Interleaving never disturbed earlier views.
    assert winners(branch_a2, 0) == [1, 2]
    assert winners(branch_b1, 0) == [1, 3]
    assert winners(root, 0) == [1, 2]
    # The branch-switching edits report their sync work honestly.
    assert branch_b2.index_stats["branch_switched"] is True
    assert branch_b2.index_stats["sync_flips"] >= 1


def test_backward_on_old_view_after_indexed_edits(cloud):
    store, frame, root = cloud
    masked = store.apply_edit(root, mask_raw=[1])
    # Drive the index far away on other branches.
    store.apply_edit(root, mask_raw=[2])
    store.apply_edit(masked, mask_raw=[2, 3])
    res = store.backward(masked, {0: np.asarray([1.0, 2.0])})
    assert res["dense_gradients"][1] == [1.0, 2.0]  # old winner id2
    assert res["dense_gradients"][0] == [0.0, 0.0]


# --------------------------------------------------------------------------- #
# Randomized differential test vs. a brute-force reference
# --------------------------------------------------------------------------- #
def _brute_force_state(frame, view):
    """(values, winner_pidx) per voxel computed from scratch."""
    vis = view.resolve_visibility(set(range(frame.num_points)))
    out = {}
    for vidx in range(frame.num_voxels):
        vals, wins = [], []
        for c in range(frame.channels):
            best, bestp = None, -1
            for p in frame.members(vidx):
                p = int(p)
                if not vis[p]:
                    continue
                x = float(frame.features[p, c])
                if best is None or x > best:  # strict: first max = smallest id
                    best, bestp = x, p
            vals.append(best if best is not None else -np.inf)
            wins.append(bestp)
        out[vidx] = (vals, wins)
    return out


def _assert_view_matches_brute_force(frame, view):
    expected = _brute_force_state(frame, view)
    for vidx, (vals, wins) in expected.items():
        got_vals, got_wins, _ = view.get_voxel_state(vidx)
        assert [float(x) for x in got_vals] == vals
        assert [int(x) for x in got_wins] == wins


def test_randomized_interleaved_edits_match_brute_force():
    rng = np.random.RandomState(11)
    n, c = 320, 5
    # One dense voxel plus many small ones.
    coords = [[0, 0, 0]] * 150 + [list(x) for x in rng.randint(1, 40, size=(n - 150, 3))]
    ids = list(range(1, n + 1))
    feats = rng.randint(0, 50, size=(n, c)).astype(float)  # many ties
    store = Store()
    frame, root = store.create_frame(ids, coords, feats.tolist())

    views = [root]
    for step in range(80):
        base = views[rng.randint(len(views))]
        k = int(rng.randint(1, 7))
        batch = rng.choice(ids, size=k, replace=False).tolist()
        if rng.rand() < 0.5:
            child = store.apply_edit(base, mask_raw=batch)
        else:
            child = store.apply_edit(base, restore_raw=batch)
        views.append(child)
        _assert_view_matches_brute_force(frame, child)

    # Backward on a few old views routes to the winners of their own time.
    for view in (views[3], views[21], views[-1]):
        grads = {v: rng.randn(c) for v in (0, 5, 17)}
        res = store.backward(view, {v: g.copy() for v, g in grads.items()})
        dense = np.asarray(res["dense_gradients"])
        expected = np.zeros((n, c))
        state = _brute_force_state(frame, view)
        for v, g in grads.items():
            for ch in range(c):
                p = state[v][1][ch]
                if p >= 0:
                    expected[p, ch] += g[ch]
        np.testing.assert_allclose(dense, expected)
