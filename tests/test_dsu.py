import numpy as np
import pytest

from weeddet.dsu import DSU


def test_initial_state():
    d = DSU(5)
    assert d.count == 5
    assert [d.find(i) for i in range(5)] == [0, 1, 2, 3, 4]


def test_empty_and_negative():
    assert DSU(0).count == 0
    with pytest.raises(ValueError):
        DSU(-1)


def test_union_and_connected():
    d = DSU(6)
    assert d.union(0, 1) is True
    assert d.union(1, 2) is True
    assert d.union(0, 2) is False  # уже в одном множестве
    assert d.connected(0, 2)
    assert not d.connected(0, 3)
    assert d.count == 4
    d.union(3, 4)
    d.union(2, 4)
    assert d.connected(0, 3)
    assert d.count == 2  # {0,1,2,3,4} и {5}


def test_matches_naive_partition_on_random_unions():
    # эталон: наивное слияние меток за O(n) на операцию
    rng = np.random.default_rng(5)
    n = 200
    label = list(range(n))
    d = DSU(n)
    for a, b in rng.integers(0, n, size=(300, 2)):
        a, b = int(a), int(b)
        d.union(a, b)
        la, lb = label[a], label[b]
        if la != lb:
            label = [la if x == lb else x for x in label]
    assert d.count == len(set(label))
    for i in range(n):
        for j in (0, 17, 99, 150):
            assert d.connected(i, j) == (label[i] == label[j])


def test_path_compression_flattens_chain():
    d = DSU(50)
    d.parent = [min(i + 1, 49) for i in range(50)]   # длинная цепочка 0 -> 1 -> ... -> 49
    assert d.find(0) == 49
    assert all(d.parent[i] == 49 for i in range(50))  # весь путь сжат до корня


def test_deep_chain_is_not_recursive():
    n = 100_000
    d = DSU(n)
    d.parent = [min(i + 1, n - 1) for i in range(n)]  # цепочка длиной 100000
    assert d.find(0) == n - 1                         # рекурсивный find упал бы


def test_rank_keeps_trees_shallow():
    d = DSU(1024)
    for i in range(1023):
        d.union(i, i + 1)
    assert max(d.rank) <= 10  # ранг не больше log2(1024)
