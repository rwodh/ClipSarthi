import random

from research.eval.data import select_ids

IDS = [f"{s}-{c}-{u:04d}" for s in (19, 26, 84) for c in (100, 200) for u in range(20)]


def test_same_result_in_any_order():
    shuffled = IDS[:]
    random.Random(1).shuffle(shuffled)
    assert select_ids(IDS, 10) == select_ids(shuffled, 10)


def test_prefix_consistent_across_n():
    assert select_ids(IDS, 25)[:10] == select_ids(IDS, 10)


def test_n_larger_than_input_and_duplicates():
    assert len(select_ids(IDS + IDS, 1000)) == len(IDS)


def test_known_hash_order_first_item():
    import hashlib

    first = min(IDS, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    assert select_ids(IDS, 1) == [first]
