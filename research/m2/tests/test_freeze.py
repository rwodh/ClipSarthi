"""Unit tests for the pure parts of the P1 freeze. Synthetic data only."""
import collections
import random

from research.m2.freeze import (
    assign_folds, leakage_passed, leakage_report, merge_groups, parse_muse_name,
    pick_asr_dev, repair_banglamuse, token_multiset_key,
)


# ------------------------------------------------------------ file names
def test_parse_muse_name_variants():
    assert parse_muse_name("0003_m1.mp3") == (3, "m1", 0, "mp3")
    assert parse_muse_name("0003_m1(2).mp3") == (3, "m1", 2, "mp3")
    assert parse_muse_name("590_m2.mp3") == (590, "m2", 0, "mp3")        # unpadded
    assert parse_muse_name("00100_m1.mp3") == (100, "m1", 0, "mp3")      # five digits
    assert parse_muse_name("0747_f1.ogg") == (747, "f1", 0, "ogg")
    assert parse_muse_name("notes.txt") is None
    assert parse_muse_name("0003_x9.mp3") is None


# ---------------------------------------------------------------- repair
def _f(name, sha):
    return {"name": f"Voice_folder/x/{name}", "sha256": sha}


def _by_name(actions):
    return {a["name"].rsplit("/", 1)[-1]: a["action"] for a in actions}


def test_repair_drops_identical_copies_and_keeps_the_plain_name():
    acts = _by_name(repair_banglamuse([
        _f("0004_m1(2).mp3", "A"), _f("0004_m1.mp3", "A"), _f("0004_m1(1).mp3", "A"),
        _f("00100_m1.mp3", "B"), _f("0100_m1.mp3", "B"),
    ]))
    assert acts == {
        "0004_m1.mp3": "keep", "0004_m1(1).mp3": "drop_duplicate_copy",
        "0004_m1(2).mp3": "drop_duplicate_copy",
        "0100_m1.mp3": "keep", "00100_m1.mp3": "drop_duplicate_copy",
    }


def test_repair_keeps_a_copy_when_the_plain_name_is_absent():
    acts = _by_name(repair_banglamuse([_f("0003_m1(2).mp3", "A"), _f("0003_m1(1).mp3", "A")]))
    assert acts == {"0003_m1(1).mp3": "keep", "0003_m1(2).mp3": "drop_duplicate_copy"}


def test_repair_excludes_same_audio_under_two_sentences():
    acts = _by_name(repair_banglamuse([
        _f("0225_m2.mp3", "A"), _f("0226_m2.mp3", "A"), _f("0227_m2.mp3", "C"),
    ]))
    assert acts == {"0225_m2.mp3": "exclude_ambiguous", "0226_m2.mp3": "exclude_ambiguous",
                    "0227_m2.mp3": "keep"}


def test_repair_excludes_conflicting_audio_in_one_slot_and_unparsed_names():
    acts = _by_name(repair_banglamuse([
        _f("0009_f1.mp3", "A"), _f("0009_f1(1).mp3", "B"), _f("readme.mp3", "Z"),
    ]))
    assert acts == {"0009_f1.mp3": "exclude_slot_conflict", "0009_f1(1).mp3": "exclude_slot_conflict",
                    "readme.mp3": "exclude_unparsed"}


def test_repair_accounts_for_every_file_once():
    files = [_f(f"{n:04d}_{s}.mp3", f"{n}{s}") for n in range(1, 30) for s in ("f1", "m1")]
    files += [_f("0005_m1(1).mp3", "5m1")]
    acts = repair_banglamuse(files)
    assert sorted(a["name"] for a in acts) == sorted(f["name"] for f in files)
    assert collections.Counter(a["action"] for a in acts) == {"keep": 58, "drop_duplicate_copy": 1}


# ---------------------------------------------------------------- groups
def test_token_multiset_ignores_order_and_punctuation():
    assert token_multiset_key("আমি ভাত খাই।") == token_multiset_key("ভাত আমি খাই")
    assert token_multiset_key("আমি ভাত খাই") != token_multiset_key("আমি ভাত খাই না")
    assert token_multiset_key("ভাত ভাত খাই") != token_multiset_key("ভাত খাই")


def test_merge_groups_names_the_group_after_the_smallest_id():
    g = merge_groups([("s2", "ভাত আমি খাই"), ("s1", "আমি ভাত খাই।"), ("s3", "আমি যাই")])
    assert g == {"s1": "s1", "s2": "s1", "s3": "s3"}


# ----------------------------------------------------------------- folds
def _groups(n_pos=103, n_neg=97):
    return [(f"g{i:03d}", "pos") for i in range(n_pos)] + [(f"h{i:03d}", "neg") for i in range(n_neg)]


def test_folds_are_deterministic_and_order_independent():
    groups = _groups()
    a = assign_folds(groups, "d")
    shuffled = groups[:]
    random.Random(1).shuffle(shuffled)
    assert assign_folds(shuffled, "d") == a
    assert assign_folds(groups, "other") != a           # dataset name is part of the hash
    assert assign_folds(groups, "d", seed="x") != a


def test_folds_are_stratified_and_balanced():
    groups = _groups()
    folds = assign_folds(groups, "d")
    label = dict(groups)
    sizes = collections.Counter(folds.values())
    assert set(sizes) == {0, 1, 2, 3, 4}
    assert max(sizes.values()) - min(sizes.values()) <= 1
    for lab in ("pos", "neg"):
        per = collections.Counter(f for g, f in folds.items() if label[g] == lab)
        assert max(per.values()) - min(per.values()) <= 1


def test_asr_dev_is_proportional_and_deterministic():
    groups = _groups(150, 50)
    dev = pick_asr_dev(groups, "d", n_dev=20)
    assert len(dev) == 20
    assert collections.Counter(dict(groups)[g] for g in dev) == {"pos": 15, "neg": 5}
    assert pick_asr_dev(list(reversed(groups)), "d", n_dev=20) == dev
    assert len(pick_asr_dev(groups[:5], "d", n_dev=20)) == 5


# --------------------------------------------------------------- leakage
def _toy(fold_b=0):
    sentences = [
        {"sentence_id": "s1", "group_id": "g1", "label": "pos", "text": "আমি ভাত খাই", "fold": 0},
        {"sentence_id": "s2", "group_id": "g1", "label": "pos", "text": "ভাত আমি খাই", "fold": fold_b},
        {"sentence_id": "s3", "group_id": "g3", "label": "neg", "text": "সে বাড়ি যায় না", "fold": 1},
    ]
    recordings = [{"recording_id": f"r{i}", "group_id": s["group_id"], "fold": s["fold"],
                   "speaker_id": "a"} for i, s in enumerate(sentences)]
    return sentences, recordings


def test_leakage_report_passes_on_clean_folds():
    rep = leakage_report(*_toy(), n_folds=2)
    assert leakage_passed(rep)
    assert rep["per_fold"][0]["groups"] == 1 and rep["per_fold"][0]["recordings"] == 2


def test_leakage_report_catches_a_group_split_across_folds():
    rep = leakage_report(*_toy(fold_b=1), n_folds=2)
    assert not leakage_passed(rep)
    assert rep["checks"]["groups_in_more_than_one_fold"] == 1
    assert rep["checks"]["token_multiset_shared_across_folds"] == 1


def test_leakage_report_catches_same_text_in_two_groups_and_folds():
    sentences, recordings = _toy()
    sentences.append({"sentence_id": "s4", "group_id": "g4", "label": "neg",
                      "text": "সে বাড়ি যায় না।", "fold": 0})
    rep = leakage_report(sentences, recordings, n_folds=2)
    assert rep["checks"]["strict_text_shared_across_folds"] == 1
    assert not leakage_passed(rep)


def test_leakage_report_catches_a_recording_in_the_wrong_fold():
    sentences, recordings = _toy()
    recordings[2]["fold"] = 0
    rep = leakage_report(sentences, recordings, n_folds=2)
    assert rep["checks"]["recordings_whose_fold_differs_from_group"] == 1


def test_near_duplicates_are_reported_but_do_not_fail_the_check():
    sentences = [
        {"sentence_id": "a", "group_id": "ga", "label": "pos", "text": "এক দুই তিন চার পাঁচ", "fold": 0},
        {"sentence_id": "b", "group_id": "gb", "label": "neg", "text": "এক দুই তিন চার ছয়", "fold": 1},
    ]
    rep = leakage_report(sentences, [], n_folds=2)
    nd = rep["near_duplicates"]
    assert nd["pairs"] == 0                              # jaccard 4/6 is below 0.7
    sentences[1]["text"] = "এক দুই তিন চার পাঁচ ছয়"      # jaccard 5/6
    nd = leakage_report(sentences, [], n_folds=2)["near_duplicates"]
    assert (nd["pairs"], nd["pairs_in_different_folds"], nd["pairs_with_opposite_labels"]) == (1, 1, 1)
    assert leakage_passed(leakage_report(sentences, [], n_folds=2))


# ------------------------------------------------- reported-test and subsets
def test_reported_test_excludes_asr_dev_and_clean_subset_is_fleurs_dev_and_test():
    from research.m2.freeze import is_clean_subset, is_reported_test

    assert is_reported_test({"asr_dev": 0}) and is_reported_test({"asr_dev": "0"})
    assert not is_reported_test({"asr_dev": 1}) and not is_reported_test({"asr_dev": "1"})
    assert is_clean_subset({"dataset": "sib_fleurs_bn", "fleurs_split": "dev"})
    assert is_clean_subset({"dataset": "sib_fleurs_bn", "fleurs_split": "test"})
    assert not is_clean_subset({"dataset": "sib_fleurs_bn", "fleurs_split": "train"})
    assert not is_clean_subset({"dataset": "banglamuse", "fleurs_split": ""})


def test_near_duplicate_groups_are_connected_components():
    from research.m2.freeze import near_duplicate_groups

    sentences = [{"sentence_id": f"s{i}", "group_id": g}
                 for i, g in enumerate(["g0", "g1", "g1", "g3", "g4", "g5"])]
    pairs = [{"a": "s0", "b": "s1"}, {"a": "s2", "b": "s3"}]        # chains s0-s1=s2-s3
    nd = near_duplicate_groups(sentences, pairs)
    assert nd == {"s0": "s0", "s1": "s0", "s2": "s0", "s3": "s0", "s4": "s4", "s5": "s5"}
    assert near_duplicate_groups(sentences, []) == {
        "s0": "s0", "s1": "s1", "s2": "s1", "s3": "s3", "s4": "s4", "s5": "s5"}
