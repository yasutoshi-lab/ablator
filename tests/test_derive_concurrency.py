"""Issue #399: the path that measures no trial does not hand the harness the first step of the concurrency ladder."""

from ablator import backend as b

G = b.GIB


def test_the_unmeasured_path_names_no_concurrency():
    snap = {"gpus": [{"index": 0, "free_bytes": 46 * G, "total_bytes": 48 * G, "headroom_bytes": 48 * G // 20}],
            "ram_available_bytes": 100 * G}
    chosen = b.derive_settings("vllm", "x", 512, snapshot=snap, size=16 * G)["chosen"]
    assert chosen["max_num_seqs"] is None and chosen["max_num_batched_tokens"] is None
    args = b.model_args_for(chosen, "x").split(",")
    assert not any(part.startswith(("max_num_seqs=", "max_num_batched_tokens=")) for part in args)
    # The settings the environment decided stay: the context and the memory fraction.
    assert "max_model_len=" + str(chosen["max_model_len"]) in args
    assert any(part.startswith("gpu_memory_utilization=") for part in args)
