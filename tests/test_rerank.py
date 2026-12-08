"""Reranker: pinned-model verification (no network) and one smoke test with the real model."""

from pathlib import Path

import pytest

from app import rerank, reranker_model


# ---------------------------------------------------------------- pinned download
def fake_hub(content: bytes):
    """Stands in for hf_hub_download: writes `content` for every requested file."""
    def download(repo, filename, revision, local_dir):
        assert (repo, revision) == (reranker_model.REPO, reranker_model.REVISION)   # pinned
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)
    return download


def test_fetch_rejects_weights_with_the_wrong_sha256(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hub(b"tampered weights"))

    with pytest.raises(RuntimeError, match="Refusing to use it"):
        reranker_model.fetch(tmp_path)
    assert not (tmp_path / reranker_model.ONNX_FILE).exists()    # not left behind
    assert not reranker_model.is_complete(tmp_path)


def test_fetch_accepts_weights_with_the_pinned_sha256(tmp_path, monkeypatch):
    import hashlib
    import huggingface_hub
    content = b"pretend weights"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hub(content))
    monkeypatch.setattr(reranker_model, "ONNX_SHA256", hashlib.sha256(content).hexdigest())

    assert reranker_model.fetch(tmp_path) == tmp_path
    assert reranker_model.is_complete(tmp_path)


# ---------------------------------------------------------------- real model (smoke test)
@pytest.fixture(scope="module")
def real_reranker():
    """Loads the pinned model (downloads ~91 MB once into models/ if missing)."""
    try:
        rerank.get_reranker()
    except Exception as e:                      # offline and not downloaded yet
        pytest.skip(f"reranker model not available: {e}")


def test_real_reranker_prefers_the_relevant_chunk(real_reranker):
    question = "How many days of casual leave do I get per year?"
    relevant, unrelated = rerank.rerank(question, [
        "Casual leave: employees get 8 days of casual leave per calendar year.",
        "Laptops are refreshed every four years by IT support."])
    assert relevant > 0 > unrelated


def test_long_chunks_are_cut_to_the_model_limit(real_reranker):
    assert rerank.max_tokens() == rerank.MAX_TOKENS == 512
    (score,) = rerank.rerank("leave", ["word " * 3000])   # ~3000 tokens: no error
    assert isinstance(score, float)


def test_empty_input_needs_no_model_call():
    assert rerank.rerank("anything", []) == []


def test_threads_setting_reaches_onnx_runtime(real_reranker):
    session_options = rerank.get_reranker().model.model.get_session_options()
    assert session_options.intra_op_num_threads == rerank.THREADS == 1    # default


def test_batches_of_8_give_the_same_scores_in_the_same_order(real_reranker):
    """20 texts = batches of 8, 8, 4: scores must match one batch of 20, text for text."""
    texts = [f"Policy {n}: employees get {n} days of casual leave per year." for n in range(20)]
    texts[13] = "Laptops are refreshed every four years by IT support."
    assert rerank.BATCH_SIZE == 8
    batched = rerank.rerank("How many casual leave days?", texts)
    one_batch = [float(s) for s in rerank.get_reranker().rerank(
        "How many casual leave days?", texts, batch_size=64)]
    assert batched == pytest.approx(one_batch, abs=1e-4)
    assert min(batched) == batched[13]           # the unrelated text kept its position
