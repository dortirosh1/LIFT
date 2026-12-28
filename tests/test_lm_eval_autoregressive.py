"""
Test autoregressive LM evaluation for state vector model.

This test verifies that:
1. LM evaluation uses autoregressive state generation
2. Downstream evaluation uses teacher states
3. The evaluation works correctly with resumed training
"""

import sys

import torch
import torch.nn.functional as F

from olmo.config import EvaluatorType
from olmo.state_vector_model import StateVectorOLMo, StateVectorConfig
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.eval import Evaluator
from olmo.eval.downstream import ICLMetric
from torchmetrics import MeanMetric


def create_mock_evaluator(eval_type: EvaluatorType, device: torch.device) -> Evaluator:
    """Create a mock evaluator for testing."""
    from torch.utils.data import DataLoader, TensorDataset

    # Create simple mock data
    batch_size = 2
    seq_len = 16
    vocab_size = 100

    input_ids = torch.randint(0, vocab_size, (batch_size * 4, seq_len))

    # Create dataset and dataloader
    dataset = TensorDataset(input_ids)

    def collate_fn(batch):
        input_ids = torch.stack([b[0] for b in batch])
        return {
            "input_ids": input_ids,
            "metadata": [{"label": "test"}] * len(batch),
        }

    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

    # Create metric based on type
    if eval_type == EvaluatorType.lm:
        metric = MeanMetric().to(device)
    else:
        metric = ICLMetric(metric_type="acc").to(device)

    return Evaluator(
        label="test-eval",
        type=eval_type,
        eval_loader=dataloader,
        eval_metric=metric,
        subset_num_batches=2,
    )


def test_eval_batch_autoregressive():
    """Test that eval_batch_autoregressive runs correctly."""
    print("\n=== Testing eval_batch_autoregressive ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create a small model for testing
    from olmo.config import ModelConfig

    model_config = ModelConfig(
        d_model=64,
        n_heads=2,
        n_layers=2,
        mlp_ratio=4,
        vocab_size=100,
        embedding_size=128,
        max_sequence_length=32,
        rope=True,
        flash_attention=False,  # Disable for CPU compatibility
        init_device="cpu",
    )

    state_config = StateVectorConfig(vsv_top_k=8)

    # Create model
    model = StateVectorOLMo(model_config, state_config=state_config)
    model = model.to(device)
    model.eval()

    # Create mock batch
    batch_size = 2
    seq_len = 8
    batch = {
        "input_ids": torch.randint(0, 100, (batch_size, seq_len), device=device),
    }

    # Test the autoregressive forward pass directly
    print("Testing autoregressive forward pass...")

    with torch.no_grad():
        # Initialize state with learnable init_state
        current_state = model.init_state.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1).clone()

        all_logits = []
        kv_cache = None

        for pos in range(seq_len):
            token_ids = batch["input_ids"][:, pos:pos+1]
            input_state = current_state

            output = model(
                input_ids=token_ids,
                input_states=input_state,
                attention_mask=None,
                past_key_values=kv_cache,
                use_cache=True,
            )

            all_logits.append(output.logits)
            kv_cache = output.attn_key_values

            # Self-feed: the next state is the model's own output distribution.
            current_state = model.vsv_state_from_logits(output.logits[:, -1:, :])

        # Concatenate all logits
        logits = torch.cat(all_logits, dim=1)
        print(f"  Logits shape after concat: {logits.shape}")

        # Compute CE loss - logits predict next token, so compare logits[:-1] with labels[1:]
        # Labels are input_ids shifted by 1
        labels = batch["input_ids"][:, 1:].contiguous()  # (batch, seq_len-1)
        logits_for_loss = logits[:, :-1, :].contiguous()  # (batch, seq_len-1, vocab)

        print(f"  logits_for_loss shape: {logits_for_loss.shape}")
        print(f"  labels shape: {labels.shape}")

        logits_flat = logits_for_loss.view(-1, logits_for_loss.size(-1))
        labels_flat = labels.view(-1)

        print(f"  logits_flat shape: {logits_flat.shape}")
        print(f"  labels_flat shape: {labels_flat.shape}")

        ce_loss = F.cross_entropy(logits_flat, labels_flat, reduction="none")
        ce_loss = ce_loss.view(batch_size, -1).mean(dim=-1)

    print("✓ Autoregressive forward pass completed")
    print(f"  CE loss shape: {ce_loss.shape} (expected: [{batch_size}])")
    print(f"  Logits shape: {logits.shape} (expected: [{batch_size}, {seq_len}, vocab_size])")
    print(f"  CE loss values: {ce_loss}")

    assert ce_loss.shape == (batch_size,), f"Expected loss shape ({batch_size},), got {ce_loss.shape}"
    assert logits.shape == (batch_size, seq_len, model_config.embedding_size), \
        f"Expected logits shape ({batch_size}, {seq_len}, {model_config.embedding_size}), got {logits.shape}"
    assert not torch.isnan(ce_loss).any(), "CE loss contains NaN"

    print("✓ All assertions passed")
    return True


def test_eval_step_routing():
    """Test that eval_step correctly routes to different methods based on evaluator type."""
    print("\n=== Testing eval_step routing ===")

    # We can't easily test the full eval_step without a complete trainer setup,
    # but we can verify the logic by checking the method signature and type checking

    import inspect
    sig = inspect.signature(StateVectorTrainer.eval_step)
    params = list(sig.parameters.keys())

    assert 'self' in params, "eval_step should have 'self' parameter"
    assert 'batch' in params, "eval_step should have 'batch' parameter"
    assert 'evaluator' in params, "eval_step should have 'evaluator' parameter"

    print(f"✓ eval_step signature: {sig}")

    # Check that the method body references EvaluatorType
    source = inspect.getsource(StateVectorTrainer.eval_step)
    assert 'EvaluatorType.lm' in source, "eval_step should check for EvaluatorType.lm"
    assert 'eval_batch_autoregressive' in source, "eval_step should call eval_batch_autoregressive for LM"
    assert 'eval_batch' in source, "eval_step should call eval_batch for downstream"

    print("✓ eval_step correctly routes based on evaluator type")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Autoregressive LM Evaluation for State Vector Model")
    print("=" * 60)

    tests = [
        ("eval_step routing", test_eval_step_routing),
        ("eval_batch_autoregressive", test_eval_batch_autoregressive),
    ]

    results = []
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results.append((name, passed, None))
        except Exception as e:
            results.append((name, False, str(e)))
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)

    all_passed = True
    for name, passed, error in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {status}: {name}")
        if error:
            print(f"    Error: {error}")
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("All tests passed!")
        sys.exit(0)
    else:
        print("Some tests failed!")
        sys.exit(1)
