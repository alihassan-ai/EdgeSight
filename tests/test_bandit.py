"""Test Thompson sampling bandit."""
import tempfile
from tier1_node.bandit import ThompsonBandit

def test_bandit_selection():
    """Test bandit selection and update."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        creatives = ["coffee", "phone", "sneaker", "food"]
        bandit = ThompsonBandit(creatives, f.name, alpha_prior=1.0, beta_prior=1.0)

        # Select
        selected, ctx = bandit.select(crowd_count=2, hour=14)
        assert selected in creatives
        assert "1-2" in ctx
        assert "afternoon" in ctx

        # Update with reward
        bandit.update(selected, ctx, reward=1)

        # Check posterior updated
        key = (selected, ctx)
        alpha, beta = bandit.posteriors[key]
        assert alpha == 2.0  # 1.0 prior + 1 reward
        assert beta == 1.0  # unchanged

        # Update with no reward
        bandit.update(selected, ctx, reward=0)
        alpha, beta = bandit.posteriors[key]
        assert alpha == 2.0
        assert beta == 2.0  # 1.0 prior + 1 no-reward

def test_context_buckets():
    """Test context bucketing."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        creatives = ["coffee", "phone"]
        bandit = ThompsonBandit(creatives, f.name)

        _, ctx1 = bandit.select(crowd_count=0, hour=8)
        assert "0_morning" in ctx1

        _, ctx2 = bandit.select(crowd_count=5, hour=20)
        assert "3+_evening" in ctx2
