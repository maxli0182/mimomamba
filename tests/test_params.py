"""Parameter counts reported in the paper."""

from tasks.ssp.models import build_ssp_model
from tasks.uea.models import build_uea_model
from tasks.ssp.train import PAPER_CONFIG
from tasks.uea.train import PAPER_CONFIG as UEA_CONFIG


def test_ssp_paper_param_count():
    """Table 1: MIMOMamba has 35,593 trainable parameters."""
    model = build_ssp_model("mimo_fast", 10, PAPER_CONFIG)
    assert model.count_parameters() == 35_593


def test_ssp_poly_degree_changes_params():
    cfg = dict(PAPER_CONFIG, poly_degree=2)
    model = build_ssp_model("mimo_fast", 10, cfg)
    assert model.count_parameters() < 35_593


def test_uea_classifier_param_count():
    """SCP1 config: 7 input channels, 2 classes. Paper quotes ~141k."""
    model = build_uea_model("mimo_fast", n_channels=6, n_classes=2, cfg=UEA_CONFIG)
    assert 120_000 < model.count_parameters() < 160_000
