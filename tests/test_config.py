from src.config import Config, load_config, to_dict


def test_base_config_loads_defaults():
    cfg = load_config("config/config.yaml")
    assert cfg.model.backbone == "resnet18"
    assert cfg.train.epochs == 3
    assert cfg.data.batch_size == 64


def test_experiment_override_merges_over_base():
    cfg = load_config("config/config.yaml", experiment="resnet50")
    # overridden value
    assert cfg.model.backbone == "resnet50"
    # untouched base values still present
    assert cfg.model.num_classes == 10
    assert cfg.train.epochs == 3


def test_to_dict_returns_plain_nested_dict():
    cfg = load_config("config/config.yaml")
    assert isinstance(cfg, Config)
    plain = to_dict(cfg)
    assert type(plain) is dict
    assert type(plain["model"]) is dict
    assert plain["model"]["backbone"] == "resnet18"
