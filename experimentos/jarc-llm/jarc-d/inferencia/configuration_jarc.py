from transformers import PretrainedConfig
class JarcConfig(PretrainedConfig):
    model_type = "jarc-hybrid"
    def __init__(self, architecture_config=None, **kwargs):
        super().__init__(**kwargs)
        self.architecture_config = architecture_config or {}
