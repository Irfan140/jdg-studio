"""Validate experiment inputs before accessing the dataset or GPU."""
from typing import Annotated, Literal

from pydantic import (BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt,
                      PositiveFloat, PositiveInt, StringConstraints, field_validator,
                      model_validator)

Text = Annotated[str, StringConstraints(pattern=r"\S")]
Commit = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
Choices = Annotated[list[PositiveInt], Field(min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              hide_input_in_errors=True)


class Data(Settings):
    source: Literal["local", "huggingface"] = "local"
    root: Text | None = None
    repository: Text | None = None
    revision: Text | None = None
    resolution: Annotated[PositiveInt, Field(multiple_of=8)]
    validation_fraction: Annotated[float, Field(gt=0, lt=1)]
    workers: NonNegativeInt

    @model_validator(mode="after")
    def check_source(self):
        if self.source == "local" and not self.root:
            raise ValueError("local data requires root or --data")
        if self.source == "huggingface" and not (self.repository and self.revision):
            raise ValueError("Hugging Face data requires repository and revision")
        return self


class Model(Settings):
    base: Text
    revision: Commit
    rank: PositiveInt
    alpha: PositiveInt | None = None
    targets: list[Text] = Field(min_length=1)
    gradient_checkpointing: bool

    @field_validator("alpha")
    @classmethod
    def explicit_alpha(cls, value):
        if value is None:
            raise ValueError("omit alpha to use rank")
        return value


class Tracking(Settings):
    enabled: bool
    experiment_name: Text


class Tuning(Settings):
    trials: PositiveInt
    steps: PositiveInt
    ranks: Choices
    alpha_ratios: list[PositiveFloat] = Field(min_length=1)
    accumulation: Choices
    validate_every: PositiveInt
    min_lr: PositiveFloat
    max_lr: PositiveFloat

    @model_validator(mode="after")
    def check_search(self):
        if self.min_lr > self.max_lr:
            raise ValueError("min_lr cannot exceed max_lr")
        for rank in self.ranks:
            for ratio in self.alpha_ratios:
                if not (rank * ratio).is_integer():
                    raise ValueError(f"rank {rank} times alpha ratio {ratio} must be integral")
        return self


class Selection(Settings):
    enabled: bool
    model: Text
    revision: Commit
    strength: NonNegativeFloat
    loss_weight: NonNegativeFloat
    seeds: list[Seed] = Field(min_length=1)
    prompts: list[Text] = Field(min_length=2)

    @field_validator("prompts")
    @classmethod
    def distinct(cls, prompts):
        if len(set(prompts)) != len(prompts):
            raise ValueError("selection prompts must be distinct")
        return prompts


class Evaluation(Settings):
    steps: PositiveInt
    guidance: NonNegativeFloat
    prompts: list[Text] = Field(min_length=1)
    strength: NonNegativeFloat = 1.0


class Parameters(Settings):
    rank: PositiveInt
    alpha: PositiveInt
    gradient_accumulation: PositiveInt
    learning_rate: PositiveFloat
    trial: NonNegativeInt | None = None
    screening_step: PositiveInt | None = None


class Experiment(Settings):
    data_config: Text
    config_path: Text = Field(alias="model_config")
    data: Data
    model: Model
    seed: Seed
    batch_size: PositiveInt
    gradient_accumulation: PositiveInt
    learning_rate: PositiveFloat
    max_steps: PositiveInt
    max_grad_norm: PositiveFloat
    checkpoint_every: PositiveInt
    log_every: PositiveInt
    validate_every: PositiveInt
    validation_images: PositiveInt
    output_dir: Text
    mlflow: Tracking
    tuning: Tuning
    selection: Selection
    evaluation: Evaluation
