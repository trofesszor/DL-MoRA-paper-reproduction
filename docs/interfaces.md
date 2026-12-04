# INTERFACES.md
# MoRA – Team Interface Specification

**Project:** Independent Reproduction of MoRA: Missing Modality Low-Rank Adaptation for Visual Recognition  
**Version:** 1.0  
**Status:** Proposed team contract  
**Date:** 2026-12-04

---

# 1. Purpose

This document defines the public interfaces and communication contracts between the three project components.

The purpose is to allow all team members to implement their assigned components independently while ensuring compatibility during integration.

This document specifies:

- Public functions and classes.
- Input and output structures.
- Data types and tensor dimensions.
- Configuration objects.
- Component responsibilities.
- Integration requirements.

It does not specify internal implementation details.

## 2. Component Ownership

| Component | Owner | Responsibility |
|---|---|---|
| Data | Kristóf Polányi | Dataset loading, preprocessing, missing-modality handling and batching |
| Model | Kristóf Somogyi | CLIP backbone, MoRA implementation and classification head |
| Training & Evaluation | Gergely Köves | Optimization, validation, testing, metrics and checkpoint management |

### Component dependencies

```text
             DATA COMPONENT
                   |
                   | MultimodalBatch
                   v
             MODEL COMPONENT
                   |
                   | ModelOutput
                   v
        TRAINING & EVALUATION
                   |
                   | TrainingResult
                   v
             EXPERIMENT RESULTS
```

The main project entry point is responsible for connecting these components using their public interfaces.

---

# 3. Shared Data Structures

The following structures are shared between components.

They must be defined in a common module and must not be independently reimplemented by individual team members.

## 3.1 MultimodalBatch

**Defined by:** Kristóf Polányi  
**Used by:** Kristóf Somogyi and Gergely Köves

Every DataLoader must return batches compatible with this structure.

```python
from dataclasses import dataclass
import torch


@dataclass
class MultimodalBatch:
    sample_ids: list[str]

    pixel_values: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor

    labels: torch.Tensor

    image_available: torch.Tensor
    text_available: torch.Tensor
```

### Field specification

| Field | Type | Shape | Description |
|---|---|---|---|
| `sample_ids` | `list[str]` | B | Unique sample identifiers |
| `pixel_values` | `Tensor` | `[B, 3, H, W]` | Preprocessed images |
| `input_ids` | `Tensor` | `[B, L]` | Tokenized text |
| `attention_mask` | `Tensor` | `[B, L]` | Text attention mask |
| `labels` | `Tensor` | Dataset-dependent | Ground-truth labels |
| `image_available` | `Tensor[bool]` | `[B]` | Image availability |
| `text_available` | `Tensor[bool]` | `[B]` | Text availability |

Where:

- `B` = batch size
- `H`, `W` = image dimensions
- `L` = token sequence length

### Requirements

1. All tensors in a batch must have compatible batch dimensions.
2. Availability masks must use boolean values.
3. `True` means the modality is available.
4. `False` means the modality is missing.
5. Missing modalities must be represented using the agreed paper-compatible input representation.
6. Availability masks must always be provided, including when both modalities are present.
7. Labels must retain the correct representation for the selected dataset.
8. Sample identifiers must remain associated with their corresponding labels and predictions.

**Important:** The exact representation of missing images and missing text must follow the paper and reference implementation. The availability masks are explicit interface metadata; they must not replace any missing-modality mechanism required by MoRA.

## 3.2 ModelOutput

**Defined by:** Kristóf Somogyi  
**Used by:** Gergely Köves

```python
from dataclasses import dataclass
import torch


@dataclass
class ModelOutput:
    logits: torch.Tensor
```

### Requirements

- `logits` must contain raw model outputs.
- The model must not apply final class selection using `argmax`.
- The output must preserve the batch dimension.
- The output must be compatible with the dataset-specific loss function.

Expected output shapes:

| Dataset | Expected shape |
|---|---|
| Food-101 | `[B, 101]` |
| Hateful Memes | `[B, 2]` or `[B, 1]`, according to the agreed classification formulation |
| MM-IMDb | `[B, C]`, where C is the number of labels |

The exact Hateful Memes output representation and MM-IMDb label dimension must be documented before integration.

---

# 4. Data Interface

**Provider:** Kristóf Polányi  
**Consumers:** Kristóf Somogyi and Gergely Köves

## 4.1 Responsibility

The Data component is responsible for:

- Loading the selected datasets.
- Dataset-specific preprocessing.
- Train, validation and test splits.
- Missing-modality sample preparation.
- Image preprocessing and text tokenization.
- Creating DataLoaders.
- Returning batches compatible with `MultimodalBatch`.

## 4.2 Public configuration

```python
from dataclasses import dataclass


@dataclass
class DataConfig:
    dataset_name: str
    data_dir: str

    batch_size: int
    num_workers: int

    seed: int

    missing_modality_config: dict

    image_size: int
    max_text_length: int
```

The configuration must contain all parameters required to reproduce the selected dataset and its missing-modality setup.

Dataset-specific parameters may be added when required.

## 4.3 Public function

```python
def create_dataloaders(
    config: DataConfig
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates the training, validation and test DataLoaders.

    Returns:
        train_loader
        val_loader
        test_loader
    """
```

The returned loaders must produce `MultimodalBatch` instances.

## 4.4 Requirements

- All three DataLoaders must follow the same batch structure.
- Train, validation and test splits must remain separate.
- Random seeds must be controllable.
- Missing-modality distributions must be reproducible.
- Dataset-specific label representations must be documented.
- Image preprocessing and tokenization must be compatible with the selected CLIP checkpoint.
- No test-set information may leak into training or validation.

## 4.5 Data Interface acceptance criteria

The interface is considered complete when:

1. All selected datasets can be loaded.
2. Each DataLoader returns a valid `MultimodalBatch`.
3. Tensor dimensions are consistent.
4. Missing-modality masks are correct.
5. Labels match the selected dataset's task.
6. The same configuration and seed reproduce the same split and missing-modality assignment, where applicable.

---

# 5. Model Interface

**Provider:** Kristóf Somogyi  
**Consumer:** Gergely Köves

## 5.1 Responsibility

The Model component is responsible for:

- Loading the pretrained CLIP backbone.
- Implementing the MoRA method described in the paper.
- Applying the required adaptation to the appropriate model components.
- Implementing the classification head.
- Managing frozen and trainable parameters.
- Producing classification logits.

## 5.2 Public configuration

```python
from dataclasses import dataclass


@dataclass
class ModelConfig:
    clip_model_name: str

    num_classes: int

    use_mora: bool

    mora_config: dict

    freeze_backbone: bool
```

`mora_config` contains the method-specific configuration required by the implementation, such as rank and target layers.

Its exact contents must be documented by Kristóf Somogyi.

## 5.3 Public model class

```python
import torch.nn as nn


class MoRAModel(nn.Module):

    def __init__(self, config: ModelConfig):
        """
        Initializes the CLIP-based model and MoRA components.
        """

    def forward(
        self,
        batch: MultimodalBatch
    ) -> ModelOutput:
        """
        Processes a multimodal batch and returns classification logits.
        """

    def get_trainable_parameters(self):
        """
        Returns an iterable of trainable model parameters.
        """

    def get_parameter_counts(self) -> dict[str, int]:
        """
        Returns parameter statistics.
        """
```

### Parameter statistics

`get_parameter_counts()` must return:

```python
{
    "total": int,
    "trainable": int,
    "frozen": int
}
```

## 5.4 Requirements

- The model must accept `MultimodalBatch`.
- The model must return `ModelOutput`.
- The forward pass must support gradient propagation.
- Frozen parameters must not be optimized.
- Trainable parameters must be accessible through `get_trainable_parameters()`.
- The model must support `train()` and `eval()` modes.
- The implementation must follow the paper's MoRA architecture and adaptation configuration.
- The model must support checkpoint serialization.

## 5.5 Model Interface acceptance criteria

The interface is considered complete when:

1. The model can be initialized from `ModelConfig`.
2. It accepts a valid `MultimodalBatch`.
3. It returns logits with the expected shape.
4. Backpropagation succeeds.
5. Trainable and frozen parameter counts are correct.
6. A checkpoint can be saved and loaded without losing model state.

---

# 6. Training Interface

**Provider:** Gergely Köves  
**Consumer:** Main project entry point

## 6.1 Responsibility

The Training component is responsible for:

- Model optimization.
- Dataset-specific loss calculation.
- Optimizer initialization.
- Learning rate scheduling.
- Training and validation loops.
- Best-checkpoint selection.
- Training history and reproducibility.

## 6.2 Public configuration

```python
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    epochs: int
    learning_rate: float
    weight_decay: float

    optimizer_name: str
    scheduler_name: str

    warmup_ratio: float

    seed: int

    checkpoint_dir: str

    early_stopping_patience: int | None
```

The configuration must support the hyperparameters required by the selected paper experiment.

Dataset-specific loss settings and other necessary parameters may be included in the experiment configuration.

## 6.3 Training result

```python
from dataclasses import dataclass


@dataclass
class TrainingResult:
    best_epoch: int
    best_val_metric: float

    checkpoint_path: str

    history: list[dict]
```

`history` must contain the recorded training and validation information for each epoch.

## 6.4 Public Trainer class

```python
class Trainer:

    def fit(
        self,
        model: MoRAModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig
    ) -> TrainingResult:
        """
        Trains the model and selects the best checkpoint
        according to the configured validation criterion.
        """
```

## 6.5 Requirements

- The Trainer must use the model's public interface.
- The Trainer must use the correct dataset-specific loss.
- Only trainable parameters may be passed to the optimizer.
- The optimizer and scheduler must be configurable.
- Validation must be performed separately from training.
- The best checkpoint must be selected using a predefined validation metric.
- The training process must support reproducible random seeds.
- Training and validation history must be recorded.

---

# 7. Evaluation Interface

**Provider:** Gergely Köves  
**Consumer:** Main project entry point

## 7.1 Responsibility

The Evaluation component is responsible for evaluating a trained model using the evaluation protocol specified by the paper.

## 7.2 Evaluation configuration

```python
from dataclasses import dataclass


@dataclass
class EvaluationConfig:
    dataset_name: str
    metrics: list[str]
```

The metric list must be dataset-specific and consistent with the paper's evaluation protocol.

## 7.3 Evaluation result

```python
from dataclasses import dataclass


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    predictions: torch.Tensor | None
    targets: torch.Tensor | None
```

Predictions and targets are optional because retaining them may not always be necessary. When returned, their sample ordering must match.

## 7.4 Public Evaluator class

```python
class Evaluator:

    def evaluate(
        self,
        model: MoRAModel,
        dataloader: DataLoader,
        config: EvaluationConfig
    ) -> EvaluationResult:
        """
        Evaluates the model and returns the configured metrics.
        """
```

## 7.5 Requirements

- Evaluation must use `model.eval()`.
- Gradients must be disabled during evaluation.
- The evaluator must calculate the configured dataset-specific metrics.
- Predictions must correspond to the correct samples.
- The evaluation protocol must be consistent across experiments.
- Test data must only be used for final evaluation, not model selection.

---

# 8. Experiment Configuration

**Shared responsibility:** All team members

Each experiment must have a single configuration that connects the three components.

Conceptually:

```python
@dataclass
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
```

This configuration is passed through the main project entry point.

The configuration must make it possible to identify:

- Dataset.
- CLIP backbone.
- MoRA configuration.
- Missing-modality setup.
- Training hyperparameters.
- Evaluation metrics.
- Random seed.

All experiment configurations must be saved alongside their results.

---

# 9. Integration Contract

All components must be compatible with the following execution sequence:

```text
1. Load experiment configuration
          |
          v
2. Create DataLoaders
          |
          v
3. Initialize MoRA model
          |
          v
4. Train model
          |
          v
5. Save best checkpoint
          |
          v
6. Load best checkpoint
          |
          v
7. Evaluate on test set
          |
          v
8. Save evaluation results
```

No component may require access to another component's private implementation.

## 9.1 Mandatory integration tests

Before full training, the following must work:

| Test | Expected result |
|---|---|
| DataLoader creation | All three loaders initialize |
| Batch validation | Batch matches `MultimodalBatch` |
| Model initialization | Model initializes successfully |
| Forward pass | Valid `ModelOutput` |
| Output dimensions | Correct logits shape |
| Loss calculation | Finite scalar loss |
| Backpropagation | Gradients reach trainable parameters |
| Optimizer step | Trainable parameters can be updated |
| Evaluation | Expected metrics are returned |
| Checkpoint save/load | Model state is preserved |

---

# 10. Interface Change Management

1. Public interface changes must be discussed with all affected team members.
2. Changes must be recorded in this document.
3. Internal implementations may change without approval if public contracts remain compatible.
4. Each component owner is responsible for testing their implementation against the agreed contract.
5. Integration must be tested before running full experiments.

## 10.1 Version history

| Version | Date | Description | Approval |
|---|---|---|---|
| 1.0 | 2026-12-04 | Initial reproduction interface specification | Pending |

---

# 11. Final Agreement

All three team members must review and approve this specification before independent implementation begins.

**Kristóf Polányi – Data:** Pending  
**Kristóf Somogyi – Model:** Pending  
**Gergely Köves – Training & Evaluation:** Pending

This document is the authoritative reference for communication between the project components.