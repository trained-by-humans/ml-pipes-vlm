<p align="center">
  <img src="assets/tasks-grid.png" alt="VLM-TASKS: Classify, Detect, Ground, Attribute, Describe, and Answer" width="1200">
</p>

<p align="center">
  <a href="https://pypi.org/project/ml-pipes-vlm/"><img src="https://img.shields.io/pypi/v/ml-pipes-vlm?style=flat-square&amp;logo=pypi&amp;logoColor=white&amp;label=PyPI&amp;color=C48800" alt="Latest PyPI release"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-2377C8?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.11 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-287C35?style=flat-square" alt="Apache 2.0 license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/ml--pipes-%3E%3D0.1.3%2C%20%3C0.2.0-7E46B6?style=flat-square" alt="ml-pipes-core and ml-pipes-vision &gt;=0.1.3, &lt;0.2.0"></a>
</p>

VLM-Tasks is a tiny harness that brings **structured vision** to vision-language models (VLMs).
Use it to classify images, detect objects, locate targets from descriptions, and predict attributes
with validated results.

**VLM tasks focuses on vision tasks.** For general LLM tasks such as chat,
text generation and agent workflows, see other popular projects.

> [!IMPORTANT]
> VLM tasks is distributed as `ml-pipes-vlm` and imported as `ml_pipes.vlm`.
> Tasks work as direct Python callables and as `ml-pipes` pipeline operators.

## What's new

<table>
  <tr>
    <td width="34%" align="center" valign="top">
      <p><a href="benchmarks/README.md#gemma-3-4b"><img src="benchmarks/reports/charts/model-profiles/gemma3-4b-20261125.png" alt="Gemma 3 4B: performance across vision tasks" width="240"></a></p>
    </td>
    <td width="66%" valign="top">
      <p><strong>Gemma 3 4B · local benchmark · 2026-11-25</strong></p>
      <ul>
        <li><strong>Captioning leads:</strong> the highest ROUGE-L (0.4729) and CIDEr (0.8466) in our comparison.</li>
        <li><strong>Mixed local results:</strong> classification accuracy is 84% versus Qwen3-VL-2B's 93%; attribute accuracy is 59.82% versus 55.27%.</li>
        <li><strong>Localization struggles:</strong> 2.09% detection F1, 3% box Acc@0.5 and 30% Point-in-box Acc.</li>
        <li><strong>VQA trails:</strong> the lowest VQA accuracy in our comparison at 39%.</li>
      </ul>
      <p>100 samples per task across seven tasks, run locally with Hugging Face Transformers on Apple MPS.
      See the <a href="benchmarks/README.md#gemma-3-4b">full results and comparison</a>.</p>
    </td>
  </tr>
</table>

## Why VLM tasks

Choose a task, provide the minimum information it needs, such as labels or a
target description, and add optional context. The framework handles prompting
and enforces the task's output structure, returning a Python result you can use
in your application.

- **Meticulously tuned tasks.** Small changes to prompts and schemas can
  substantially affect accuracy. We benchmarked each change to optimize
  prediction quality and token usage across models.
- **Task-specific rules.** Valid JSON can still contain unsupported values or
  inconsistent fields. Each task checks its own rules before returning a result.
- **Automatic correction and recovery.** When a model returns an invalid
  response, you can let it review the validation feedback and try again.
- **Multiple images in a single request.** Sharing a prompt across multiple
  images can substantially reduce token usage per image. Many newer models
  support multiple attachments in one request. Grouping images poorly can
  reduce accuracy.
- **Ease of integration.** Pass typed Python results to other steps and check
  pipeline input and output types before running the model.
- **Flexible configuration.** Reuse the same task across hosted and local
  models. Set output token limits, choose a structured-output mode, and
  adjust supported provider settings such as temperature or reasoning effort.

| Task                 | What it does                                                                    |
|----------------------|---------------------------------------------------------------------------------|
| `Classify`           | Choose exactly one label, such as cat or dog.                                   |
| `ClassifyMultiLabel` | Choose all applicable labels, such as scratched and stained.                    |
| `Detect`             | Find matching objects and return labeled bounding boxes.                        |
| `Ground`             | Locate instances described by one expression, with a box or point per match. |
| `Attribute`          | Predict named properties, such as material and condition, from allowed choices. |
| `Describe`           | Describe an image in natural language, with optional focus and detail.          |
| `Answer`             | Answer a question about an image, or report that it cannot be answered.         |

For task options and result types, see the [API reference](docs/reference.md).
For the broader roadmap, see the [task catalog](docs/design.md#task-catalog).

## Quick start

### Install

Install `ml-pipes-vlm` from PyPI with Python 3.11 or later.

```bash
python -m pip install ml-pipes-vlm
```

For the development version, install directly from GitHub.

```bash
python -m pip install git+https://github.com/trained-by-humans/ml-pipes-vlm.git
```

### Connect your model

| Option | When to use it | Create a `backend` |
|---|---|---|
| Hugging Face Transformers | Run model weights locally. | [Setup guide](docs/huggingface-transformers.md#setup) |
| vLLM | Connect to an existing model server. | [Setup guide](docs/model-backends.md#vllm) |
| Amazon Bedrock | Use a vision model on AWS. | [Setup guide](docs/amazon-bedrock.md) |
| Hosted models (PydanticAI) | Connect to a hosted vision model. | [Setup guide](docs/model-backends.md#hosted-models) |

For example, with the [OpenAI provider installed](docs/model-backends.md#hosted-models)
and `OPENAI_API_KEY` set:

```python
from pydantic_ai.models.openai import OpenAIChatModel
from ml_pipes.vlm import PydanticAIBackend

backend = PydanticAIBackend(OpenAIChatModel("gpt-4o-mini"))
```

### Run a task

Pass your `backend` to a task and specify what to predict. For example, describe
a chair's material and condition:

```python
import ml_pipes.vlm as tasks

task = tasks.Attribute(
    backend,
    attributes={
        "material": ["wood", "metal", "plastic"],
        "condition": ["clean", "dirty"],
    },
    context="Describe the chair in the image.",
)

prediction = task("chair.jpg").result

print(prediction.attributes)  # {'material': 'wood', 'condition': 'clean'}
print(prediction.attributes["material"])  # wood
```

See the [task table](#why-vlm-tasks) for the full list and the
[API reference](docs/reference.md#operators) for task options.

## Use cases

Use VLM tasks alongside computer vision models such as YOLO, DETR, SAM, and
Florence to extend your application beyond a model's trained vocabulary.
Define the labels, attributes, and criteria you need in natural language.

- **Enrich existing predictions.** Add descriptions or attributes such as
  material and condition to detected or segmented objects.
- **Curate training and evaluation datasets.** Draft labels or captions for
  training images and flag ambiguous examples or suspected labeling errors for
  review when building an evaluation set.
- **Monitor deployed CV models.** Ask a VLM to judge sampled predictions. For
  example, does a detected object match its label? Track disagreements over
  time to flag possible drift.

## Built-in validation

A model can produce the right response format and still make the wrong
prediction. Use built-in validation to measure accuracy on a dataset that is
downloaded and prepared automatically. For attributes, OVAD supplies the
benchmark's attribute choices.

**Example result:** a local `Attribute` run with `Qwen/Qwen3-VL-2B-Instruct` on
the first 100 eligible OVAD objects (17 images), using Apple MPS and float16:

```python
metrics = tasks.Attribute(backend).val(max_samples=100)
print(metrics.results_dict)
# Attribute accuracy: 58.52% (450 / 769 decisions)
# Mean attribute accuracy: 59.12%
# Macro F1: 45.69%
# Inference failures: 1 / 100
```

See the [validation](docs/validation.md) guide for details.

### Validate on your own data

```python
from ml_pipes.vlm.validation import load_ovad

dataset = load_ovad("./annotations.json", "./images")
metrics = tasks.Attribute(backend).val(dataset=dataset)
```

See the [custom dataset guide](docs/validation.md#using-your-own-dataset) for
supported formats and setup.

## Benchmarks

Combining tasks with built-in validation lets us benchmark different VLMs
through a shared evaluation workflow. The [benchmark report](benchmarks/README.md)
brings these results together to help you choose a model for your vision tasks.

Explore the results from two views:

- [Model profiles](benchmarks/README.md#model-profiles) show each model's
  strengths and weaknesses across tasks.
  [Compare two models locally](benchmarks/methodology.md#compare-two-models-locally)
  to generate a dedicated report with an overlaid chart and table.
- [Task comparisons](benchmarks/README.md#task-comparisons) compare models
  within each task.

Use the charts for an overview and the detailed tables to weigh task performance
against reliability, token usage, latency and cost. The
[table field guide](benchmarks/README.md#table-field-guide) explains the reported
values, and the [methodology](benchmarks/methodology.md) explains how to reproduce
the benchmarks or evaluate another model.

## How tasks work

```mermaid
flowchart LR
    Image[Image] --> Task[Task]
    Settings[Task configuration] --> Task
    Task --> Model[VLM] --> Response[Model response] --> Result[Structured result]
```

The framework builds the model instructions from your task settings and
context, then checks and converts the response into a structured result.

See the [design document](docs/design.md) for architecture and task semantics.
