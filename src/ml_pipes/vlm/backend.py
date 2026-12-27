"""PydanticAI execution backend for structured vision-language tasks."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal, DecimalException
from typing import Literal

from pydantic import ValidationError
from pydantic_ai import Agent, BinaryContent, ModelRetry, NativeOutput, PromptedOutput, StructuredDict, ToolOutput, messages
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from ._images import encode_image
from ._response_errors import error_details, response_error, validation_error
from ._schemas import batch_response_schema
from .errors import InvalidModelResponseError, ModelExecutionError
from .types import ModelRequest, ModelResponse, Usage

__all__ = ["PydanticAIBackend"]


class PydanticAIBackend:
    def __init__(
        self,
        model: Model,
        *,
        output_mode: Literal["prompted", "native", "tool"] = "prompted",
        retries: int = 0,
    ) -> None:
        if not isinstance(model, Model):
            raise TypeError("PydanticAIBackend requires an initialized PydanticAI Model")
        if output_mode not in {"prompted", "native", "tool"}:
            raise ValueError("output_mode must be prompted, native, or tool")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self.model = model
        self.output_mode = output_mode
        self.retries = retries

    def __call__(self, request: ModelRequest) -> ModelResponse:
        if not request.images:
            raise ValueError("A model request requires at least one image")
        images = [BinaryContent(data=encode_image(image), media_type="image/png") for image in request.images]
        spec = request.prediction_spec
        if len(images) == 1:
            data, usage = self._run([request.instruction, images[0]], spec.schema, spec.validate)
            return ModelResponse((data,), usage=usage)

        ids = tuple(f"im{index:02d}" for index in range(1, len(images) + 1))
        schema, validate = batch_response_schema(spec, ids)
        fields = ", ".join(spec.schema.get("properties", ()))
        task_fields = f"the task fields ({fields})" if fields else "the task fields"
        instruction = request.instruction + (
            '\nApply the task to each image independently. Return a JSON object with one key, "results". '
            'The value of "results" is an array with one object per image. '
            'Set "image_id" to the ID shown immediately before the corresponding image. '
            f'Include {task_fields} alongside "image_id".'
        )
        content: list[str | BinaryContent] = [instruction]
        for image_id, image in zip(ids, images, strict=True):
            content.extend([f"Image {image_id}:", image])
        data, usage = self._run(content, schema, validate)
        return ModelResponse(tuple(data["results"]), usage=usage)

    def _run(
        self, content: list[str | BinaryContent], schema: Mapping[str, object],
        validate: Callable[[object], Mapping[str, object]],
    ) -> tuple[Mapping[str, object], Usage]:
        output_type = StructuredDict(dict(schema))
        marker = {
            "prompted": PromptedOutput,
            "native": NativeOutput,
            "tool": ToolOutput,
        }[self.output_mode]
        responses: list[messages.ModelResponse] = []
        emit = getattr(self.model, "_attempt_event", None)

        async def record_response(ctx, *, request_context, response):
            responses.append(response)
            if emit is not None:
                details = response.provider_details or {}
                emit("response_metadata", {"finish_reason": response.finish_reason,
                                          "provider_reason": details.get("finish_reason"),
                                          "refusal": details.get("refusal"),
                                          "has_text": any(isinstance(part, messages.TextPart) and part.content.strip()
                                                          for part in response.parts),
                                          "channels": [part.part_kind for part in response.parts]})
            return response

        def record_error(error, *, terminal=False, cause=None):
            if emit is not None:
                emit("error", {"type": type(error).__name__, "message": str(error),
                               "violations": error_details(error), "terminal": terminal,
                               "cause_type": type(cause).__name__ if cause is not None else None})

        async def record_parser_error(ctx, *, output_context, output, error):
            if isinstance(error, ValidationError):
                classified = validation_error(error)
                classified.__cause__ = error
                record_error(classified)
            raise error

        agent = Agent(
            self.model,
            output_type=marker(output_type),
            retries=self.retries,
            capabilities=[Hooks(after_model_request=record_response,
                                output_validate_error=record_parser_error if emit is not None else None)],
        )

        @agent.output_validator
        def validate_output(data: dict[str, object]) -> Mapping[str, object]:
            try:
                return validate(data)
            except InvalidModelResponseError as exc:
                record_error(exc)
                raise ModelRetry(str(exc)) from exc

        usage = RunUsage()
        try:
            result = agent.run_sync(content, usage=usage)
        except UnexpectedModelBehavior as exc:
            error = response_error(exc)
            record_error(error, terminal=True, cause=exc)
            if usage.requests:
                error.usage = _usage(usage, responses)
            raise error from exc
        except Exception as exc:
            error = ModelExecutionError(str(exc))
            record_error(error, terminal=True, cause=exc)
            if usage.requests:
                error.usage = _usage(usage, responses)
            raise error from exc
        return result.output, _usage(result.usage, responses)


def _usage(usage: RunUsage, responses: list[messages.ModelResponse]) -> Usage:
    reported_costs = [(response.provider_details or {}).get("cost") for response in responses]
    reported_cost = None
    if reported_costs and all(cost is not None for cost in reported_costs):
        try:
            total = sum((Decimal(str(cost)) for cost in reported_costs), Decimal(0))
            reported_cost = total if total.is_finite() else None
        except DecimalException:
            reported_cost = None
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_reasoning_tokens=usage.output_reasoning_tokens,
        requests=usage.requests,
        unmeasured_requests=usage.unmeasured_requests,
        estimated_cost=usage.cost,
        reported_cost=reported_cost,
    )
