import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.utils.types import Sample


@dataclass
class FilterOutput:
    keep: bool
    reason: str | None = None


DynamicFilterOutput = FilterOutput


def iter_samples(group: list[Sample | list[Sample]]) -> Iterator[Sample]:
    for sample in group:
        if isinstance(sample, list):
            yield from sample
        else:
            yield sample


def call_dynamic_filter(fn, args, samples: list[Sample | list[Sample]], **kwargs):
    if fn is None:
        return FilterOutput(keep=True)

    output = fn(args, samples, **kwargs)

    # compatibility for legacy version
    if not isinstance(output, FilterOutput):
        output = FilterOutput(keep=output)

    return output


class MetricGatherer:
    """Collect generation rewards before training selection or reward post-processing."""

    def __init__(self):
        self._dynamic_filter_drop_reason_count = defaultdict(lambda: 0)
        self._unfiltered_reward_sum = 0.0
        self._unfiltered_reward_count = 0
        self._forcing_refused_turns = 0
        # over-sampling tally; reported only once a submission or a resumed group is recorded
        self._submit_batch_sizes: list[int] = []
        self._completed_groups = 0
        self._filtered_groups = 0
        self._surplus_groups = 0
        self._kept_groups = 0
        self._inflight_groups_at_end = 0
        self._resumed_groups = 0
        self._failed_groups = 0

    def on_submit(self, num_groups: int) -> None:
        """One call to the data source: ``num_groups`` groups submitted for generation."""
        self._submit_batch_sizes.append(num_groups)

    def on_groups_resumed(self, num_groups: int) -> None:
        """Groups carried over from the previous rollout (agentic suspend), not submitted now."""
        self._resumed_groups += num_groups

    def on_group_failed(self) -> None:
        """A generation task raised: the group is neither completed nor in flight."""
        self._failed_groups += 1

    def on_group_completed(self) -> None:
        self._completed_groups += 1

    def on_group_filtered(self) -> None:
        self._filtered_groups += 1

    def on_group_kept(self) -> None:
        self._kept_groups += 1

    def on_group_surplus(self) -> None:
        """A group passed the filter after the batch was already full (not used for training)."""
        self._surplus_groups += 1

    def on_rollout_end(self, inflight_groups: int) -> None:
        """Groups still in flight when the batch is full (aborted, recycled or suspended)."""
        self._inflight_groups_at_end = inflight_groups

    def over_sampling_stats(self) -> dict[str, int] | None:
        """The over-sampling tally with short keys (None before any submission)."""
        sizes = self._submit_batch_sizes
        if not sizes and not self._resumed_groups:
            return None
        # submitted + resumed == completed + failed + inflight_at_end
        # completed == filtered + kept + surplus
        return {
            "submit_calls": len(sizes),
            "refill_calls": max(0, len(sizes) - 1),
            "submitted_groups": sum(sizes),
            "submit_batch_size_first": sizes[0] if sizes else 0,
            "submit_batch_size_max": max(sizes) if sizes else 0,
            "resumed_groups": self._resumed_groups,
            "failed_groups": self._failed_groups,
            "completed_groups": self._completed_groups,
            "filtered_groups": self._filtered_groups,
            "kept_groups": self._kept_groups,
            "surplus_groups": self._surplus_groups,
            "inflight_groups_at_end": self._inflight_groups_at_end,
        }

    def on_group_before_dynamic_filter(self, args: argparse.Namespace, group: list) -> None:
        for sample in _iter_group_samples(group):
            if sample.reward is None:
                continue
            if not args.reward_key and isinstance(sample.reward, dict):
                continue
            if (value := sample.get_reward_value(args)) is None:
                continue
            self._unfiltered_reward_sum += float(value)
            self._unfiltered_reward_count += 1

    def on_forcing_refusals(self, group: list) -> None:
        """Count forcing-refused turns; their aborted samples drop the group before any filter sees it."""
        for sample in _iter_group_samples(group):
            self._forcing_refused_turns += sample.metadata.get(FORCING_REFUSED_TURNS_KEY, 0)

    def on_dynamic_filter_drop(self, reason: str | None):
        if not reason:
            return
        self._dynamic_filter_drop_reason_count[reason] += 1

    def collect(self):
        metrics = {
            f"rollout/dynamic_filter/drop_{reason}": count
            for reason, count in self._dynamic_filter_drop_reason_count.items()
        }
        if self._unfiltered_reward_count:
            metrics["rollout/raw_reward"] = self._unfiltered_reward_sum / self._unfiltered_reward_count
        if self._forcing_refused_turns:
            metrics["rollout/r3/forcing_refused_turns"] = self._forcing_refused_turns
        if stats := self.over_sampling_stats():
            metrics.update({_OVER_SAMPLING_PREFIX + key: value for key, value in stats.items()})
        return metrics


_OVER_SAMPLING_PREFIX = "rollout/over_sampling/"


def _iter_group_samples(group: list) -> Iterator[Sample]:
    for item in group:
        if isinstance(item, list):
            yield from item
        else:
            yield item
