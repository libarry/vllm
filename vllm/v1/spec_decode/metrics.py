# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import dataclass, field

import numpy as np
import prometheus_client

from vllm.config import SpeculativeConfig
from vllm.logger import init_logger
from vllm.v1.metrics.utils import create_metric_per_engine

logger = init_logger(__name__)


@dataclass
class SpecConfidenceDelta:
    """Per-step paired confidence-head predictions vs conditional labels.

    The head predicts P(accept i | reached i). Counts only include reached
    slots (accepted prefix plus the first rejection). Means are ``sum / count``.
    """

    pred_sum_per_pos: list[float]
    emp_sum_per_pos: list[float]
    count_per_pos: list[int]
    brier_sum: float = 0.0
    abs_sum: float = 0.0


@dataclass
class SpecDecodingStats:
    """Per-step iteration decoding stats from scheduler.

    Each scheduler step, statistics on spec decoding performance are
    aggregated across requests by the scheduler and returned to the
    frontend in EngineCoreOutputs->SchedulerStats.
    """

    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: list[int] = field(default_factory=list)
    num_draft_tokens_per_pos: list[int] = field(default_factory=list)
    confidence_pred_sum_per_pos: list[float] = field(default_factory=list)
    confidence_emp_sum_per_pos: list[float] = field(default_factory=list)
    confidence_count_per_pos: list[int] = field(default_factory=list)
    confidence_brier_sum: float = 0.0
    confidence_abs_sum: float = 0.0

    @classmethod
    def new(cls, num_spec_tokens: int) -> "SpecDecodingStats":
        return cls(
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens_per_pos=[0] * num_spec_tokens,
            num_draft_tokens_per_pos=[0] * num_spec_tokens,
            confidence_pred_sum_per_pos=[0.0] * num_spec_tokens,
            confidence_emp_sum_per_pos=[0.0] * num_spec_tokens,
            confidence_count_per_pos=[0] * num_spec_tokens,
        )

    def observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):
        self.num_drafts += 1
        self.num_draft_tokens += num_draft_tokens
        self.num_accepted_tokens += num_accepted_tokens
        assert num_accepted_tokens <= self.num_spec_tokens
        for i in range(num_accepted_tokens):
            self.num_accepted_tokens_per_pos[i] += 1
        for i in range(num_draft_tokens):
            self.num_draft_tokens_per_pos[i] += 1

    def observe_confidence(self, delta: SpecConfidenceDelta) -> None:
        n = min(self.num_spec_tokens, len(delta.count_per_pos))
        if not self.confidence_count_per_pos:
            self.confidence_pred_sum_per_pos = [0.0] * self.num_spec_tokens
            self.confidence_emp_sum_per_pos = [0.0] * self.num_spec_tokens
            self.confidence_count_per_pos = [0] * self.num_spec_tokens
        for i in range(n):
            self.confidence_pred_sum_per_pos[i] += delta.pred_sum_per_pos[i]
            self.confidence_emp_sum_per_pos[i] += delta.emp_sum_per_pos[i]
            self.confidence_count_per_pos[i] += delta.count_per_pos[i]
        self.confidence_brier_sum += delta.brier_sum
        self.confidence_abs_sum += delta.abs_sum


class SpecDecodingLogging:
    """Aggregate and log spec decoding metrics.

    LoggingStatLogger aggregates per-iteration metrics over a set
    time interval using observe() and then logs them using log()
    before resetting to zero.
    """

    def __init__(self, is_diffusion: bool = False):
        # Diffusion (dLLM) models reuse the spec-decode data path with
        # overloaded semantics, so the raw spec-decode framing (drafts, bonus
        # token, per-position vector) is logged with diffusion-native terms.
        self.is_diffusion = is_diffusion
        self.reset()

    def reset(self):
        self.num_drafts: list[int] = []
        self.num_draft_tokens: list[int] = []
        self.num_accepted_tokens: list[int] = []
        self.accepted_tokens_per_pos_lists: list[list[int]] = []
        self.last_log_time = time.monotonic()

    def observe(self, spec_decoding_stats: SpecDecodingStats):
        self.num_drafts.append(spec_decoding_stats.num_drafts)
        self.num_draft_tokens.append(spec_decoding_stats.num_draft_tokens)
        self.num_accepted_tokens.append(spec_decoding_stats.num_accepted_tokens)
        self.accepted_tokens_per_pos_lists.append(
            spec_decoding_stats.num_accepted_tokens_per_pos
        )

    def log(self, log_fn=logger.info):
        if not self.num_drafts:
            return
        num_drafts = np.sum(self.num_drafts)
        num_draft_tokens = np.sum(self.num_draft_tokens)
        num_accepted_tokens = np.sum(self.num_accepted_tokens)
        draft_throughput = 0
        accepted_throughput = 0

        elapsed_time = time.monotonic() - self.last_log_time
        if elapsed_time > 0:
            draft_throughput = num_draft_tokens / elapsed_time
            accepted_throughput = num_accepted_tokens / elapsed_time

        if self.is_diffusion:
            self._log_diffusion(
                log_fn,
                num_denoising_steps=num_drafts,
                num_canvas_tokens=num_draft_tokens,
                num_committed_tokens=num_accepted_tokens,
                committed_throughput=accepted_throughput,
            )
            self.reset()
            return

        draft_acceptance_rate = (
            num_accepted_tokens / num_draft_tokens * 100
            if num_draft_tokens > 0
            else float("nan")
        )

        # Conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)

        pos_matrix = np.array(self.accepted_tokens_per_pos_lists)
        acceptance_rates = np.sum(pos_matrix, axis=0) / num_drafts
        rates_str = ", ".join(f"{p:.3f}" for p in acceptance_rates)

        log_fn(
            "SpecDecoding metrics: "
            "Mean acceptance length: %.2f, "
            "Accepted throughput: %.2f tokens/s, "
            "Drafted throughput: %.2f tokens/s, "
            "Accepted: %d tokens, "
            "Drafted: %d tokens, "
            "Per-position acceptance rate: %s, "
            "Avg Draft acceptance rate: %.1f%%",
            mean_acceptance_length,
            accepted_throughput,
            draft_throughput,
            num_accepted_tokens,
            num_draft_tokens,
            rates_str,
            draft_acceptance_rate,
        )
        self.reset()

    def _log_diffusion(
        self,
        log_fn,
        num_denoising_steps: int,
        num_canvas_tokens: int,
        num_committed_tokens: int,
        committed_throughput: float,
    ):
        # Each "draft" is one denoising step that re-evaluates the canvas block
        # and finalizes some of its positions.
        mean_committed_per_step = (
            num_committed_tokens / num_denoising_steps
            if num_denoising_steps > 0
            else float("nan")
        )
        mean_steps_per_canvas = (
            num_canvas_tokens / num_committed_tokens
            if num_committed_tokens > 0
            else float("nan")
        )

        log_fn(
            "DiffusionDecoding metrics: "
            "Committed token throughput: %.2f tokens/s, "
            "Mean denoising steps per canvas: %.2f, "
            "Mean tokens committed per denoising step: %.2f, "
            "Committed: %d tokens, "
            "Denoising steps: %d, "
            "Canvas positions evaluated: %d",
            committed_throughput,
            mean_steps_per_canvas,
            mean_committed_per_step,
            num_committed_tokens,
            num_denoising_steps,
            num_canvas_tokens,
        )


class SpecDecodingProm:
    """Record spec decoding metrics in Prometheus.

    The acceptance rate can be calculated using a PromQL query:

      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_draft_tokens_total[$interval])

    The mean acceptance length (conventionally including bonus tokens)
    can be calculated using:

      1 + (
      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_drafts[$interval]))

    A per-position acceptance rate vector can be computed using

      vllm:spec_decode_num_accepted_tokens_per_pos[$interval] /
      vllm:spec_decode_num_drafts[$interval]
    """

    _counter_cls = prometheus_client.Counter

    def __init__(
        self,
        speculative_config: SpeculativeConfig | None,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        is_diffusion: bool = False,
    ):
        # Diffusion (dLLM) models reuse the spec-decode counters but expose them
        # under diffusion-native names; the per-position acceptance vector does
        # not apply, so it is omitted.
        self.is_diffusion = is_diffusion
        self.spec_decoding_enabled = speculative_config is not None or is_diffusion
        self._has_confidence_metrics = False
        if not self.spec_decoding_enabled:
            return

        if is_diffusion:
            counter_specs = [
                ("vllm:diffusion_num_denoising_steps", "Number of denoising steps."),
                (
                    "vllm:diffusion_num_canvas_positions",
                    "Number of canvas positions evaluated.",
                ),
                (
                    "vllm:diffusion_num_committed_tokens",
                    "Number of committed (finalized) tokens.",
                ),
            ]
        else:
            counter_specs = [
                ("vllm:spec_decode_num_drafts", "Number of spec decoding drafts."),
                ("vllm:spec_decode_num_draft_tokens", "Number of draft tokens."),
                ("vllm:spec_decode_num_accepted_tokens", "Number of accepted tokens."),
            ]

        counters = [
            create_metric_per_engine(
                self._counter_cls(name=name, documentation=doc, labelnames=labelnames),
                per_engine_labelvalues,
            )
            for name, doc in counter_specs
        ]
        # num_drafts/num_draft_tokens/num_accepted_tokens map onto denoising
        # steps/canvas positions/committed tokens in the diffusion path.
        self.counter_spec_decode_num_drafts = counters[0]
        self.counter_spec_decode_num_draft_tokens = counters[1]
        self.counter_spec_decode_num_accepted_tokens = counters[2]

        self.counter_spec_decode_num_accepted_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        if not is_diffusion:
            assert speculative_config is not None
            num_spec_tokens = speculative_config.num_speculative_tokens
            pos_labelnames = labelnames + ["position"]
            base_counter = self._counter_cls(
                name="vllm:spec_decode_num_accepted_tokens_per_pos",
                documentation="Accepted tokens per draft position.",
                labelnames=pos_labelnames,
            )
            self.counter_spec_decode_num_accepted_tokens_per_pos = {
                idx: [
                    base_counter.labels(*lv, str(pos)) for pos in range(num_spec_tokens)
                ]
                for idx, lv in per_engine_labelvalues.items()
            }
            self._init_confidence_metrics(
                labelnames, per_engine_labelvalues, num_spec_tokens
            )
            self._has_confidence_metrics = True

    def _init_confidence_metrics(
        self,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        num_spec_tokens: int,
    ) -> None:
        pos_labelnames = labelnames + ["position"]
        pred_sum = self._counter_cls(
            name="vllm:spec_decode_confidence_pred_sum_per_pos",
            documentation="Sum of draft confidence-head predictions per position.",
            labelnames=pos_labelnames,
        )
        emp_sum = self._counter_cls(
            name="vllm:spec_decode_confidence_emp_sum_per_pos",
            documentation=(
                "Sum of conditional accept labels per reached position "
                "(P(accept i | reached i))."
            ),
            labelnames=pos_labelnames,
        )
        count = self._counter_cls(
            name="vllm:spec_decode_confidence_count_per_pos",
            documentation=(
                "Number of reached (conditional) confidence samples per position."
            ),
            labelnames=pos_labelnames,
        )
        self.counter_confidence_pred_sum_per_pos = {
            idx: [pred_sum.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
            for idx, lv in per_engine_labelvalues.items()
        }
        self.counter_confidence_emp_sum_per_pos = {
            idx: [emp_sum.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
            for idx, lv in per_engine_labelvalues.items()
        }
        self.counter_confidence_count_per_pos = {
            idx: [count.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
            for idx, lv in per_engine_labelvalues.items()
        }
        self.counter_confidence_brier_sum = create_metric_per_engine(
            self._counter_cls(
                name="vllm:spec_decode_confidence_brier_sum",
                documentation="Sum of (pred - label)^2 over paired confidence samples.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self.counter_confidence_abs_sum = create_metric_per_engine(
            self._counter_cls(
                name="vllm:spec_decode_confidence_abs_sum",
                documentation="Sum of |pred - label| over paired confidence samples.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        pred_mean = prometheus_client.Gauge(
            name="vllm:spec_decode_confidence_pred_mean_per_pos",
            documentation="Lifetime mean predicted acceptance rate per position.",
            labelnames=pos_labelnames,
        )
        emp_mean = prometheus_client.Gauge(
            name="vllm:spec_decode_confidence_emp_mean_per_pos",
            documentation=(
                "Lifetime mean conditional empirical acceptance rate per position "
                "(P(accept i | reached i))."
            ),
            labelnames=pos_labelnames,
        )
        self.gauge_confidence_pred_mean_per_pos = {
            idx: [pred_mean.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
            for idx, lv in per_engine_labelvalues.items()
        }
        self.gauge_confidence_emp_mean_per_pos = {
            idx: [emp_mean.labels(*lv, str(pos)) for pos in range(num_spec_tokens)]
            for idx, lv in per_engine_labelvalues.items()
        }
        self.gauge_confidence_pred_mean = create_metric_per_engine(
            prometheus_client.Gauge(
                name="vllm:spec_decode_confidence_pred_mean",
                documentation="Lifetime mean predicted acceptance rate across positions.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self.gauge_confidence_emp_mean = create_metric_per_engine(
            prometheus_client.Gauge(
                name="vllm:spec_decode_confidence_emp_mean",
                documentation=(
                    "Lifetime mean conditional empirical acceptance rate "
                    "(P(accept | reached))."
                ),
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self.gauge_confidence_mae = create_metric_per_engine(
            prometheus_client.Gauge(
                name="vllm:spec_decode_confidence_mae",
                documentation="Lifetime mean |pred - label| (MAE) of the confidence head.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self.gauge_confidence_brier = create_metric_per_engine(
            prometheus_client.Gauge(
                name="vllm:spec_decode_confidence_brier",
                documentation="Lifetime Brier score of the confidence head.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._conf_pred_acc = {
            idx: [0.0] * num_spec_tokens for idx in per_engine_labelvalues
        }
        self._conf_emp_acc = {
            idx: [0.0] * num_spec_tokens for idx in per_engine_labelvalues
        }
        self._conf_count_acc = {
            idx: [0] * num_spec_tokens for idx in per_engine_labelvalues
        }
        self._conf_brier_acc = dict.fromkeys(per_engine_labelvalues, 0.0)
        self._conf_abs_acc = dict.fromkeys(per_engine_labelvalues, 0.0)

    def observe(self, spec_decoding_stats: SpecDecodingStats, engine_idx: int = 0):
        if not self.spec_decoding_enabled:
            return
        self.counter_spec_decode_num_drafts[engine_idx].inc(
            spec_decoding_stats.num_drafts
        )
        self.counter_spec_decode_num_draft_tokens[engine_idx].inc(
            spec_decoding_stats.num_draft_tokens
        )
        self.counter_spec_decode_num_accepted_tokens[engine_idx].inc(
            spec_decoding_stats.num_accepted_tokens
        )
        for pos, counter in enumerate(
            self.counter_spec_decode_num_accepted_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_accepted_tokens_per_pos[pos])
        if self._has_confidence_metrics:
            self._observe_confidence(spec_decoding_stats, engine_idx)

    def _observe_confidence(
        self, spec_decoding_stats: SpecDecodingStats, engine_idx: int
    ) -> None:
        counts = spec_decoding_stats.confidence_count_per_pos
        if not counts or not any(counts):
            return
        pred_counters = self.counter_confidence_pred_sum_per_pos.get(engine_idx, [])
        emp_counters = self.counter_confidence_emp_sum_per_pos.get(engine_idx, [])
        count_counters = self.counter_confidence_count_per_pos.get(engine_idx, [])
        for pos, n in enumerate(counts):
            if n <= 0:
                continue
            pred_counters[pos].inc(spec_decoding_stats.confidence_pred_sum_per_pos[pos])
            emp_counters[pos].inc(spec_decoding_stats.confidence_emp_sum_per_pos[pos])
            count_counters[pos].inc(n)
            self._conf_pred_acc[engine_idx][pos] += (
                spec_decoding_stats.confidence_pred_sum_per_pos[pos]
            )
            self._conf_emp_acc[engine_idx][pos] += (
                spec_decoding_stats.confidence_emp_sum_per_pos[pos]
            )
            self._conf_count_acc[engine_idx][pos] += n
            pred_n = self._conf_count_acc[engine_idx][pos]
            self.gauge_confidence_pred_mean_per_pos[engine_idx][pos].set(
                self._conf_pred_acc[engine_idx][pos] / pred_n
            )
            self.gauge_confidence_emp_mean_per_pos[engine_idx][pos].set(
                self._conf_emp_acc[engine_idx][pos] / pred_n
            )
        self.counter_confidence_brier_sum[engine_idx].inc(
            spec_decoding_stats.confidence_brier_sum
        )
        self.counter_confidence_abs_sum[engine_idx].inc(
            spec_decoding_stats.confidence_abs_sum
        )
        self._conf_brier_acc[engine_idx] += spec_decoding_stats.confidence_brier_sum
        self._conf_abs_acc[engine_idx] += spec_decoding_stats.confidence_abs_sum
        total_n = sum(self._conf_count_acc[engine_idx])
        if total_n <= 0:
            return
        self.gauge_confidence_pred_mean[engine_idx].set(
            sum(self._conf_pred_acc[engine_idx]) / total_n
        )
        self.gauge_confidence_emp_mean[engine_idx].set(
            sum(self._conf_emp_acc[engine_idx]) / total_n
        )
        self.gauge_confidence_mae[engine_idx].set(
            self._conf_abs_acc[engine_idx] / total_n
        )
        self.gauge_confidence_brier[engine_idx].set(
            self._conf_brier_acc[engine_idx] / total_n
        )
