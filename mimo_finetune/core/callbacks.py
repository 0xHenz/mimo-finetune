"""Training callbacks for MiMo fine-tuning."""

import logging
import time

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


class MiMoCallback(TrainerCallback):
    """Custom callback for MiMo training with logging and monitoring."""

    def __init__(self):
        self.start_time = None
        self.epoch_start_time = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        self.start_time = time.time()
        logger.info("=" * 60)
        logger.info("MiMo Fine-Tuning Started")
        logger.info(f"  Output dir: {args.output_dir}")
        logger.info(f"  Epochs: {args.num_train_epochs}")
        logger.info(f"  Batch size: {args.per_device_train_batch_size}")
        logger.info(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
        logger.info(f"  Learning rate: {args.learning_rate}")
        logger.info("=" * 60)

    def on_epoch_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        self.epoch_start_time = time.time()
        current_epoch = int(state.epoch) + 1 if state.epoch else 1
        logger.info(f"Epoch {current_epoch}/{int(args.num_train_epochs)} starting...")

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.epoch_start_time:
            elapsed = time.time() - self.epoch_start_time
            logger.info(f"Epoch completed in {elapsed:.1f}s")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self.start_time:
            total_time = time.time() - self.start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            logger.info("=" * 60)
            logger.info(f"Training complete! Total time: {hours}h {minutes}m")
            logger.info(f"  Total steps: {state.global_step}")
            logger.info(f"  Best metric: {state.best_metric}")
            logger.info("=" * 60)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        **kwargs,
    ):
        if logs and "loss" in logs:
            step = state.global_step
            loss = logs["loss"]
            lr = logs.get("learning_rate", 0)
            logger.debug(f"Step {step}: loss={loss:.4f}, lr={lr:.2e}")


class SavePeftModelCallback(TrainerCallback):
    """Callback to properly save PEFT adapter weights."""

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        checkpoint_dir = f"{args.output_dir}/checkpoint-{state.global_step}"
        model = kwargs.get("model")

        if model is not None and hasattr(model, "save_pretrained"):
            peft_dir = f"{checkpoint_dir}/adapter"
            model.save_pretrained(peft_dir)
            logger.info(f"PEFT adapter saved to {peft_dir}")

        return control


class EarlyStoppingCallback(TrainerCallback):
    """Early stopping based on evaluation metric."""

    def __init__(self, patience: int = 3, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_metric = None
        self.patience_counter = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics=None,
        **kwargs,
    ):
        if metrics is None:
            return

        eval_loss = metrics.get("eval_loss")
        if eval_loss is None:
            return

        if self.best_metric is None or eval_loss < self.best_metric - self.min_delta:
            self.best_metric = eval_loss
            self.patience_counter = 0
        else:
            self.patience_counter += 1
            logger.info(
                f"No improvement for {self.patience_counter}/{self.patience} evaluations"
            )

        if self.patience_counter >= self.patience:
            logger.info("Early stopping triggered!")
            control.should_training_stop = True

        return control
