"""Display native CSV metrics live, with a small set of reference experiments."""
import argparse
from bisect import bisect_right
import csv
import io
import json
import math
import os
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto import event_pb2
from tensorboard.summary.writer.record_writer import RecordWriter

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "resources/local/tensorboard/events"
TEDDY = Path(os.environ.get(
    "WTW_TENSORBOARD_REFERENCE_DIR", str(ROOT.parent / "wtw_teddy_original/tensorboard/events")
))
CSV_TAGS = {
    "episode_return": "Train/episode_return",
    "mean_step_reward": "Train/mean_step_reward",
    "episode_length": "Train/episode_length_steps",
    "completed_episodes": "Train/completed_episodes",
    "value_loss": "Loss/value",
    "actor_loss": "Policy/surrogate_loss",
    "estimation_loss": "Estimator/train_mse",
    "validation_loss": "Estimator/validation_mse",
    "action_std": "Policy/action_std",
}
REFERENCE_TAGS = {
    "train/episode/rew_total/mean": "Train/episode_return",
    "local/mean_step_reward": "Train/mean_step_reward",
    "local/episode_length_steps": "Train/episode_length_steps",
    "local/completed_episodes": "Train/completed_episodes",
    "mean_value_loss/mean": "Loss/value",
    "mean_surrogate_loss/mean": "Policy/surrogate_loss",
    "adaptation_loss/mean": "Estimator/train_mse",
    "mean_adaptation_module_test_loss/mean": "Estimator/validation_mse",
    "local/action_std": "Policy/action_std",
    "learning_rate/mean": "Policy/learning_rate",
    "time_iter/mean": "Train/seconds_per_iteration",
}
GAITS = ("pronk", "trot", "pace", "bound")
for gait in GAITS:
    REFERENCE_TAGS["train/episode/command_area_" + gait + "/mean"] = "Curriculum/" + gait


def layout(available=None):
    groups = {
        "Overview": {
            "Episode return": ["Train/episode_return"],
            "Mean step reward": ["Train/mean_step_reward"],
            "Episode length": ["Train/episode_length_steps"],
            "Curriculum areas": ["Curriculum/" + gait for gait in GAITS],
            "Estimator train and validation": ["Estimator/train_mse", "Estimator/validation_mse"],
        },
        "Policy": {
            "Action standard deviation": ["Policy/action_std"],
            "Surrogate loss": ["Policy/surrogate_loss"],
            "Learning rate": ["Policy/learning_rate"],
        },
        "Loss": {"Value loss": ["Loss/value"]},
    }
    return {group: {title: ["Multiline", tags] for title, tags in charts.items()
                    if available is None or any(tag in available for tag in tags)}
            for group, charts in groups.items()}


def prepare_references(events):
    # Export bounded copies so a later 25k continuation is not labeled as 20k.
    references = (
        ("02_Ours_Actuator_20k", "Ours_WTW_20000", 20000),
        ("03_Teddy_PD_Gravity_20k", "Teddy_live_2026-11-16_061927.315196", 19999),
        ("04_Teddy_PD_NoGravity_20k", "Teddy_live_no_gravity_2026-11-17_163259.384203", 19999),
        ("05_Teddy_Actuator_100k", "Teddy_100000", 99999),
    )
    for name, source_name, last_step in references:
        destination = events / name
        if (destination / "source.json").exists():
            continue
        source = TEDDY / source_name
        if not source.is_dir():
            continue  # Reference experiments are optional on a fresh checkout.
        data = EventAccumulator(str(source), size_guidance={"scalars": 0})
        data.Reload()
        selected = set()
        with SummaryWriter(str(destination)) as writer:
            for tag in data.Tags().get("scalars", []):
                target = REFERENCE_TAGS.get(tag)
                if target is None and tag.startswith("train/episode/rew_"):
                    target = "Reward/" + tag[len("train/episode/rew_"):-len("/mean")]
                if target is None:
                    continue
                selected.add(target)
                for point in data.Scalars(tag):
                    if point.step <= last_step and math.isfinite(point.value):
                        writer.add_scalar(target, point.value, point.step, walltime=point.wall_time)
            writer.add_custom_scalars(layout(selected))
        (destination / "source.json").write_text(json.dumps(
            {"source": str(source), "last_step": last_step}, indent=2))
        print("Prepared reference: " + name, flush=True)


def host_path(path):
    path = Path(path)
    try:
        return ROOT / path.relative_to("/workspace")
    except ValueError:
        return path


@lru_cache(maxsize=64)
def metrics_start(run):
    file = run / "metrics.csv"
    if file.exists():
        # Linux birth time is not changed by subsequent CSV appends.
        result = subprocess.run(["stat", "-c", "%W", str(file)], capture_output=True, text=True)
        if result.returncode == 0 and float(result.stdout.strip() or 0) > 0:
            return float(result.stdout.strip())
    return (run / "config.json").stat().st_mtime


def time_anchors(run, cutoff=None, seen=None):
    seen = set() if seen is None else seen
    if run in seen:
        raise ValueError("Cycle in training ancestry")
    seen.add(run)
    config = json.loads((run / "config.json").read_text())
    resume = config["arguments"].get("resume")
    anchors = []
    if resume:
        parent = host_path(resume)
        retained = int(parent.stem.split("_")[-1])
        if (parent.parent / "config.json").exists():
            anchors = time_anchors(parent.parent, retained, seen)
        anchors.append((retained + .5, metrics_start(run)))
    else:
        anchors.append((0., metrics_start(run)))
    for path in run.glob("model_*.pt"):
        step = int(path.stem.split("_")[-1])
        if cutoff is None or step <= cutoff:
            anchors.append((float(step), path.stat().st_mtime))
    return sorted(dict(anchors).items())


class TrainingClock:
    """Recorded epochs when available; checkpoint interpolation for old CSVs."""
    def __init__(self, run, rows):
        self.recorded = {int(row["iteration"]): float(row["wall_time"])
                         for row in rows if row.get("wall_time") and math.isfinite(float(row["wall_time"]))}
        anchors = time_anchors(run)
        if rows:
            last = int(rows[-1]["iteration"])
            if last > anchors[-1][0]:
                anchors.append((float(last), (run / "metrics.csv").stat().st_mtime))
        self.steps, self.times = zip(*anchors)
        self.origin = self.times[0]

    def at(self, step):
        if step in self.recorded:
            return self.recorded[step]
        right = bisect_right(self.steps, step)
        if right == 0:
            return self.times[0]
        if right == len(self.steps):
            return self.times[-1]
        left = right - 1
        ratio = (step - self.steps[left]) / (self.steps[right] - self.steps[left])
        return self.times[left] + ratio * (self.times[right] - self.times[left])


def write_time_origin(logdir, origin):
    if any(logdir.glob("events.out.tfevents.*.origin")):
        return
    # TensorBoard Relative time starts at the first event, including the header.
    # Write an earlier header rather than using the time of a later export.
    path = logdir / ("events.out.tfevents.%010d.000000.origin" % origin)
    with path.open("wb") as stream:
        RecordWriter(stream).write(event_pb2.Event(wall_time=origin, file_version="brain.Event:2").SerializeToString())


def rebuild_wall_time(events):
    logdir = events / "01_Current_Ours_PD"
    state = json.loads((logdir / "sync_state.json").read_text())
    run = Path(state["run"])
    with (run / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    clock = TrainingClock(run, rows)
    previous = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    previous.Reload()
    samples = {tag: previous.Scalars(tag) for tag in previous.Tags()["scalars"]}
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    archive = events.parent / "archive" / ("before_time_fix_" + stamp)
    archive.parent.mkdir(parents=True, exist_ok=True)
    logdir.rename(archive)
    logdir.mkdir()
    write_time_origin(logdir, clock.origin)
    with SummaryWriter(str(logdir)) as writer:
        for tag, points in samples.items():
            for point in points:
                snapshot = run / ("model_%d.pt" % point.step)
                is_snapshot = tag.startswith("Curriculum/") or tag.endswith("learning_rate")
                wall_time = snapshot.stat().st_mtime if is_snapshot and snapshot.exists() else clock.at(point.step)
                writer.add_scalar(tag, point.value, point.step, walltime=wall_time)
        writer.add_custom_scalars(layout())
    state.update(timing_version=2, legacy_time_source="checkpoint mtime interpolation; approximate between snapshots")
    (logdir / "sync_state.json").write_text(json.dumps(state, indent=2))
    print("Rebuilt current wall times; original events retained at " + str(archive), flush=True)


def follow(events, interval, once=False):
    logdir = events / "01_Current_Ours_PD"
    logdir.mkdir(parents=True, exist_ok=True)
    state_file = logdir / "sync_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    writer = None
    stopping = [False]
    def stop(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while not stopping[0]:
            runs = sorted((ROOT / "outputs/go2_ppo_pd").glob("*/config.json"))
            if runs:
                run = runs[-1].parent
                if state.get("run") != str(run) or writer is None:
                    purge = None
                    if state.get("run") != str(run):
                        config = json.loads((run / "config.json").read_text())
                        parent = config["arguments"].get("resume")
                        if parent:
                            retained = int(host_path(parent).stem.split("_")[-1])
                        else:
                            retained = 0
                        if int(state.get("last_step", -1)) > retained:
                            purge = retained + 1
                        state = dict(run=str(run), last_step=min(int(state.get("last_step", -1)), retained), checkpoint=None)
                    if writer is not None:
                        writer.close()
                    write_time_origin(logdir, time_anchors(run)[0][1])
                    writer = SummaryWriter(str(logdir), flush_secs=3, purge_step=purge)
                    writer.add_custom_scalars(layout())
                    print("Live source: " + str(run), flush=True)
                file = run / "metrics.csv"
                if file.exists():
                    text = file.read_text()
                    # The writer can be appending a CSV record during this read.
                    text = text[:text.rfind("\n")+1]
                    rows = list(csv.DictReader(io.StringIO(text)))
                    clock = TrainingClock(run, rows)
                    for row in rows:
                        step = int(row["iteration"])
                        if step <= state["last_step"]:
                            continue
                        for key, tag in CSV_TAGS.items():
                            value = row.get(key)
                            if value and math.isfinite(float(value)):
                                writer.add_scalar(tag, float(value), step, walltime=clock.at(step))
                        state["last_step"] = step
                checkpoints = sorted(run.glob("model_*.pt"), key=lambda path: int(path.stem.split("_")[-1]))
                previous = state.get("checkpoint")
                previous_step = int(Path(previous).stem.split("_")[-1]) if previous else -1
                for latest in checkpoints:
                    if int(latest.stem.split("_")[-1]) > previous_step:
                        saved = torch.load(latest, map_location="cpu", weights_only=False)
                        step = int(saved["iteration"])
                        wall_time = float(saved.get("wall_time", latest.stat().st_mtime))
                        for gait, curriculum in saved.get("command_curricula", {}).items():
                            writer.add_scalar("Curriculum/" + gait, float(curriculum["weights"].mean()), step, walltime=wall_time)
                        for key, tag in (("optimizer_state_dict", "Policy/learning_rate"),
                                         ("adaptation_optimizer_state_dict", "Estimator/learning_rate")):
                            writer.add_scalar(tag, float(saved[key]["param_groups"][0]["lr"]), step, walltime=wall_time)
                        state["checkpoint"] = str(latest)
                        del saved
                writer.flush()
                state["timing_version"] = 2
                temporary = state_file.with_suffix(".tmp")
                temporary.write_text(json.dumps(state, indent=2))
                os.replace(str(temporary), str(state_file))
            if once:
                break
            time.sleep(interval)
    finally:
        if writer is not None:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-references", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--events", type=Path, default=EVENTS)
    parser.add_argument("--interval", type=float, default=3.0)
    args = parser.parse_args()
    args.events.mkdir(parents=True, exist_ok=True)
    if args.prepare_references:
        prepare_references(args.events)
    follow(args.events, args.interval, args.once)


if __name__ == "__main__":
    main()
