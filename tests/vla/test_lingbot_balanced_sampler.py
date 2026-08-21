"""Real-dataset checks for LingBot task/episode-balanced sampling."""

import os
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path


os.environ.setdefault("HF_HOME", "/tmp/berkeley_lingbot_test_hf")
LINGBOT_ROOT = Path(os.environ.get("LINGBOT_VLA_V2_PATH", "/data/kk/lingbot-vla-v2")).resolve()
DATASET_ROOT = Path(
    os.environ.get(
        "VLA_DATASET_PATH",
        "outputs/vla/datasets/lerobot_v3_chest_rgbd_v1_formal",
    )
).resolve()
if not LINGBOT_ROOT.is_dir():
    raise FileNotFoundError(f"LingBot-v2 repository not found: {LINGBOT_ROOT}")
if not DATASET_ROOT.is_dir():
    raise FileNotFoundError(f"formal LeRobot dataset not found: {DATASET_ROOT}")
sys.path.insert(0, str(LINGBOT_ROOT))

from lingbotvla.data.data_loader import TaskEpisodeBalancedSampler  # noqa: E402
from lingbotvla.data.vla_data.base_dataset import LeRobotDataset, VLADataset  # noqa: E402


class LingBotBalancedSamplerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dataset = LeRobotDataset(repo_id=str(DATASET_ROOT), load_image=False)
        cls.dataset = VLADataset.__new__(VLADataset)
        cls.dataset.dataset = dataset
        cls.task_indices = [int(value) for value in dataset.hf_dataset["task_index"]]
        cls.episode_indices = [int(value) for value in dataset.hf_dataset["episode_index"]]

    def _all_rank_indices(self, epoch: int = 0) -> list[int]:
        rank_indices = []
        for rank in range(4):
            sampler = TaskEpisodeBalancedSampler(
                self.dataset,
                num_replicas=4,
                rank=rank,
                seed=42,
                drop_last=True,
            )
            sampler.set_epoch(epoch)
            rank_indices.append(list(sampler))

        global_indices = []
        for step in zip(*rank_indices):
            global_indices.extend(step)
        return global_indices

    def test_real_formal_dataset_is_task_and_episode_balanced(self) -> None:
        indices = self._all_rank_indices()
        task_counts = Counter(self.task_indices[index] for index in indices)
        self.assertEqual(len(task_counts), 4)
        self.assertLessEqual(max(task_counts.values()) - min(task_counts.values()), 1)

        episode_counts = defaultdict(Counter)
        for index in indices:
            episode_counts[self.task_indices[index]][self.episode_indices[index]] += 1
        expected_episodes = defaultdict(set)
        for task, episode in zip(self.task_indices, self.episode_indices):
            expected_episodes[task].add(episode)
        self.assertEqual(
            {task: set(counts) for task, counts in episode_counts.items()},
            dict(expected_episodes),
        )
        self.assertTrue(
            all(max(counts.values()) - min(counts.values()) <= 1 for counts in episode_counts.values())
        )

    def test_sampler_resume_continues_the_same_real_frame_stream(self) -> None:
        expected = TaskEpisodeBalancedSampler(
            self.dataset,
            num_replicas=4,
            rank=0,
            seed=42,
            drop_last=True,
        )
        expected_indices = list(expected)

        interrupted = TaskEpisodeBalancedSampler(
            self.dataset,
            num_replicas=4,
            rank=0,
            seed=42,
            drop_last=True,
        )
        iterator = iter(interrupted)
        prefix = [next(iterator) for _ in range(17)]
        state = interrupted.state_dict()

        resumed = TaskEpisodeBalancedSampler(
            self.dataset,
            num_replicas=4,
            rank=0,
            seed=42,
            drop_last=True,
        )
        resumed.load_state_dict(state)
        self.assertEqual(prefix + list(resumed), expected_indices)

    def test_new_epoch_changes_real_frame_choices(self) -> None:
        self.assertNotEqual(self._all_rank_indices(epoch=0), self._all_rank_indices(epoch=1))


if __name__ == "__main__":
    unittest.main()
