"""Entity/task adapter for the official Level-Based Foraging environment."""

from collections import defaultdict

import numpy as np

from ..multiagentenv import MultiAgentEnv


try:
    import gymnasium as gym
    import lbforaging  # noqa: F401 - importing registers the Gymnasium envs
except ImportError as exc:  # Keep the other environments importable without LBF.
    gym = None
    _LBF_IMPORT_ERROR = exc
else:
    _LBF_IMPORT_ERROR = None
    from .registrations import register_lbf_test_environments

    register_lbf_test_environments()


class LBFEntityEnv(MultiAgentEnv):
    """Expose LBF through the entity and multi-task interface used by ALMA.

    Player entities occupy the first ``n_agents`` slots. Food entities and
    their task IDs occupy the remaining ``max_num_food`` slots. Food IDs are
    assigned once at reset by row-major position and never change during the
    episode, even after a food has been collected.
    """

    N_ACTIONS = 6
    AGENT_TYPE_INDEX = 0
    FOOD_TYPE_INDEX = 1
    ENTITY_SHAPE = 5  # agent/food one-hot, row, column, level

    def __init__(
        self,
        entity_scheme=True,
        env_id="lbforaging:Foraging-10x10-3p-3f-v3",
        episode_limit=50,
        normalize_reward=True,
        penalty=0.0,
        strict_food_count=True,
        reward_tolerance=1e-6,
        render_mode=None,
        seed=0,
    ):
        assert entity_scheme, "LBFEntityEnv only supports the entity scheme"
        if _LBF_IMPORT_ERROR is not None:
            raise ImportError(
                "LBF requires the optional dependency 'lbforaging==2.0.0'. "
                "Install it in the training environment before using env=lbf."
            ) from _LBF_IMPORT_ERROR
        if not normalize_reward:
            raise ValueError(
                "The LBF adapter requires normalize_reward=True so task and "
                "team rewards use the original normalized LBF objective."
            )
        if float(penalty) != 0.0:
            raise ValueError(
                "The LBF adapter requires penalty=0.0 so team_reward equals "
                "the sum of food-level task rewards."
            )

        self.env_id = env_id
        self.episode_limit = int(episode_limit)
        self.strict_food_count = bool(strict_food_count)
        self.reward_tolerance = float(reward_tolerance)
        self._seed = int(seed) if seed is not None else None
        self._seed_pending = True

        make_kwargs = {
            "disable_env_checker": True,
            "normalize_reward": True,
            "penalty": 0.0,
        }
        if render_mode is not None:
            make_kwargs["render_mode"] = render_mode
        self._env = gym.make(env_id, **make_kwargs)
        self._lbf = self._env.unwrapped

        # The official environment handles its own time limit. Keep it equal
        # to the value advertised to the PyMARL runner.
        self._lbf._max_episode_steps = self.episode_limit

        self.n_agents = len(self._lbf.players)
        self.max_n_food = int(self._lbf.max_num_food)
        self.n_tasks = self.max_n_food
        self.n_entities = self.n_agents + self.max_n_food
        self.n_actions = self.N_ACTIONS
        self.rows, self.cols = self._lbf.field.shape

        self._food_records = []
        self._food_active = np.zeros(self.max_n_food, dtype=bool)
        self.tasks_complete = np.ones(self.max_n_food, dtype=np.uint8)
        self._initial_food_level = 0.0
        self._initial_food_count = 0
        self._player_level_total = 1.0
        self._episode_steps = 0
        self._episode_return = 0.0
        self._failed_load_count = 0
        self._episode_done = False

    def seed(self, seed=None):
        self._seed = int(seed) if seed is not None else None
        self._seed_pending = True
        return self._seed

    def reset(self, index=None, test=False, n_tasks=None, **kwargs):
        del index, test, kwargs
        if n_tasks is not None and int(n_tasks) != self.max_n_food:
            raise ValueError(
                "LBF has a fixed task count per registered environment: "
                f"requested {n_tasks}, configured {self.max_n_food}."
            )

        reset_seed = self._seed if self._seed_pending else None
        self._env.reset(seed=reset_seed)
        self._seed_pending = False

        food_positions = sorted(
            (int(row), int(col))
            for row, col in np.argwhere(self._lbf.field > 0)
        )
        if self.strict_food_count and len(food_positions) != self.max_n_food:
            raise RuntimeError(
                f"{self.env_id} generated {len(food_positions)} foods, but "
                f"max_num_food={self.max_n_food}. Choose a larger grid or "
                "disable strict_food_count for variable-task experiments."
            )
        if len(food_positions) == 0:
            raise RuntimeError("LBF generated an episode without food.")

        self._food_records = []
        for row, col in food_positions:
            self._food_records.append(
                {
                    "position": (row, col),
                    "level": int(self._lbf.field[row, col]),
                }
            )

        self._initial_food_count = len(self._food_records)
        self._initial_food_level = float(
            sum(record["level"] for record in self._food_records)
        )
        self._player_level_total = float(
            sum(int(player.level) for player in self._lbf.players)
        )
        self._validate_collectability()

        self._food_active = np.zeros(self.max_n_food, dtype=bool)
        self._food_active[: self._initial_food_count] = True
        self.tasks_complete = np.ones(self.max_n_food, dtype=np.uint8)
        self.tasks_complete[: self._initial_food_count] = 0
        self._episode_steps = 0
        self._episode_return = 0.0
        self._failed_load_count = 0
        self._episode_done = False

        return self.get_entities(), self.get_masks()

    def _validate_collectability(self):
        player_levels = sorted(
            (int(player.level) for player in self._lbf.players), reverse=True
        )
        # A food cell has four cardinally adjacent loading positions.
        max_adjacent_level = sum(player_levels[: min(4, len(player_levels))])
        impossible = [
            (task_id, record["level"])
            for task_id, record in enumerate(self._food_records)
            if record["level"] > max_adjacent_level
        ]
        if impossible:
            raise RuntimeError(
                "LBF generated food that cannot be collected by agents in "
                f"the four adjacent cells: {impossible}; maximum available "
                f"adjacent level is {max_adjacent_level}."
            )

    def _entity_position(self, entity_id):
        if entity_id < self.n_agents:
            row, col = self._lbf.players[entity_id].position
            return int(row), int(col)
        food_id = entity_id - self.n_agents
        if food_id >= self._initial_food_count or not self._food_active[food_id]:
            return None
        return self._food_records[food_id]["position"]

    def get_entities(self):
        entities = []
        row_scale = max(1, self.rows - 1)
        col_scale = max(1, self.cols - 1)
        level_scale = max(1.0, self._player_level_total)

        for player in self._lbf.players:
            row, col = player.position
            entity = np.zeros(self.ENTITY_SHAPE, dtype=np.float32)
            entity[self.AGENT_TYPE_INDEX] = 1.0
            entity[2] = float(row) / row_scale
            entity[3] = float(col) / col_scale
            entity[4] = float(player.level) / level_scale
            entities.append(entity)

        for food_id in range(self.max_n_food):
            entity = np.zeros(self.ENTITY_SHAPE, dtype=np.float32)
            if food_id < self._initial_food_count and self._food_active[food_id]:
                record = self._food_records[food_id]
                row, col = record["position"]
                entity[self.FOOD_TYPE_INDEX] = 1.0
                entity[2] = float(row) / row_scale
                entity[3] = float(col) / col_scale
                entity[4] = float(record["level"]) / level_scale
            entities.append(entity)

        return entities

    def get_entity_size(self):
        return self.ENTITY_SHAPE

    def get_masks(self):
        entity_mask = np.ones(self.n_entities, dtype=np.uint8)
        entity_mask[: self.n_agents] = 0
        for food_id in range(self._initial_food_count):
            if self._food_active[food_id]:
                entity_mask[self.n_agents + food_id] = 0

        # LBF observations use a square sight window. For full-observation
        # registrations sight covers the whole grid, making every active
        # entity visible to every player. Non-agent rows follow the existing
        # entity convention: food entities can attend to active food entities.
        obs_mask = np.ones((self.n_entities, self.n_entities), dtype=np.uint8)
        active_food_entities = [
            self.n_agents + food_id
            for food_id in range(self._initial_food_count)
            if self._food_active[food_id]
        ]
        for agent_id in range(self.n_agents):
            agent_row, agent_col = self._entity_position(agent_id)
            for entity_id in range(self.n_entities):
                position = self._entity_position(entity_id)
                if position is None:
                    continue
                row, col = position
                if (
                    abs(row - agent_row) <= self._lbf.sight
                    and abs(col - agent_col) <= self._lbf.sight
                ):
                    obs_mask[agent_id, entity_id] = 0
        for entity_id in active_food_entities:
            obs_mask[entity_id, active_food_entities] = 0

        entity2task_mask = np.ones(
            (self.n_entities, self.max_n_food), dtype=np.uint8
        )
        # Preserve the food-to-task identity for every food spawned at reset.
        # Collected food rows are separately disabled by entity_mask/task_mask.
        for food_id in range(self._initial_food_count):
            entity2task_mask[self.n_agents + food_id, food_id] = 0

        return {
            "obs_mask": obs_mask,
            "entity_mask": entity_mask,
            "entity2task_mask": entity2task_mask,
            "task_mask": self.tasks_complete.copy(),
        }

    def get_avail_agent_actions(self, agent_id):
        if not 0 <= int(agent_id) < self.n_agents:
            raise IndexError(f"Invalid LBF agent id: {agent_id}")
        # Original LBF exposes all actions and converts invalid actions to NONE.
        return [1] * self.N_ACTIONS

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_total_actions(self):
        return self.N_ACTIONS

    def _count_failed_loads(self, actions):
        loading_by_food = defaultdict(list)
        for agent_id, (player, action) in enumerate(zip(self._lbf.players, actions)):
            if int(action) != 5:
                continue
            row, col = player.position
            if self._lbf.adjacent_food(row, col) <= 0:
                continue
            food_position = self._lbf.adjacent_food_location(row, col)
            if food_position is not None:
                loading_by_food[tuple(food_position)].append(agent_id)

        failed = 0
        for (row, col), agent_ids in loading_by_food.items():
            food_level = int(self._lbf.field[row, col])
            loading_level = sum(
                int(self._lbf.players[agent_id].level) for agent_id in agent_ids
            )
            if food_level > 0 and loading_level < food_level:
                failed += 1
        return failed

    def step(self, actions):
        if self._episode_done:
            raise RuntimeError("step() called after the LBF episode finished")

        actions = [int(action) for action in list(actions)[: self.n_agents]]
        if len(actions) != self.n_agents:
            raise ValueError(
                f"Expected {self.n_agents} LBF actions, received {len(actions)}"
            )
        if any(action < 0 or action >= self.N_ACTIONS for action in actions):
            raise ValueError(f"LBF actions must be integers in [0, 5]: {actions}")

        self._failed_load_count += self._count_failed_loads(actions)
        was_active = self._food_active.copy()

        _, native_rewards, native_terminated, native_truncated, native_info = (
            self._env.step(actions)
        )
        self._episode_steps += 1

        collected = np.zeros(self.max_n_food, dtype=bool)
        for food_id, record in enumerate(self._food_records):
            if not was_active[food_id]:
                continue
            row, col = record["position"]
            if int(self._lbf.field[row, col]) == 0:
                collected[food_id] = True
                self._food_active[food_id] = False

        task_rewards = np.zeros(self.max_n_food, dtype=np.float32)
        for food_id in np.flatnonzero(collected):
            task_rewards[food_id] = (
                self._food_records[food_id]["level"] / self._initial_food_level
            )
        team_reward = float(task_rewards.sum(dtype=np.float64))
        native_team_reward = float(np.sum(native_rewards, dtype=np.float64))
        if not np.isclose(
            native_team_reward,
            team_reward,
            atol=self.reward_tolerance,
            rtol=self.reward_tolerance,
        ):
            raise RuntimeError(
                "LBF reward decomposition mismatch: native agent reward sum "
                f"is {native_team_reward}, food task reward sum is "
                f"{team_reward}."
            )

        self._episode_return += team_reward
        self.tasks_complete[: self._initial_food_count] = (
            ~self._food_active[: self._initial_food_count]
        ).astype(np.uint8)

        success = bool(
            self._initial_food_count > 0
            and not self._food_active[: self._initial_food_count].any()
        )
        timeout = bool(self._episode_steps >= self.episode_limit and not success)
        done = success or timeout
        self._episode_done = done

        if (native_terminated or native_truncated) and not done:
            raise RuntimeError(
                "The native LBF environment ended before either all food was "
                "collected or the configured episode limit was reached."
            )

        info = dict(native_info)
        info["task_rewards"] = task_rewards
        info["tasks_terminated"] = self.tasks_complete.copy()
        info["tasks_changed"] = bool(collected.any())

        if timeout:
            info["episode_limit"] = True

        if done:
            collected_count = int(
                (~self._food_active[: self._initial_food_count]).sum()
            )
            info.update(
                {
                    "success": int(success),
                    "timeout": int(timeout),
                    "collected_food_value_ratio": float(self._episode_return),
                    "collected_food_count_ratio": (
                        collected_count / self._initial_food_count
                    ),
                    "failed_load_count": int(self._failed_load_count),
                    "episode_steps": int(self._episode_steps),
                }
            )
            if success and not np.isclose(
                self._episode_return,
                1.0,
                atol=self.reward_tolerance,
                rtol=self.reward_tolerance,
            ):
                raise RuntimeError(
                    "A successful LBF episode must have cumulative team "
                    f"reward 1.0, got {self._episode_return}."
                )

        return team_reward, done, info

    def get_env_info(self, args=None):
        del args
        return {
            "entity_shape": self.get_entity_size(),
            "n_actions": self.N_ACTIONS,
            "n_agents": self.n_agents,
            "n_entities": self.n_entities,
            "episode_limit": self.episode_limit,
            "n_tasks": self.max_n_food,
        }

    def get_stats(self):
        return {}

    def render(self, allocs=None, mode="human", close=False, verbose=True):
        del allocs, mode, verbose
        if close:
            self.close()
            return None
        return self._env.render()

    def save_replay(self):
        pass

    def close(self):
        if self._env is not None:
            self._env.close()
