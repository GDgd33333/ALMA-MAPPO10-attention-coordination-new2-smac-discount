"""Additional LBF test scenarios using the official v3 environment settings."""

from gymnasium.envs.registration import register, registry


# The official lbforaging 2.0.0 registrations stop at four foods. Extend
# matching native scenarios so levels, cooperation, and sight stay identical.
LBF_TEST_ENVIRONMENTS = (
    ("Foraging-15x15-6p-6f-v3", "Foraging-15x15-6p-4f-v3", 6),
    ("Foraging-15x15-6p-8f-v3", "Foraging-15x15-6p-4f-v3", 8),
    ("Foraging-19x19-8p-8f-v3", "Foraging-19x19-8p-4f-v3", 8),
    ("Foraging-19x19-8p-9f-v3", "Foraging-19x19-8p-4f-v3", 9),
    ("Foraging-15x15-6p-6f-coop-v3", "Foraging-15x15-6p-4f-coop-v3", 6),
    ("Foraging-2s-15x15-6p-8f-v3", "Foraging-2s-15x15-6p-4f-v3", 8),
)


def register_lbf_test_environments():
    """Register missing scenarios after importing lbforaging; safe to repeat."""
    for env_id, native_id, food_count in LBF_TEST_ENVIRONMENTS:
        if env_id in registry:
            continue
        native_spec = registry[native_id]
        register(
            id=env_id,
            entry_point=native_spec.entry_point,
            kwargs={**native_spec.kwargs, "max_num_food": food_count},
        )
