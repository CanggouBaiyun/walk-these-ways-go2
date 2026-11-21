"""Regression checks for SDK2 mappings when model ordering changes."""

import unittest

import mujoco

from go2_gym.envs.go2.go2_config import DEFAULT_MODEL_PATH
from go2_gym.utils.model_inspection import inspect_model


class ModelMappingTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_PATH))

    def test_bundled_model_has_expected_sdk_mapping(self):
        mappings = inspect_model(self.model)
        self.assertEqual(
            [item.qpos_index for item in mappings],
            [10, 11, 12, 7, 8, 9, 16, 17, 18, 13, 14, 15],
        )
        self.assertEqual([item.actuator_index for item in mappings], list(range(12)))

    def test_reversed_actuators_are_resolved_by_joint_name(self):
        self.model.actuator_trnid[:] = self.model.actuator_trnid[::-1].copy()
        mappings = inspect_model(self.model)
        self.assertEqual(
            [item.actuator_index for item in mappings], list(reversed(range(12)))
        )

    def test_duplicate_joint_actuation_is_rejected(self):
        self.model.actuator_trnid[0] = self.model.actuator_trnid[1]
        with self.assertRaisesRegex(ValueError, "Expected one joint actuator"):
            inspect_model(self.model)


if __name__ == "__main__":
    unittest.main()
