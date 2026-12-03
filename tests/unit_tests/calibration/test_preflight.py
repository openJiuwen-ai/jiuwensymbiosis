"""Placement-independent validation of waypoints before a calibration run."""

import numpy as np
import pytest

from jiuwensymbiosis.calibration.workflows.preflight import (
    PreflightError,
    validate_archive_ownership,
    validate_cartesian_trajectory,
)


class TestArchiveOwnershipPreflight:
    """The domain ownership check rejects archives from another robot."""

    @staticmethod
    def _wp(mount: str, adapter: str, space: str = "joint") -> dict:
        return {
            "space": space,
            "metadata": {"mount": mount, "adapter_module": adapter},
        }

    def test_mount_mismatch_raises_preflight(self):
        with pytest.raises(PreflightError, match="mount"):
            validate_archive_ownership(
                self._wp("eye_in_hand", "jiuwensymbiosis.adapters.so101")["metadata"],
                "jiuwensymbiosis.adapters.so101",
                "eye_to_hand",
                "joint",
                "joint",
            )

    def test_adapter_mismatch_raises_preflight(self):
        with pytest.raises(PreflightError, match="adapter"):
            validate_archive_ownership(
                self._wp("eye_to_hand", "jiuwensymbiosis.adapters.piper")["metadata"],
                "jiuwensymbiosis.adapters.so101",
                "eye_to_hand",
                "joint",
                "joint",
            )

    def test_space_mismatch_raises_preflight(self):
        with pytest.raises(PreflightError, match="space"):
            validate_archive_ownership(
                self._wp("eye_to_hand", "jiuwensymbiosis.adapters.so101")["metadata"],
                "jiuwensymbiosis.adapters.so101",
                "eye_to_hand",
                "cartesian",
                "joint",
            )

    def test_archive_ownership_uses_package_of_config_submodule(self):
        from jiuwensymbiosis.calibration.integration.integration import adapter_package

        adapter = adapter_package("jiuwensymbiosis.adapters.so101.config")
        validate_archive_ownership(
            self._wp("eye_to_hand", "jiuwensymbiosis.adapters.so101")["metadata"],
            adapter,
            "eye_to_hand",
            "joint",
            "joint",
        )

    def test_unknown_adapter_marker_passes(self):
        # Synthetic archives (adapter_module="unknown"/"m") skip the ownership
        # check rather than blocking test/offline normalisation.
        validate_archive_ownership(
            self._wp("eye_to_hand", "unknown")["metadata"],
            "jiuwensymbiosis.adapters.so101",
            "eye_to_hand",
            "joint",
            "joint",
        )


class TestCartesianTrajectoryValidation:
    """§7.5: Cartesian mode does SE(3) data validation only — NO workspace gate.

    ``validate_cartesian_trajectory`` rejects malformed/non-finite/non-SE(3)
    inputs but MUST NOT reject a valid SE(3) for workspace/reachability reasons.
    The old ``_cartesian_workspace_gate`` (Z floor + XY bounds) is deleted.
    """

    def test_rejects_wrong_shape(self):
        with pytest.raises(PreflightError, match="must be \\(N,4,4\\)"):
            validate_cartesian_trajectory(np.zeros((2, 3, 3)))

    def test_rejects_too_few_waypoints(self):
        from jiuwensymbiosis.utils.geometry import make_transform

        tfs = np.array([make_transform(np.eye(3), [0, 0, 50.0])])
        with pytest.raises(PreflightError, match="N>=2"):
            validate_cartesian_trajectory(tfs)

    def test_rejects_non_se3(self):
        from jiuwensymbiosis.utils.geometry import make_transform

        bad = make_transform(np.eye(3), [100.0, 100.0, 100.0])
        bad[3, 3] = 2.0  # break homogeneous row
        tfs = np.array([make_transform(np.eye(3), [0, 0, 0]), bad])
        with pytest.raises(PreflightError):
            validate_cartesian_trajectory(tfs)

    def test_passes_valid_se3_outside_any_workspace(self):
        """A valid SE(3) far outside any plausible workspace MUST NOT be rejected —
        workspace/reachability is the Driver's authority, not the calibration layer's.
        """
        from jiuwensymbiosis.utils.geometry import make_transform

        # These translations are far outside any robot workspace but are valid SE(3).
        tfs = np.array(
            [
                make_transform(np.eye(3), [10000.0, 10000.0, -5000.0]),
                make_transform(np.eye(3), [10000.0, 10000.0, 5000.0]),
            ]
        )
        validate_cartesian_trajectory(tfs)  # must not raise
